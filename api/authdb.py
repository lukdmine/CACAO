"""Accounts, sessions, invite links and auth settings, in one SQLite file.

The store is the only thing that touches the file. Nothing secret is kept in the clear:
passwords are scrypt hashes, and session and invite tokens are stored as SHA-256
digests, so a copy of the database can neither log in nor redeem an invite.

Roles are ordered: read < write < admin. ``role_allows`` is the one comparison.
"""

import base64
import hashlib
import hmac
import re
import secrets
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

ROLES = ("read", "write", "admin")
SESSION_DAYS = 30
MIN_PASSWORD = 8

_USERNAME = re.compile(r"^[A-Za-z0-9._-]{3,32}$")
# scrypt work factors. n=2**15 with r=8 needs 32 MB per hash, so maxmem is raised to fit.
_N, _R, _P, _MAXMEM = 2**15, 8, 1, 64 * 1024 * 1024

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL,
    created_at TEXT NOT NULL,
    last_login TEXT
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS invites (
    id INTEGER PRIMARY KEY,
    token_hash TEXT NOT NULL UNIQUE,
    kind TEXT NOT NULL,              -- 'invite' (new account) or 'reset' (new password)
    role TEXT,                       -- invite only; NULL means the default role at use
    user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,  -- reset only
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    used_at TEXT,
    used_by TEXT
);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class AuthError(ValueError):
    """A request the store refuses; the message is safe to show the user."""


def role_allows(role: Optional[str], required: str) -> bool:
    return role in ROLES and ROLES.index(role) >= ROLES.index(required)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(t: datetime) -> str:
    return t.isoformat(timespec="seconds")


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    key = hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=_N, r=_R, p=_P, maxmem=_MAXMEM, dklen=32
    )
    b64 = lambda b: base64.b64encode(b).decode("ascii")  # noqa: E731
    return f"scrypt${_N}${_R}${_P}${b64(salt)}${b64(key)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt, key = stored.split("$")
        if scheme != "scrypt":
            return False
        expected = base64.b64decode(key)
        got = hashlib.scrypt(
            password.encode("utf-8"), salt=base64.b64decode(salt),
            n=int(n), r=int(r), p=int(p), maxmem=_MAXMEM, dklen=len(expected),
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(got, expected)


def check_username(username: str) -> str:
    username = (username or "").strip()
    if not _USERNAME.match(username):
        raise AuthError("Username must be 3 to 32 characters: letters, digits, . _ -")
    return username


def check_password(password: str) -> str:
    if len(password or "") < MIN_PASSWORD:
        raise AuthError(f"Password must be at least {MIN_PASSWORD} characters")
    return password


def check_role(role: str) -> str:
    if role not in ROLES:
        raise AuthError(f"Role must be one of: {', '.join(ROLES)}")
    return role


class AuthStore:
    def __init__(
        self, path: Path, *, default_role: str = "read", anonymous_read: bool = True
    ):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # One writer at a time; SQLite would serialise them anyway, with a busy error
        # instead of a wait.
        self._lock = threading.Lock()
        with self._db() as db:
            db.executescript(_SCHEMA)
            # The arguments seed a new database only: afterwards the stored values,
            # which an admin edits in the UI, are the truth.
            db.execute(
                "INSERT OR IGNORE INTO settings VALUES ('default_role', ?)",
                (check_role(default_role),),
            )
            db.execute(
                "INSERT OR IGNORE INTO settings VALUES ('anonymous_read', ?)",
                ("1" if anonymous_read else "0",),
            )
        try:
            self.path.chmod(0o600)
        except OSError:
            pass

    @contextmanager
    def _db(self):
        with self._lock:
            db = sqlite3.connect(self.path, timeout=10)
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            try:
                with db:
                    yield db
            finally:
                db.close()

    # ---- settings ----

    def settings(self) -> dict:
        with self._db() as db:
            rows = dict(db.execute("SELECT key, value FROM settings").fetchall())
        return {
            "default_role": rows.get("default_role", "read"),
            "anonymous_read": rows.get("anonymous_read", "1") == "1",
        }

    def update_settings(
        self, *, default_role: Optional[str] = None, anonymous_read: Optional[bool] = None
    ) -> dict:
        with self._db() as db:
            if default_role is not None:
                db.execute(
                    "INSERT OR REPLACE INTO settings VALUES ('default_role', ?)",
                    (check_role(default_role),),
                )
            if anonymous_read is not None:
                db.execute(
                    "INSERT OR REPLACE INTO settings VALUES ('anonymous_read', ?)",
                    ("1" if anonymous_read else "0",),
                )
        return self.settings()

    # ---- users ----

    @staticmethod
    def _user(row) -> Optional[dict]:
        if row is None:
            return None
        return {
            "id": row["id"], "username": row["username"], "role": row["role"],
            "created_at": row["created_at"], "last_login": row["last_login"],
        }

    def user_count(self) -> int:
        with self._db() as db:
            return db.execute("SELECT COUNT(*) FROM users").fetchone()[0]

    def list_users(self) -> list:
        with self._db() as db:
            rows = db.execute("SELECT * FROM users ORDER BY username COLLATE NOCASE")
            return [self._user(r) for r in rows.fetchall()]

    def get_user(self, user_id: int) -> Optional[dict]:
        with self._db() as db:
            return self._user(
                db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            )

    def create_user(self, username: str, password: str, role: str) -> dict:
        username, role = check_username(username), check_role(role)
        pw = hash_password(check_password(password))
        with self._db() as db:
            try:
                cur = db.execute(
                    "INSERT INTO users (username, password_hash, role, created_at) "
                    "VALUES (?, ?, ?, ?)",
                    (username, pw, role, _iso(_now())),
                )
            except sqlite3.IntegrityError:
                raise AuthError("That username is taken") from None
            return self._user(
                db.execute("SELECT * FROM users WHERE id = ?", (cur.lastrowid,)).fetchone()
            )

    def _admin_count(self, db, excluding: int) -> int:
        return db.execute(
            "SELECT COUNT(*) FROM users WHERE role = 'admin' AND id != ?", (excluding,)
        ).fetchone()[0]

    def set_role(self, user_id: int, role: str) -> dict:
        """Takes effect on the user's next request: the role is read with the session."""
        role = check_role(role)
        with self._db() as db:
            row = db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            if row is None:
                raise AuthError("No such user")
            if row["role"] == "admin" and role != "admin" and not self._admin_count(db, user_id):
                raise AuthError("The last admin cannot be demoted")
            db.execute("UPDATE users SET role = ? WHERE id = ?", (role, user_id))
            return self._user(
                db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            )

    def delete_user(self, user_id: int) -> None:
        with self._db() as db:
            row = db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            if row is None:
                raise AuthError("No such user")
            if row["role"] == "admin" and not self._admin_count(db, user_id):
                raise AuthError("The last admin cannot be deleted")
            db.execute("DELETE FROM users WHERE id = ?", (user_id,))

    def set_password(self, user_id: int, password: str, *, keep_session: str = "") -> None:
        """Every other session of the user ends: a changed password must lock out
        whoever was using the old one."""
        pw = hash_password(check_password(password))
        with self._db() as db:
            db.execute("UPDATE users SET password_hash = ? WHERE id = ?", (pw, user_id))
            db.execute(
                "DELETE FROM sessions WHERE user_id = ? AND token_hash != ?",
                (user_id, _digest(keep_session) if keep_session else ""),
            )

    def ensure_admin(self, username: str, password: str) -> tuple:
        """Create an admin, or make an existing account one with this password: the
        command-line way in, and the way back in after a lost password.
        Returns (user, created)."""
        username = check_username(username)
        with self._db() as db:
            row = db.execute(
                "SELECT * FROM users WHERE username = ?", (username,)
            ).fetchone()
        if row is None:
            return self.create_user(username, password, "admin"), True
        self.set_password(row["id"], password)
        with self._db() as db:
            db.execute("UPDATE users SET role = 'admin' WHERE id = ?", (row["id"],))
        return self.get_user(row["id"]), False

    def check_login(self, username: str, password: str) -> Optional[dict]:
        with self._db() as db:
            row = db.execute(
                "SELECT * FROM users WHERE username = ?", ((username or "").strip(),)
            ).fetchone()
        if row is None:
            # Spend the same time as a real check, so timing does not reveal which
            # usernames exist.
            verify_password(password or "", _DUMMY_HASH)
            return None
        return self._user(row) if verify_password(password or "", row["password_hash"]) else None

    def verify_user_password(self, user_id: int, password: str) -> bool:
        with self._db() as db:
            row = db.execute(
                "SELECT password_hash FROM users WHERE id = ?", (user_id,)
            ).fetchone()
        return row is not None and verify_password(password or "", row["password_hash"])

    # ---- sessions ----

    def create_session(self, user_id: int) -> str:
        token = secrets.token_urlsafe(32)
        now = _now()
        with self._db() as db:
            db.execute("DELETE FROM sessions WHERE expires_at < ?", (_iso(now),))
            db.execute(
                "INSERT INTO sessions VALUES (?, ?, ?, ?)",
                (_digest(token), user_id, _iso(now), _iso(now + timedelta(days=SESSION_DAYS))),
            )
            db.execute("UPDATE users SET last_login = ? WHERE id = ?", (_iso(now), user_id))
        return token

    def session_user(self, token: Optional[str]) -> Optional[dict]:
        if not token:
            return None
        with self._db() as db:
            row = db.execute(
                "SELECT u.* FROM sessions s JOIN users u ON u.id = s.user_id "
                "WHERE s.token_hash = ? AND s.expires_at > ?",
                (_digest(token), _iso(_now())),
            ).fetchone()
        return self._user(row)

    def delete_session(self, token: Optional[str]) -> None:
        if token:
            with self._db() as db:
                db.execute("DELETE FROM sessions WHERE token_hash = ?", (_digest(token),))

    # ---- invite and reset links ----

    def _new_link(self, db, kind, role, user_id, created_by, days) -> tuple:
        if not 1 <= int(days) <= 90:
            raise AuthError("A link is valid for 1 to 90 days")
        token = secrets.token_urlsafe(24)
        now = _now()
        cur = db.execute(
            "INSERT INTO invites (token_hash, kind, role, user_id, created_by, created_at, "
            "expires_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (_digest(token), kind, role, user_id, created_by, _iso(now),
             _iso(now + timedelta(days=int(days)))),
        )
        return token, cur.lastrowid

    def create_invite(self, created_by: str, role: Optional[str] = None, days: int = 7) -> dict:
        if role is not None:
            check_role(role)
        with self._db() as db:
            token, invite_id = self._new_link(db, "invite", role, None, created_by, days)
        return {"token": token, **self._invite(invite_id)}

    def create_reset(self, user_id: int, created_by: str, days: int = 2) -> dict:
        with self._db() as db:
            if db.execute("SELECT 1 FROM users WHERE id = ?", (user_id,)).fetchone() is None:
                raise AuthError("No such user")
            # One live reset link per user: a new one replaces the old.
            db.execute(
                "DELETE FROM invites WHERE kind = 'reset' AND user_id = ? AND used_at IS NULL",
                (user_id,),
            )
            token, invite_id = self._new_link(db, "reset", None, user_id, created_by, days)
        return {"token": token, **self._invite(invite_id)}

    _INVITE_SELECT = (
        "SELECT i.*, u.username AS for_user FROM invites i "
        "LEFT JOIN users u ON u.id = i.user_id "
    )

    @staticmethod
    def _invite_row(row) -> dict:
        return {
            "id": row["id"], "kind": row["kind"], "role": row["role"],
            "for_user": row["for_user"], "created_by": row["created_by"],
            "created_at": row["created_at"], "expires_at": row["expires_at"],
            "used_at": row["used_at"], "used_by": row["used_by"],
        }

    def _invite(self, invite_id: int) -> dict:
        with self._db() as db:
            return self._invite_row(
                db.execute(self._INVITE_SELECT + "WHERE i.id = ?", (invite_id,)).fetchone()
            )

    def list_invites(self) -> list:
        """Unused, unexpired links first, then the last few that were used."""
        now = _iso(_now())
        with self._db() as db:
            db.execute("DELETE FROM invites WHERE used_at IS NULL AND expires_at < ?", (now,))
            pending = db.execute(
                self._INVITE_SELECT + "WHERE i.used_at IS NULL ORDER BY i.created_at DESC"
            ).fetchall()
            used = db.execute(
                self._INVITE_SELECT
                + "WHERE i.used_at IS NOT NULL ORDER BY i.used_at DESC LIMIT 10"
            ).fetchall()
        return [self._invite_row(r) for r in (*pending, *used)]

    def revoke_invite(self, invite_id: int) -> None:
        with self._db() as db:
            cur = db.execute(
                "DELETE FROM invites WHERE id = ? AND used_at IS NULL", (invite_id,)
            )
            if not cur.rowcount:
                raise AuthError("No such pending link")

    def _live_link(self, db, token: str):
        return db.execute(
            self._INVITE_SELECT
            + "WHERE i.token_hash = ? AND i.used_at IS NULL AND i.expires_at > ?",
            (_digest(token or ""), _iso(_now())),
        ).fetchone()

    def peek_link(self, token: str) -> Optional[dict]:
        """What a link would do, without using it. None when it is unknown, used or
        expired; the three are not told apart."""
        with self._db() as db:
            row = self._live_link(db, token)
        if row is None:
            return None
        role = row["role"] or self.settings()["default_role"]
        return {
            "kind": row["kind"],
            "role": role if row["kind"] == "invite" else None,
            "username": row["for_user"],
        }

    def redeem_link(self, token: str, username: str, password: str) -> dict:
        """Use a link once: an invite creates the account, a reset sets its password."""
        check_password(password)
        with self._db() as db:
            row = self._live_link(db, token)
        if row is None:
            raise AuthError("This link is not valid any more")
        if row["kind"] == "reset":
            self.set_password(row["user_id"], password)
            user = self.get_user(row["user_id"])
        else:
            user = self.create_user(
                username, password, row["role"] or self.settings()["default_role"]
            )
        with self._db() as db:
            # Guarded on used_at, so two requests racing on one link cannot both win.
            cur = db.execute(
                "UPDATE invites SET used_at = ?, used_by = ? WHERE id = ? AND used_at IS NULL",
                (_iso(_now()), user["username"], row["id"]),
            )
            if not cur.rowcount and row["kind"] == "invite":
                db.execute("DELETE FROM users WHERE id = ?", (user["id"],))
                raise AuthError("This link is not valid any more")
        return user


_DUMMY_HASH = hash_password("timing-equaliser")
