"""Login, roles and the admin endpoints.

One rule decides every request, in ``install_auth``'s middleware rather than on each
route, so a route added later is protected without anyone remembering to protect it:

    /api/auth/*     open (the routes check for themselves)
    /api/admin/*    admin
    GET, HEAD       read  (no login needed while the anonymous_read setting is on)
    anything else   write

Until the first account exists the server is in setup mode and behaves as it did before
auth existed, except that /api/admin stays closed. The first admin is created from the
command line: ``python server.py --create-admin NAME``.
"""

import re
import time
from collections import defaultdict, deque
from typing import Optional

from fastapi import APIRouter, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from api.authdb import SESSION_DAYS, AuthError, AuthStore, role_allows

COOKIE = "cacao_session"

# Failed logins allowed per client address inside the window before it is locked out.
_LOGIN_FAILURES = 10
_LOGIN_WINDOW_S = 300.0


class Credentials(BaseModel):
    username: str = ""
    password: str = ""


class PasswordChange(BaseModel):
    current: str
    new: str


class RoleUpdate(BaseModel):
    role: str


class InviteCreate(BaseModel):
    role: Optional[str] = None  # None: whatever the default role is when it is used
    days: int = 7


class SettingsUpdate(BaseModel):
    default_role: Optional[str] = None
    anonymous_read: Optional[bool] = None


def _is_https(request: Request) -> bool:
    proto = request.headers.get("x-forwarded-proto", request.url.scheme)
    return proto.split(",")[0].strip() == "https"


def _client(request: Request) -> str:
    """The address of the person, not of the proxy in front of the server.

    Behind nginx every request arrives from loopback, which made the login throttle one
    bucket shared by everyone and left server.log without a single real address. The
    forwarded headers are believed only from a loopback peer: anyone reaching the port
    directly could otherwise name any address they liked and never be throttled."""
    peer = request.client.host if request.client else "?"
    if peer not in ("127.0.0.1", "::1"):
        return peer
    real = request.headers.get("x-real-ip", "").strip()
    if real:
        return real
    # With `$proxy_add_x_forwarded_for` the proxy appends, so its own entry is the last.
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[-1].strip()
    return forwarded or peer


def required_role(method: str, path: str) -> str:
    if path.startswith("/api/admin/"):
        return "admin"
    return "read" if method in ("GET", "HEAD") else "write"


def install_auth(app: FastAPI, store: AuthStore, allowed_origin: Optional[re.Pattern],
                 cookie_path: str = "/") -> None:
    """Attach the access rule and the auth/admin routes to ``app``.

    ``cookie_path`` is the public path the app is served under (``/cacao`` behind a
    proxy that mounts it there). The browser then sends the session cookie to this app
    only, not to every other service on the same host."""
    failures: dict = defaultdict(deque)

    def origin_ok(request: Request) -> bool:
        """A state-changing request must come from this server's own pages (or the dev
        server's). The session cookie is SameSite=Lax, which stops other sites but not
        another service on this host under a different port."""
        origin = request.headers.get("origin")
        if not origin:
            return True  # not a browser cross-origin request
        host = request.headers.get("host", "")
        if origin.split("://", 1)[-1] == host:
            return True
        return bool(allowed_origin and allowed_origin.fullmatch(origin))

    @app.middleware("http")
    async def access_rule(request: Request, call_next):
        path, method = request.url.path, request.method
        if not path.startswith("/api/") or method == "OPTIONS":
            return await call_next(request)

        user = store.session_user(request.cookies.get(COOKIE))
        request.state.user = user
        changes = method not in ("GET", "HEAD")
        if changes and not origin_ok(request):
            return JSONResponse({"detail": "Cross-origin request refused"}, status_code=403)
        if path.startswith("/api/auth/"):
            return await call_next(request)

        setup_mode = store.user_count() == 0
        need = required_role(method, path)
        if setup_mode:
            if need == "admin":
                return JSONResponse(
                    {"detail": "No accounts yet. Create the first admin with "
                               "`python server.py --create-admin NAME`."},
                    status_code=403,
                )
            return await call_next(request)

        if user is None:
            if need == "read" and store.settings()["anonymous_read"]:
                return await call_next(request)
            return JSONResponse({"detail": "Login required"}, status_code=401)
        if not role_allows(user["role"], need):
            return JSONResponse(
                {"detail": f"Your role ({user['role']}) does not allow this; it needs {need}"},
                status_code=403,
            )
        if changes:
            print(f"[auth] {user['username']} ({user['role']}) {method} {path}", flush=True)
        return await call_next(request)

    def start_session(request: Request, response: Response, user: dict) -> None:
        response.set_cookie(
            COOKIE,
            store.create_session(user["id"]),
            max_age=SESSION_DAYS * 86400,
            httponly=True,
            samesite="lax",
            secure=_is_https(request),
            path=cookie_path,
        )

    def current(request: Request) -> dict:
        user = getattr(request.state, "user", None)
        if user is None:
            raise HTTPException(401, "Login required")
        return user

    def public(user: Optional[dict]) -> Optional[dict]:
        return None if user is None else {"username": user["username"], "role": user["role"]}

    def refuse(e: AuthError):
        raise HTTPException(400, str(e)) from None

    auth = APIRouter(prefix="/api/auth")

    @auth.get("/me")
    def me(request: Request):
        """What the UI needs to decide what to show. Always answerable."""
        setup_mode = store.user_count() == 0
        return {
            "setup_mode": setup_mode,
            "user": public(getattr(request.state, "user", None)),
            "anonymous_read": True if setup_mode else store.settings()["anonymous_read"],
        }

    @auth.post("/login")
    def login(body: Credentials, request: Request, response: Response):
        recent, now = failures[_client(request)], time.monotonic()
        while recent and now - recent[0] > _LOGIN_WINDOW_S:
            recent.popleft()
        if len(recent) >= _LOGIN_FAILURES:
            raise HTTPException(429, "Too many failed logins. Try again in a few minutes.")
        user = store.check_login(body.username, body.password)
        if user is None:
            recent.append(now)
            print(f"[auth] failed login for {body.username!r} from {_client(request)}", flush=True)
            raise HTTPException(401, "Wrong username or password")
        recent.clear()
        start_session(request, response, user)
        print(f"[auth] {user['username']} logged in from {_client(request)}", flush=True)
        return {"user": public(user)}

    @auth.post("/logout")
    def logout(request: Request, response: Response):
        store.delete_session(request.cookies.get(COOKIE))
        response.delete_cookie(COOKIE, path=cookie_path)
        return {"ok": True}

    @auth.post("/password")
    def change_password(body: PasswordChange, request: Request):
        user = current(request)
        if not store.verify_user_password(user["id"], body.current):
            raise HTTPException(400, "The current password is wrong")
        try:
            store.set_password(
                user["id"], body.new, keep_session=request.cookies.get(COOKIE, "")
            )
        except AuthError as e:
            refuse(e)
        return {"ok": True}

    @auth.get("/link/{token}")
    def peek_link(token: str):
        link = store.peek_link(token)
        if link is None:
            raise HTTPException(404, "This link is not valid any more")
        return link

    @auth.post("/link/{token}")
    def redeem_link(token: str, body: Credentials, request: Request, response: Response):
        try:
            user = store.redeem_link(token, body.username, body.password)
        except AuthError as e:
            refuse(e)
        start_session(request, response, user)
        print(f"[auth] {user['username']} redeemed a link from {_client(request)}", flush=True)
        return {"user": public(user)}

    admin = APIRouter(prefix="/api/admin")

    @admin.get("/users")
    def users():
        return {"users": store.list_users()}

    @admin.patch("/users/{user_id}")
    def set_role(user_id: int, body: RoleUpdate):
        try:
            return {"user": store.set_role(user_id, body.role)}
        except AuthError as e:
            refuse(e)

    @admin.delete("/users/{user_id}")
    def delete_user(user_id: int):
        try:
            store.delete_user(user_id)
        except AuthError as e:
            refuse(e)
        return {"ok": True}

    @admin.post("/users/{user_id}/reset-link")
    def reset_link(user_id: int, request: Request):
        try:
            return store.create_reset(user_id, current(request)["username"])
        except AuthError as e:
            refuse(e)

    @admin.get("/invites")
    def invites():
        return {"invites": store.list_invites()}

    @admin.post("/invites")
    def create_invite(body: InviteCreate, request: Request):
        try:
            return store.create_invite(current(request)["username"], body.role, body.days)
        except AuthError as e:
            refuse(e)

    @admin.delete("/invites/{invite_id}")
    def revoke_invite(invite_id: int):
        try:
            store.revoke_invite(invite_id)
        except AuthError as e:
            refuse(e)
        return {"ok": True}

    @admin.get("/settings")
    def get_settings():
        return store.settings()

    @admin.put("/settings")
    def put_settings(body: SettingsUpdate):
        try:
            return store.update_settings(
                default_role=body.default_role, anonymous_read=body.anonymous_read
            )
        except AuthError as e:
            refuse(e)

    app.include_router(auth)
    app.include_router(admin)
