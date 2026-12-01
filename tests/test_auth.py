"""Login, roles, invite links and the access rule in front of every API route."""

import re

import pytest
from fastapi.testclient import TestClient

import api
from api.authdb import AuthError, AuthStore, hash_password, role_allows, verify_password

PW = "correct horse"


@pytest.fixture
def store(tmp_path):
    return AuthStore(tmp_path / "auth.db")


def _client(store, tmp_path):
    return TestClient(api.create_app(tmp_path / "no-dist", auth_store=store))


def _login(client, username, password=PW):
    res = client.post("/api/auth/login", json={"username": username, "password": password})
    assert res.status_code == 200, res.text
    return client


@pytest.fixture
def world(store, tmp_path):
    """An admin, a writer and a reader, each with a logged-in client, plus an anonymous one."""
    for name, role in (("root", "admin"), ("wendy", "write"), ("rita", "read")):
        store.create_user(name, PW, role)
    return {
        "store": store,
        "anon": _client(store, tmp_path),
        **{n: _login(_client(store, tmp_path), n) for n in ("root", "wendy", "rita")},
    }


# ---- store ----

def test_passwords_are_hashed_and_verified():
    h = hash_password(PW)
    assert PW not in h and h.startswith("scrypt$")
    assert verify_password(PW, h)
    assert not verify_password("wrong", h)
    assert not verify_password(PW, "garbage")


def test_roles_are_ordered():
    assert role_allows("admin", "write") and role_allows("write", "read")
    assert not role_allows("read", "write") and not role_allows(None, "read")
    assert not role_allows("owner", "read")


def test_tokens_are_not_stored_in_the_clear(store, tmp_path):
    user = store.create_user("root", PW, "admin")
    session = store.create_session(user["id"])
    invite = store.create_invite("root")["token"]
    raw = (tmp_path / "auth.db").read_bytes()
    assert session.encode() not in raw and invite.encode() not in raw and PW.encode() not in raw


def test_bad_usernames_and_passwords_are_refused(store):
    for name in ("ab", "has space", "x" * 33, ""):
        with pytest.raises(AuthError):
            store.create_user(name, PW, "read")
    with pytest.raises(AuthError):
        store.create_user("fine", "short", "read")
    store.create_user("Fine", PW, "read")
    with pytest.raises(AuthError, match="taken"):
        store.create_user("fine", PW, "read")  # case-insensitive


def test_the_last_admin_cannot_be_demoted_or_deleted(store):
    root = store.create_user("root", PW, "admin")
    with pytest.raises(AuthError, match="last admin"):
        store.set_role(root["id"], "write")
    with pytest.raises(AuthError, match="last admin"):
        store.delete_user(root["id"])
    other = store.create_user("second", PW, "admin")
    assert store.set_role(root["id"], "read")["role"] == "read"
    with pytest.raises(AuthError, match="last admin"):
        store.delete_user(other["id"])


def test_ensure_admin_creates_then_recovers(store):
    user, created = store.ensure_admin("root", PW)
    assert created and user["role"] == "admin"
    store.set_role(store.create_user("two", PW, "admin")["id"], "admin")
    store.set_role(user["id"], "read")
    session = store.create_session(user["id"])
    user, created = store.ensure_admin("root", "a new password")
    assert not created and user["role"] == "admin"
    assert store.check_login("root", "a new password") and not store.check_login("root", PW)
    assert store.session_user(session) is None  # the old sessions ended


def test_settings_seed_once_and_persist(tmp_path):
    AuthStore(tmp_path / "a.db", default_role="write", anonymous_read=False)
    again = AuthStore(tmp_path / "a.db", default_role="read", anonymous_read=True)
    assert again.settings() == {"default_role": "write", "anonymous_read": False}
    assert again.update_settings(anonymous_read=True)["anonymous_read"] is True
    with pytest.raises(AuthError):
        again.update_settings(default_role="owner")


# ---- the access rule ----

def test_setup_mode_is_open_except_for_admin_routes(store, tmp_path):
    client = _client(store, tmp_path)
    assert client.get("/api/auth/me").json() == {
        "setup_mode": True, "user": None, "anonymous_read": True,
    }
    assert client.get("/api/problems").status_code == 200
    # A write passes the rule and reaches the route (404: no such problem).
    assert client.post("/api/problems/no-such-problem/stop").status_code == 404
    assert client.get("/api/admin/users").status_code == 403
    assert client.post("/api/admin/invites", json={}).status_code == 403


def test_reads_are_public_and_writes_need_the_write_role(world):
    assert world["anon"].get("/api/problems").status_code == 200
    assert world["anon"].post("/api/problems/nope/stop").status_code == 401
    assert world["rita"].get("/api/problems").status_code == 200
    assert world["rita"].post("/api/problems/nope/stop").status_code == 403
    assert world["rita"].delete("/api/problems/nope").status_code == 403
    assert world["wendy"].post("/api/problems/nope/stop").status_code == 404
    assert world["root"].post("/api/problems/nope/stop").status_code == 404


def test_every_route_that_changes_something_is_closed_to_anonymous_and_read(world):
    """Walks the real route table, so a route added later is covered without a new test."""
    app = world["anon"].app
    checked = 0
    for route in app.routes:
        path = getattr(route, "path", "")
        if not path.startswith("/api/") or path.startswith("/api/auth/"):
            continue
        url = re.sub(r"\{[^}]+\}", "1", path)
        for method in sorted(getattr(route, "methods", ()) - {"GET", "HEAD", "OPTIONS"}):
            assert world["anon"].request(method, url).status_code == 401, (method, path)
            assert world["rita"].request(method, url).status_code == 403, (method, path)
            checked += 1
    assert checked >= 16


def test_anonymous_read_off_closes_everything_but_login(world):
    world["store"].update_settings(anonymous_read=False)
    assert world["anon"].get("/api/problems").status_code == 401
    assert world["anon"].get("/api/status").status_code == 401
    me = world["anon"].get("/api/auth/me")
    assert me.status_code == 200 and me.json()["anonymous_read"] is False
    assert world["rita"].get("/api/problems").status_code == 200


def test_admin_routes_need_the_admin_role(world):
    assert world["anon"].get("/api/admin/users").status_code == 401
    assert world["wendy"].get("/api/admin/users").status_code == 403
    assert world["wendy"].put("/api/admin/settings", json={"anonymous_read": False}).status_code == 403
    users = world["root"].get("/api/admin/users").json()["users"]
    assert [u["username"] for u in users] == ["rita", "root", "wendy"]
    assert all("password_hash" not in u for u in users)


def test_a_role_change_takes_effect_on_the_next_request(world):
    wendy = next(u for u in world["store"].list_users() if u["username"] == "wendy")
    assert world["wendy"].post("/api/problems/nope/stop").status_code == 404
    res = world["root"].patch(f"/api/admin/users/{wendy['id']}", json={"role": "read"})
    assert res.json()["user"]["role"] == "read"
    assert world["wendy"].post("/api/problems/nope/stop").status_code == 403
    assert world["wendy"].get("/api/auth/me").json()["user"]["role"] == "read"


def test_deleting_a_user_ends_their_session(world):
    rita = next(u for u in world["store"].list_users() if u["username"] == "rita")
    assert world["root"].delete(f"/api/admin/users/{rita['id']}").status_code == 200
    assert world["rita"].get("/api/auth/me").json()["user"] is None
    assert world["root"].delete(f"/api/admin/users/{rita['id']}").status_code == 400


def test_cross_origin_writes_are_refused(world):
    evil = {"Origin": "http://testserver:9000"}
    assert world["wendy"].post("/api/problems/nope/stop", headers=evil).status_code == 403
    assert world["wendy"].post("/api/auth/logout", headers=evil).status_code == 403
    own = {"Origin": "http://testserver"}
    assert world["wendy"].post("/api/problems/nope/stop", headers=own).status_code == 404
    dev = {"Origin": "http://testserver:5003"}
    assert world["wendy"].post("/api/problems/nope/stop", headers=dev).status_code == 404
    assert world["wendy"].get("/api/problems", headers=evil).status_code == 200


def test_cors_names_the_dev_origin_and_never_a_stranger(world):
    res = world["anon"].post("/api/problems/nope/stop", headers={"Origin": "http://lab:5003"})
    assert res.status_code == 401  # readable by the dev page: it carries CORS headers
    assert res.headers["access-control-allow-origin"] == "http://lab:5003"
    assert res.headers["access-control-allow-credentials"] == "true"
    res = world["anon"].get("/api/problems", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in res.headers


# ---- login ----

def test_login_sets_an_http_only_cookie_and_logout_ends_it(store, tmp_path):
    store.create_user("root", PW, "admin")
    client = _client(store, tmp_path)
    res = client.post("/api/auth/login", json={"username": "ROOT", "password": PW})
    assert res.json() == {"user": {"username": "root", "role": "admin"}}
    cookie = res.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie and "secure" not in cookie
    assert client.get("/api/auth/me").json()["user"]["username"] == "root"
    assert client.post("/api/auth/logout").status_code == 200
    assert client.get("/api/auth/me").json()["user"] is None


def test_the_cookie_is_secure_behind_https(store, tmp_path):
    store.create_user("root", PW, "admin")
    res = _client(store, tmp_path).post(
        "/api/auth/login", json={"username": "root", "password": PW},
        headers={"X-Forwarded-Proto": "https"},
    )
    assert "secure" in res.headers["set-cookie"].lower()


def test_wrong_logins_fail_alike_and_lock_out_after_ten(store, tmp_path):
    store.create_user("root", PW, "admin")
    client = _client(store, tmp_path)
    a = client.post("/api/auth/login", json={"username": "root", "password": "nope"})
    b = client.post("/api/auth/login", json={"username": "ghost", "password": "nope"})
    assert a.status_code == b.status_code == 401 and a.json() == b.json()
    for _ in range(8):
        client.post("/api/auth/login", json={"username": "root", "password": "nope"})
    res = client.post("/api/auth/login", json={"username": "root", "password": PW})
    assert res.status_code == 429


def _fail_ten(client, headers):
    for _ in range(10):
        client.post("/api/auth/login", json={"username": "root", "password": "nope"}, headers=headers)


def test_behind_a_proxy_the_lockout_follows_the_forwarded_address(store, tmp_path):
    """nginx makes every request arrive from loopback; one person's failures must not
    lock everybody else out."""
    store.create_user("root", PW, "admin")
    proxy = TestClient(api.create_app(tmp_path / "no-dist", auth_store=store), client=("127.0.0.1", 5000))
    _fail_ten(proxy, {"X-Real-IP": "10.0.0.7"})
    good = {"username": "root", "password": PW}
    assert proxy.post("/api/auth/login", json=good, headers={"X-Real-IP": "10.0.0.7"}).status_code == 429
    assert proxy.post("/api/auth/login", json=good, headers={"X-Real-IP": "10.0.0.8"}).status_code == 200
    # The proxy's own entry is the last one; anything before it is the client's claim.
    _fail_ten(proxy, {"X-Forwarded-For": "1.1.1.1, 10.0.0.9"})
    assert proxy.post(
        "/api/auth/login", json=good, headers={"X-Forwarded-For": "2.2.2.2, 10.0.0.9"},
    ).status_code == 429


def test_a_direct_client_cannot_dodge_the_lockout_with_a_forwarded_header(store, tmp_path):
    store.create_user("root", PW, "admin")
    client = _client(store, tmp_path)
    for i in range(10):
        client.post("/api/auth/login", json={"username": "root", "password": "nope"},
                    headers={"X-Real-IP": f"10.0.0.{i}"})
    res = client.post("/api/auth/login", json={"username": "root", "password": PW},
                      headers={"X-Real-IP": "10.0.0.99"})
    assert res.status_code == 429


def test_the_cookie_is_scoped_to_the_public_base_path(store, tmp_path, monkeypatch):
    store.create_user("root", PW, "admin")
    good = {"username": "root", "password": PW}
    res = _client(store, tmp_path).post("/api/auth/login", json=good)
    assert "path=/;" in res.headers["set-cookie"].lower() + ";"
    monkeypatch.setenv("PUBLIC_BASE_PATH", "/cacao/")
    res = _client(store, tmp_path).post("/api/auth/login", json=good)
    assert "path=/cacao;" in res.headers["set-cookie"].lower() + ";"


def test_changing_a_password_ends_the_other_sessions(world, tmp_path):
    elsewhere = _login(_client(world["store"], tmp_path), "wendy")
    bad = world["wendy"].post("/api/auth/password", json={"current": "nope", "new": "new password"})
    assert bad.status_code == 400
    ok = world["wendy"].post("/api/auth/password", json={"current": PW, "new": "new password"})
    assert ok.status_code == 200
    assert world["wendy"].get("/api/auth/me").json()["user"]["username"] == "wendy"
    assert elsewhere.get("/api/auth/me").json()["user"] is None
    assert world["anon"].post("/api/auth/password", json={"current": PW, "new": "x" * 9}).status_code == 401


# ---- invite and reset links ----

def test_an_invite_creates_an_account_once(world, tmp_path):
    invite = world["root"].post("/api/admin/invites", json={"role": "write"}).json()
    token = invite["token"]
    assert world["anon"].get(f"/api/auth/link/{token}").json() == {
        "kind": "invite", "role": "write", "username": None,
    }
    fresh = _client(world["store"], tmp_path)
    res = fresh.post(f"/api/auth/link/{token}", json={"username": "newbie", "password": PW})
    assert res.json() == {"user": {"username": "newbie", "role": "write"}}
    assert fresh.get("/api/auth/me").json()["user"]["username"] == "newbie"  # logged in
    assert world["anon"].get(f"/api/auth/link/{token}").status_code == 404
    again = world["anon"].post(f"/api/auth/link/{token}", json={"username": "other", "password": PW})
    assert again.status_code == 400
    used = world["root"].get("/api/admin/invites").json()["invites"]
    assert used[0]["used_by"] == "newbie" and "token" not in used[0]


def test_an_invite_without_a_role_takes_the_default_at_the_time_it_is_used(world):
    token = world["root"].post("/api/admin/invites", json={}).json()["token"]
    assert world["anon"].get(f"/api/auth/link/{token}").json()["role"] == "read"
    world["root"].put("/api/admin/settings", json={"default_role": "write"})
    res = world["anon"].post(f"/api/auth/link/{token}", json={"username": "late", "password": PW})
    assert res.json()["user"]["role"] == "write"


def test_a_taken_username_leaves_the_invite_usable(world):
    token = world["root"].post("/api/admin/invites", json={}).json()["token"]
    res = world["anon"].post(f"/api/auth/link/{token}", json={"username": "wendy", "password": PW})
    assert res.status_code == 400 and "taken" in res.json()["detail"]
    assert world["anon"].get(f"/api/auth/link/{token}").status_code == 200


def test_a_revoked_or_expired_invite_is_dead(world):
    invite = world["root"].post("/api/admin/invites", json={}).json()
    assert world["root"].delete(f"/api/admin/invites/{invite['id']}").status_code == 200
    assert world["anon"].get(f"/api/auth/link/{invite['token']}").status_code == 404
    assert world["root"].post("/api/admin/invites", json={"days": 0}).status_code == 400
    assert world["root"].post("/api/admin/invites", json={"role": "owner"}).status_code == 400


def test_a_reset_link_sets_a_new_password_and_ends_old_sessions(world):
    wendy = next(u for u in world["store"].list_users() if u["username"] == "wendy")
    first = world["root"].post(f"/api/admin/users/{wendy['id']}/reset-link").json()["token"]
    token = world["root"].post(f"/api/admin/users/{wendy['id']}/reset-link").json()["token"]
    assert world["anon"].get(f"/api/auth/link/{first}").status_code == 404  # replaced
    assert world["anon"].get(f"/api/auth/link/{token}").json() == {
        "kind": "reset", "role": None, "username": "wendy",
    }
    res = world["anon"].post(f"/api/auth/link/{token}", json={"password": "brand new pw"})
    assert res.json()["user"] == {"username": "wendy", "role": "write"}
    assert world["wendy"].get("/api/auth/me").json()["user"] is None
    assert world["store"].check_login("wendy", "brand new pw")
    assert not world["store"].check_login("wendy", PW)
