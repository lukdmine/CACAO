"""The backend serves the built frontend, and the API keeps its routes."""

from fastapi.testclient import TestClient

import api


def _dist(tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>cacao</title>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
    return dist


def test_built_frontend_is_served_at_the_root(tmp_path):
    client = TestClient(api.create_app(_dist(tmp_path)))
    page = client.get("/")
    assert page.status_code == 200 and "cacao" in page.text
    assert client.get("/assets/app.js").text == "console.log(1)"


def test_api_routes_win_over_the_static_mount(tmp_path):
    client = TestClient(api.create_app(_dist(tmp_path)))
    res = client.get("/api/problems")
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("application/json")
    # An unknown API path is the API's 404, not index.html.
    assert client.get("/api/no-such-route").status_code == 404


def test_without_a_build_the_api_still_starts(tmp_path):
    client = TestClient(api.create_app(tmp_path / "missing"))
    assert client.get("/").status_code == 404
    assert client.get("/api/problems").status_code == 200
