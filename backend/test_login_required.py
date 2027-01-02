"""Every endpoint needs a login. A new route without one fails here.
Run: python -m pytest test_login_required.py"""
import io
import re

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from starlette.routing import WebSocketRoute

from app_for_tests import auth, load_app

# Signing in, and the page shell that contains the sign-in form
OPEN = {
    "/api/auth/login",
    "/api/auth/google",
    "/api/auth/google/config",
    "/api/auth/google/authorize",
    "/api/auth/google/callback",
    "/api/auth/oauth-exchange",
    "/{catchall:path}",
}


@pytest.fixture(scope="module")
def main(tmp_path_factory):
    app = load_app(tmp_path_factory.mktemp("app"))
    app.ensure_default_users()
    return app


@pytest.fixture(scope="module")
def client(main):
    return TestClient(main.app, follow_redirects=False)


def test_every_endpoint_refuses_visitors(main, client):
    checked = 0
    for route in main.app.routes:
        if getattr(route, "path", "") in OPEN:
            continue
        if isinstance(route, WebSocketRoute):
            assert route.path == "/ws/map", f"unexpected live connection {route.path}"  # refuses visitors: test_live_map.py
            continue
        if not isinstance(route, APIRoute):
            assert route.path in ("/static", "/assets"), f"unexpected open route {route.path}"
            continue
        path = re.sub(r"{[^}]+}", "1", route.path)
        for method in route.methods:
            for headers in ({}, {"Authorization": "Bearer a.b.c"}):
                r = client.request(method, path, headers=headers)
                assert r.status_code == 401, f"{method} {route.path} answered {r.status_code}"
                checked += 1
    assert checked > 70


def test_api_docs_are_not_public(client):
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert "swagger" not in client.get(path).text.lower() and "paths" not in client.get(path).text


def test_forged_login_is_refused(main, client):
    real = main.SECRET_KEY
    main.SECRET_KEY = "campus-lost-found-secret-key-12345"
    forged = auth(main, "g@iiitd.ac.in", "guard")
    main.SECRET_KEY = real
    assert client.get("/all-found", headers=forged).status_code == 401


def test_only_admins_create_accounts(main, client):
    body = {"email": "new@iiitd.ac.in", "password": "test-pass", "name": "N", "role": "guard"}
    for role in ("student", "guard"):
        assert client.post("/api/auth/register", json=body, headers=auth(main, "x@iiitd.ac.in", role)).status_code == 403
    r = client.post("/api/auth/register", json=body, headers=auth(main, "admin@iiitd.ac.in", "admin"))
    assert r.status_code == 200 and r.json()["user"]["role"] == "guard" and "token" not in r.json()


def test_google_sign_in_only_returns_to_our_own_sites(main, client):
    class Req:
        class url:
            hostname = "our-space.hf.space"

    ok = [main.PUBLIC_FRONTEND_URL, "http://localhost:5173", "https://our-space.hf.space"]
    bad = ["https://evil.example", "https://localhost.evil.example", "http://localhost@evil.example", "https://our-space.hf.space.evil.example",
           "http://evil.example\\@localhost", "https://evil.example/?https://our-space.hf.space", "", None, "javascript:alert(1)"]
    assert [main._allowed_frontend(Req, u) for u in ok] == ok
    assert {main._allowed_frontend(Req, u) for u in bad} == {main.PUBLIC_FRONTEND_URL}


def test_telegram_webhook_needs_the_shared_secret(main, client, monkeypatch):
    seen = []
    monkeypatch.setattr(main.tg_handler, "token", "1:abc")
    monkeypatch.setattr(main.tg_handler, "webhook_secret", "s3cret")
    monkeypatch.setattr(main.tg_handler, "process_update", seen.append)
    monkeypatch.setattr(main.tg_handler, "secure_webhook", lambda: True)
    head = "X-Telegram-Bot-Api-Secret-Token"
    assert client.post("/api/telegram/webhook", json={}, headers={head: "wrong"}).status_code == 401
    with TestClient(main.app) as live:
        assert live.post("/api/telegram/webhook", json={"update_id": 1}, headers={head: "s3cret"}).json() == {"ok": True}
    assert seen == [{"update_id": 1}]


def test_signed_in_user_can_use_the_qr_tag_and_chat_photos(main, client):
    owner, finder = auth(main, "owner@iiitd.ac.in"), auth(main, "finder@iiitd.ac.in")
    photo = ("a.png", io.BytesIO(b"png-bytes"), "image/png")
    tag = client.post("/api/registry", data={"item_name": "Bottle"}, files={"file": photo}, headers=owner).json()["qr_token"]
    listed = client.get("/api/registry", headers=owner).json()["items"][0]
    assert f"qr:{tag}" in listed["photo_links"]
    info = client.get(f"/api/qr/{tag}", headers=finder).json()
    assert client.get(info["photo_links"][info["filename"]]).content == b"png-bytes"
    assert client.post(f"/api/qr/{tag}/notify", json={"location": "Gate"}, headers=finder).status_code == 200

    thread = "guard_owner@iiitd.ac.in"
    photo = ("a.png", io.BytesIO(b"chat-bytes"), "image/png")
    assert client.post(f"/api/chat/threads/{thread}/upload", files={"file": photo}, headers=owner).status_code == 200
    msg = client.get(f"/api/chat/threads/{thread}", headers=owner).json()["messages"][0]
    assert client.get(msg["photo_links"][msg["image_filename"]]).content == b"chat-bytes"
    assert client.get(f"/chat_media/{msg['image_filename']}").status_code == 401


def test_signed_in_student_can_report(main, client):
    r = client.post("/report-lost", data={"location": "Library", "contact": "x", "description": "keys"}, headers=auth(main, "s@iiitd.ac.in"))
    assert r.status_code == 200, r.text
    assert main.db.get_item_by_filename(r.json()["filename"])["reported_by"] == "s@iiitd.ac.in"
