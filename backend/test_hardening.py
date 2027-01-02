"""Claims sent twice at once, QR addresses, Google sign-in, demo accounts, photo size and limits.
Run: python -m pytest test_hardening.py"""
import io
import json
import threading
import time
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient

import storage_manager
from app_for_tests import auth, load_app

OWNER = "owner@iiitd.ac.in"


@pytest.fixture
def main(tmp_path):
    app = load_app(tmp_path)
    app.client = TestClient(app.app, follow_redirects=False)
    return app


def add_item(main, name="1_bag.jpg"):
    item = {"filename": name, "location": "Library", "contact": "x", "description": "Bag", "category": "Bags",
            "status": "held", "timestamp": int(time.time()), "reported_by": "finder@iiitd.ac.in"}
    main.db.add_item(item)
    main.matcher.metadata.append(dict(item))
    return name


# --- Claims -----------------------------------------------------------
def test_answers_sent_twice_at_once_are_checked_once(main, monkeypatch):
    name, me = add_item(main), auth(main, OWNER)
    monkeypatch.setattr(main.vlm, "generate_verification_questions", lambda _i: ["q"])
    claim = main.client.post("/api/claims/start", json={"item_filename": name}, headers=me).json()["claim_id"]
    other = main.db.create_claim_verification({"item_filename": name, "claimant_email": OWNER, "claimant_name": "O", "questions": ["q"]})
    checks, together = [], threading.Barrier(6)

    def slow(*_):
        checks.append(1)
        time.sleep(0.4)
        return {"recommendation": "needs_more_review", "confidence": 0.5, "reasoning": ""}

    monkeypatch.setattr(main.vlm, "evaluate_claim", slow)
    codes = []

    def send(claim_id):
        together.wait()
        codes.append(main.client.post(f"/api/claims/{claim_id}/submit", json={"answers": ["a"]}, headers=me).status_code)

    threads = [threading.Thread(target=send, args=(c,)) for c in (claim, other) * 3]  # two open claims are no way around it
    [t.start() for t in threads]
    [t.join(20) for t in threads]
    assert sorted(codes) == [200] + [409] * 5 and len(checks) == 1
    for c in (claim, other):
        assert main.client.post(f"/api/claims/{c}/submit", json={"answers": ["b"]}, headers=me).status_code == 403
    assert len(checks) == 1


def test_a_check_that_broke_can_be_repeated(main, monkeypatch):
    name = add_item(main)
    with pytest.raises(ZeroDivisionError):
        with main.claims.checking(main.db, name, OWNER) as mine:
            assert mine and not main.db.begin_claim_check(name, OWNER.upper())
            1 / 0
    assert main.db.begin_claim_check(name, OWNER)  # and now the server stops in the middle of it
    assert not main.db.begin_claim_check(name, OWNER)
    later = time.time() + 200
    monkeypatch.setattr("time.time", lambda: later)
    assert main.db.begin_claim_check(name, OWNER)


# --- QR codes ---------------------------------------------------------
def test_qr_codes_only_lead_to_our_own_sites(main, monkeypatch):
    made = []

    class Picture:
        def save(self, buf, format):
            buf.write(b"png")

    monkeypatch.setattr(main.qrcode, "make", lambda url: made.append(url) or Picture(), raising=False)
    tag = main.client.post("/api/registry", data={"item_name": "Keys"}, headers=auth(main, OWNER)).json()
    link = tag["photo_links"][f"qr:{tag['qr_token']}"]
    asked = ["https://evil.example", "https://evil.example/?", "javascript:alert(1)", "http://localhost:5173", ""]
    for base in asked:
        assert main.client.get(link, params={**dict(parse_qs(urlsplit(link).query, strict_parsing=True)), "base_url": base}).status_code == 200
    ours = main.PUBLIC_FRONTEND_URL
    assert made == [f"{b}/qr/{tag['qr_token']}" for b in (ours, ours, ours, "http://localhost:5173", ours)]


# --- Google sign-in ---------------------------------------------------
@pytest.fixture
def google(main, monkeypatch):
    """Google's side: answers with the profile in `main.profile`."""
    main.profile = {"email": "New.Student@iiitd.ac.in", "email_verified": True, "name": "New", "aud": "our-app"}

    class Answer:
        status_code = 200

        def __init__(self, data):
            self.json = lambda: data

    class Client:
        def __init__(self, **_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def post(self, *_a, **_k):
            return Answer({"access_token": "t"})

        def get(self, *_a, **_k):
            return Answer(main.profile)

    monkeypatch.setattr(main.httpx, "Client", Client)
    main.GOOGLE_CLIENT_ID, main.GOOGLE_CLIENT_SECRET = "our-app", "s"
    return main


def begin(client):
    return parse_qs(urlsplit(client.get("/api/auth/google/authorize?frontend_url=http://localhost:5173").headers["location"]).query)["state"][0]


def finish(client, state):
    where = urlsplit(client.get("/api/auth/google/callback", params={"code": "c", "state": state}).headers["location"])
    return f"{where.scheme}://{where.netloc}", {k: v[0] for k, v in parse_qs(where.query).items()}


def test_google_sign_in_hands_over_a_code_that_works_once(google):
    site, said = finish(google.client, begin(google.client))
    assert site == "http://localhost:5173" and list(said) == ["oauth_code"]
    swap = lambda: google.client.post("/api/auth/oauth-exchange", json={"code": said["oauth_code"]})
    first = swap()
    assert first.status_code == 200 and first.json()["user"]["email"] == "new.student@iiitd.ac.in"
    assert google.client.get("/api/auth/me", headers={"Authorization": f"Bearer {first.json()['token']}"}).status_code == 200
    assert swap().status_code == 400
    assert google.client.post("/api/auth/oauth-exchange", json={"code": "guess"}).status_code == 400


def test_the_code_runs_out_after_half_a_minute(google, monkeypatch):
    code = finish(google.client, begin(google.client))[1]["oauth_code"]
    later = time.time() + 31
    monkeypatch.setattr("time.time", lambda: later)
    assert google.client.post("/api/auth/oauth-exchange", json={"code": code}).status_code == 400


def test_a_sign_in_that_we_did_not_begin_is_refused(google, monkeypatch):
    state = begin(google.client)
    text, signature = state.split(".")
    old_style = __import__("base64").urlsafe_b64encode(json.dumps({"frontend_url": "http://localhost:5173"}).encode()).decode()
    for bad in (None, "", "x", "é.é", text, f"{text}.{signature[:-1]}x", f"{old_style}.{signature}", old_style):
        assert "oauth_error" in finish(google.client, bad)[1], bad
    # Somebody else's browser, sent here with a link made by an attacker
    assert "oauth_error" in finish(TestClient(google.app, follow_redirects=False), state)[1]
    assert "oauth_code" in finish(google.client, state)[1]
    assert "oauth_error" in finish(google.client, state)[1], "a state works once"
    state = begin(google.client)
    later = time.time() + google.STATE_SECONDS + 1
    monkeypatch.setattr("time.time", lambda: later)
    assert "oauth_error" in finish(google.client, state)[1]


@pytest.mark.parametrize("verified,ok", [(True, True), ("true", True), (False, False), ("false", False), (None, False), ("", False)])
def test_google_must_have_verified_the_address(google, verified, ok):
    google.profile["email_verified"] = verified
    r = google.client.post("/api/auth/google", json={"id_token": "t"})
    assert r.status_code == (200 if ok else 403)
    assert bool(google.db.get_user_by_email("new.student@iiitd.ac.in")) == ok
    assert ("oauth_code" in finish(google.client, begin(google.client))[1]) == ok


# --- Demo accounts ----------------------------------------------------
@pytest.mark.parametrize("setting,made", [(None, 0), ("false", 0), ("1", 0), ("true", 3)])
def test_demo_accounts_only_where_asked_for(main, monkeypatch, tmp_path, setting, made):
    monkeypatch.delenv("SEED_DEMO_USERS") if setting is None else monkeypatch.setenv("SEED_DEMO_USERS", setting)
    (tmp_path / "backend" / "users.json").write_text(json.dumps([{
        "name": "Demo Admin", "email": "admin@iiitd.ac.in", "password_hash": "x", "salt": "00", "role": "admin", "created_at": 1}]))
    with TestClient(main.app):  # starts the server
        emails = {u["email"] for u in main.db.get_users()}
    assert len(emails) == (1 if made else 0)  # the old list of accounts is not taken either
    for user in emails:
        with main.db.get_connection() as conn:
            conn.execute("DELETE FROM users WHERE email = ?", (user,))
    main.ensure_default_users()
    assert len(main.db.get_users()) == made


# --- Websites that may call the server --------------------------------
def test_only_our_pages_may_call_from_a_browser(main):
    allowed = lambda origin: main.client.options("/api/auth/login", headers={
        "Origin": origin, "Access-Control-Request-Method": "POST"}).headers.get("access-control-allow-origin")
    for origin in (main.PUBLIC_FRONTEND_URL, "http://localhost:5173", "http://127.0.0.1:5173"):
        assert allowed(origin) == origin
    for origin in ("https://evil.example", "null", main.PUBLIC_FRONTEND_URL + ".evil.example"):
        assert allowed(origin) is None


# --- Photo size -------------------------------------------------------
TEN_MB = 10 * 1024 * 1024


def photo(size):
    return ("a.jpg", io.BytesIO(b"x" * size), "image/jpeg")


def files_in(main):
    return sorted(str(p) for d in (main.FOUND_DIR, main.FOUND_RAW_DIR, main.LOST_DIR, main.CHAT_MEDIA_DIR, main.REGISTRY_DIR)
                  for p in __import__("pathlib").Path(d).iterdir())


def test_photos_over_10_mb_are_refused_and_leave_nothing_behind(main):
    me = auth(main, OWNER)
    report = {"location": "Library", "contact": "x", "description": "Bag", "category": "Bags"}
    for path, field, data in [
        ("/report-found", "file", report), ("/report-lost", "file", report), ("/search-lost", "file", {}),
        ("/api/vlm/auto-tag", "file", {}), (f"/api/chat/threads/guard_{OWNER}/upload", "file", {}),
        ("/api/registry", "file", {"item_name": "Bag"}),
    ]:
        r = main.client.post(path, data=data, files={field: photo(TEN_MB + 1)}, headers=me)
        assert r.status_code == 413 and "10 MB" in r.json()["detail"], path
    r = main.client.post("/report-found", data=report, headers=me,
                         files=[("file", photo(10)), ("extra_files", photo(10)), ("extra_files", photo(TEN_MB + 1))])
    assert r.status_code == 413
    assert files_in(main) == [] and main.db.get_items() == [] and main.matcher.metadata == []


def test_a_photo_of_exactly_10_mb_is_taken(main):
    r = main.client.post(f"/api/chat/threads/guard_{OWNER}/upload", files={"file": photo(TEN_MB)}, headers=auth(main, OWNER))
    assert r.status_code == 200 and len(files_in(main)) == 1


def test_a_huge_request_is_stopped_early_also_without_its_length(main):
    me = auth(main, OWNER)
    r = main.client.post("/api/vlm/auto-tag", content=b"x" * (main.LimitedBody.most + 1), headers={**me, "Content-Type": "multipart/form-data; boundary=b"})
    assert r.status_code == 413
    sent = []

    def pieces():
        yield b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.jpg"\r\n\r\n'
        for _ in range(40):
            sent.append(1)
            yield b"x" * 1024 * 1024

    r = main.client.post("/api/vlm/auto-tag", content=pieces(), headers={**me, "Content-Type": "multipart/form-data; boundary=b"})
    assert r.status_code == 413 and files_in(main) == []


# --- Limits -----------------------------------------------------------
def test_guessing_a_password_is_slowed_down(main):
    main.ensure_default_users()
    tries = lambda email, password, address="203.0.113.5": main.client.post(
        "/api/auth/login", json={"email": email, "password": password}, headers={"X-Forwarded-For": f"1.2.3.4, {address}"})
    address = lambda n: f"8.8.{n // 250}.{n % 250 + 1}"
    assert {tries("admin@iiitd.ac.in", "no", address(1)).status_code for _ in range(10)} == {400}
    blocked = tries("admin@iiitd.ac.in", "admin123", address(1))
    assert blocked.status_code == 429 and int(blocked.headers["retry-after"]) > 0 and "wait" in blocked.json()["detail"]
    assert tries("guard@iiitd.ac.in", "guard123", address(1)).status_code == 200, "others at the same address are not held up"
    assert tries("admin@iiitd.ac.in", "admin123", address(2)).status_code == 200, "nor is the owner elsewhere"
    for n in range(60):  # a new address for every guess does not help
        tries("admin@iiitd.ac.in", "no", address(n + 10))
    assert tries("admin@iiitd.ac.in", "no", address(200)).status_code == 429


@pytest.mark.parametrize("name,path,body", [
    ("SEARCH", "/search-lost", {"data": {"text_query": "bag"}}),
    ("CLAIM_START", "/api/claims/start", {"json": {"item_filename": "none.jpg"}}),
    ("AUTO_TAG", "/api/vlm/auto-tag", {"files": {"file": ("a.jpg", b"x" * (TEN_MB + 1), "image/jpeg")}}),
])
def test_costly_requests_are_limited_for_each_person(main, name, path, body):
    me, other = auth(main, OWNER), auth(main, "other@iiitd.ac.in")
    getattr(main.limits, name).most = 2
    codes = [main.client.post(path, headers=me, **body).status_code for _ in range(3)]
    assert codes[2] == 429 and 429 not in codes[:2]
    assert main.client.post(path, headers=other, **body).status_code != 429


# --- Saving -----------------------------------------------------------
def test_uploads_never_overlap(tmp_path):
    storage = storage_manager.StorageManager("someone/data", "test-token")
    running, most = [], []

    class Api:
        def create_repo(self, **_):
            self.upload_folder()

        def upload_folder(self, **_):
            running.append(1)
            most.append(len(running))
            time.sleep(0.05)
            running.pop()

    storage.api = Api()
    threads = [threading.Thread(target=storage.upload_data, args=(str(tmp_path),)) for _ in range(5)]
    storage.upload_soon(str(tmp_path))
    [t.start() for t in threads]
    [t.join(10) for t in threads + [t for t in threading.enumerate() if t.name == "storage-upload"]]
    assert max(most) == 1 and len(most) == 7  # six uploads, and the dataset is made once
