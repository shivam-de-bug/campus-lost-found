"""Who can see an original photo. Run: python -m pytest test_photo_privacy.py

Runs against a temporary copy of the backend, so local data is never touched. The AI
matcher is replaced by a stub, so torch is not needed.
"""
import glob
import io
import os
import shutil
import sys
import types

import pytest
from fastapi.testclient import TestClient
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
FOUND, EXTRA = "100_idcard.jpg", "100_extra0_back.jpg"
LOST, TIP, QUERY = "lost_200_keys.jpg", "tip_300_abcd1234.jpg", "q_400_search.jpg"


class StubMatcher:
    def __init__(self):
        self.metadata = []

    def load(self, **_):
        pass

    save = load

    def hybrid_search(self, **_):
        return [{k: v for k, v in i.items() if k != "hidden_detail"} for i in self.metadata if i["status"] == "held"]


@pytest.fixture(scope="module")
def main(tmp_path_factory):
    root = tmp_path_factory.mktemp("app")
    backend = root / "backend"
    backend.mkdir()
    for f in glob.glob(os.path.join(HERE, "*.py")):
        if not os.path.basename(f).startswith("test_"):
            shutil.copy(f, backend)
    for var in ("HF_TOKEN", "DATASET_ID", "SPACE_ID", "JWT_SECRET_KEY", "TELEGRAM_BOT_TOKEN", "GEMINI_API_KEY"):
        os.environ.pop(var, None)
    sys.modules["matcher_siglip"] = types.SimpleNamespace(LostAndFoundMatcher=StubMatcher)
    sys.modules.setdefault("qrcode", types.ModuleType("qrcode"))
    sys.path.insert(0, str(backend))
    import main as app_main

    assert app_main.BASE_DIR == str(backend)
    # Fine stripes stand in for text: any legible copy keeps strong contrast between neighbours.
    img = Image.new("L", (800, 600))
    img.putdata([255 if (x // 4) % 2 else 0 for _ in range(600) for x in range(800)])
    exif = Image.Exif()
    exif[0x010E] = "secret-metadata"
    for folder, names in ((app_main.FOUND_DIR, (FOUND, EXTRA)), (app_main.LOST_DIR, (LOST, TIP, QUERY))):
        for name in names:
            img.save(os.path.join(folder, name), quality=95, exif=exif)
    with open(os.path.join(app_main.FOUND_DIR, "broken.jpg"), "wb") as f:
        f.write(b"not an image")

    app_main.matcher.metadata = [
        {"filename": FOUND, "extra_photos": f'["{EXTRA}"]', "status": "held", "reported_by": "finder@iiitd.ac.in", "description": "id card"},
        {"filename": LOST, "status": "lost", "reported_by": "loser@iiitd.ac.in", "description": "keys"},
    ]
    return app_main


@pytest.fixture(scope="module")
def client(main):
    return TestClient(main.app)


def auth(main, email, role="student"):
    return {"Authorization": "Bearer " + main.generate_token({"email": email, "role": role, "name": email})}


def links(client, headers=None):
    items = client.get("/all-found", headers=headers or {}).json()["items"]
    return {name: path for i in items for name, path in i["photo_links"].items()}


def is_original(main, resp, name=FOUND, folder=None):
    with open(os.path.join(folder or main.FOUND_DIR, name), "rb") as f:
        return resp.status_code == 200 and resp.content == f.read()


def assert_blurred(resp):
    assert resp.status_code == 200
    img = Image.open(io.BytesIO(resp.content)).convert("L")
    lo, hi = img.crop((40, 40, img.width - 40, img.height - 40)).getextrema()
    assert hi - lo < 40, "detail survived the blur"
    assert b"secret-metadata" not in resp.content


def test_direct_links_are_blurred(client):
    for path in (f"/found_items/{FOUND}", f"/found_items/{EXTRA}", f"/lost_items/{LOST}"):
        assert_blurred(client.get(path))


def test_other_students_and_visitors_get_no_link_to_a_found_photo(main, client):
    assert links(client) == {}
    assert set(links(client, auth(main, "other@iiitd.ac.in"))) == {LOST}


@pytest.mark.parametrize("email,role", [("g@iiitd.ac.in", "guard"), ("a@iiitd.ac.in", "admin"), ("Finder@iiitd.ac.in", "student")])
def test_guard_admin_and_reporter_get_the_original(main, client, email, role):
    got = links(client, auth(main, email, role))
    assert set(got) == {FOUND, EXTRA, LOST}
    assert is_original(main, client.get(got[FOUND]))
    assert is_original(main, client.get(got[LOST]), LOST, main.LOST_DIR)


def test_tampered_expired_or_reused_links_fall_back_to_blurred(main, client):
    good = links(client, auth(main, "g@iiitd.ac.in", "guard"))[FOUND]
    query = good.split("?")[1]
    assert_blurred(client.get(good[:-1] + ("0" if good[-1] != "0" else "1")))
    assert_blurred(client.get(f"/found_items/{EXTRA}?{query}"))
    old = main.photos._signature(main.SECRET_KEY, "found_items", FOUND, 1000)
    assert_blurred(client.get(f"/found_items/{FOUND}?expires=1000&sig={old}"))
    assert_blurred(client.get(f"/found_items/{FOUND}?expires=x&sig=é"))


def test_private_files_and_bad_names_are_never_served(client):
    for path in (f"/lost_items/{TIP}", f"/lost_items/{QUERY}", "/found_items/broken.jpg", "/found_items/missing.jpg",
                 "/found_items/..%5Cdatabase.db", "/found_items/%2e%2e%2fdatabase.db", f"/found_items_raw/{FOUND}"):
        r = client.get(path)
        assert r.status_code == 404 or "text/html" in r.headers["content-type"], path


def test_search_results_follow_the_same_rule(main, client):
    def search(email, role="student"):
        r = client.post("/search-lost", data={"text_query": "card", "use_rerank": "false"}, headers=auth(main, email, role))
        return r.json()["matches"][0]["photo_links"]

    assert search("other@iiitd.ac.in") == {}
    assert set(search("finder@iiitd.ac.in")) == {FOUND, EXTRA}


def test_tip_proof_is_only_linked_for_the_people_involved(main, client, monkeypatch):
    monkeypatch.setattr(main.db, "get_lost_tips_for_user", lambda email: [{"id": 1, "proof_filename": TIP}])
    path = client.get("/api/lost-tips", headers=auth(main, "loser@iiitd.ac.in")).json()["tips"][0]["photo_links"][TIP]
    assert is_original(main, client.get(path), TIP, main.LOST_DIR)


@pytest.mark.parametrize("confidence,allowed", [(0.95, True), (0.5, False)])
def test_claimant_sees_the_photo_only_once_approved(main, client, monkeypatch, confidence, allowed):
    monkeypatch.setattr(main.db, "get_claim_verification", lambda _id: {"claimant_email": "c@iiitd.ac.in", "item_filename": FOUND, "questions_json": "[]"})
    monkeypatch.setattr(main.db, "get_item_by_filename", lambda _f: main.matcher.metadata[0])
    monkeypatch.setattr(main.vlm, "evaluate_claim", lambda *_: {"recommendation": "accept", "confidence": confidence, "reasoning": ""})
    r = client.post("/api/claims/1/submit", json={"answers": []}, headers=auth(main, "c@iiitd.ac.in"))
    assert r.status_code == 200, r.text
    assert set(r.json()["photo_links"]) == ({FOUND} if allowed else set())


def test_nobody_can_sign_up_as_staff_or_forge_a_login(main, client):
    r = client.post("/api/auth/register", json={"email": "x@iiitd.ac.in", "password": "test-pass", "name": "X", "role": "guard"})
    assert r.json()["user"]["role"] == "student"
    assert main.verify_token(r.json()["token"])["role"] == "student"
    real = main.SECRET_KEY
    main.SECRET_KEY = "campus-lost-found-secret-key-12345"
    forged = auth(main, "g@iiitd.ac.in", "guard")
    main.SECRET_KEY = real
    assert links(client, forged) == {}
