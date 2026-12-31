"""Who can see an original photo. Run: python -m pytest test_photo_privacy.py

Runs against a temporary copy of the backend, so local data is never touched. The AI
matcher is replaced by a stub, so torch is not needed.
"""
import io
import os

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app_for_tests import auth, load_app

FOUND, EXTRA = "100_idcard.jpg", "100_extra0_back.jpg"
LOST, TIP, QUERY = "lost_200_keys.jpg", "tip_300_abcd1234.jpg", "q_400_search.jpg"


@pytest.fixture(scope="module")
def main(tmp_path_factory):
    app_main = load_app(tmp_path_factory.mktemp("app"))
    # Fine stripes stand in for text: any legible copy keeps strong contrast between neighbours.
    img = Image.new("L", (800, 600))
    img.putdata([255 if (x // 4) % 2 else 0 for _ in range(600) for x in range(800)])
    exif = Image.Exif()
    exif[0x010E] = "secret-metadata"
    for folder, names in ((app_main.FOUND_DIR, (FOUND, EXTRA)), (app_main.LOST_DIR, (LOST, TIP, QUERY))):
        for name in names:
            img.save(os.path.join(folder, name), quality=95, exif=exif)
    # As uploaded; the copy in FOUND_DIR has private details blurred. EXTRA has no such file.
    Image.new("L", (80, 60), 200).save(os.path.join(app_main.FOUND_RAW_DIR, FOUND))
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


def test_no_photo_without_a_link(client):
    for path in (f"/found_items/{FOUND}", f"/found_items/{EXTRA}", f"/lost_items/{LOST}", f"/lost_items/{TIP}", f"/lost_items/{QUERY}"):
        assert client.get(path).status_code == 401, path


def test_other_students_get_only_a_blurred_found_photo(main, client):
    assert client.get("/all-found").status_code == 401
    got = links(client, auth(main, "other@iiitd.ac.in"))
    assert set(got) == {FOUND, EXTRA, LOST}
    assert_blurred(client.get(got[FOUND]))
    assert_blurred(client.get(got[EXTRA]))
    assert is_original(main, client.get(got[LOST]), LOST, main.LOST_DIR)


@pytest.mark.parametrize("email,role", [("g@iiitd.ac.in", "guard"), ("a@iiitd.ac.in", "admin"), ("Finder@iiitd.ac.in", "student")])
def test_staff_and_reporter_get_the_photo_as_uploaded(main, client, email, role):
    got = links(client, auth(main, email, role))
    assert set(got) == {FOUND, EXTRA, LOST}
    assert is_original(main, client.get(got[FOUND]), folder=main.FOUND_RAW_DIR)
    assert is_original(main, client.get(got[EXTRA]), EXTRA)  # no separate upload: the usual copy
    assert is_original(main, client.get(got[LOST]), LOST, main.LOST_DIR)


def test_blurred_links_stay_blurred_without_their_marker(main, client):
    link = links(client, auth(main, "other@iiitd.ac.in"))[FOUND]
    assert link.endswith("&blurred=1")
    assert_blurred(client.get(link.replace("&blurred=1", "")))
    assert_blurred(client.get(link.replace("&blurred=1", "&blurred=0")))
    assert "blurred=1" not in links(client, auth(main, "g@iiitd.ac.in", "guard"))[FOUND]


def test_tampered_expired_or_reused_links_are_refused(main, client):
    good = links(client, auth(main, "g@iiitd.ac.in", "guard"))[FOUND]
    query = good.split("?")[1]
    old = main.photos._signature(main.SECRET_KEY, "found_items", FOUND, 1000)
    for path in (good[:-1] + ("0" if good[-1] != "0" else "1"), f"/found_items/{EXTRA}?{query}",
                 f"/found_items/{FOUND}?expires=1000&sig={old}", f"/found_items/{FOUND}?expires=x&sig=é"):
        assert client.get(path).status_code == 401, path


def test_unreadable_files_and_bad_names_are_not_served(main, client):
    blurred = main.photos.blurred_path(main.SECRET_KEY, "broken.jpg")
    assert client.get(blurred).status_code == 404
    for name in ("missing.jpg", "..\\database.db", "../database.db"):
        assert main.photos.safe_file(main.FOUND_DIR, name) is None
    r = client.get(f"/found_items_raw/{FOUND}")
    assert "text/html" in r.headers["content-type"]


def test_search_results_follow_the_same_rule(main, client):
    def search(email, role="student"):
        r = client.post("/search-lost", data={"text_query": "card", "use_rerank": "false"}, headers=auth(main, email, role))
        return r.json()["matches"][0]["photo_links"]

    assert_blurred(client.get(search("other@iiitd.ac.in")[FOUND]))
    assert is_original(main, client.get(search("finder@iiitd.ac.in")[FOUND]), folder=main.FOUND_RAW_DIR)
    assert is_original(main, client.get(search("g@iiitd.ac.in", "guard")[FOUND]), folder=main.FOUND_RAW_DIR)


def test_tip_proof_is_only_linked_for_the_people_involved(main, client, monkeypatch):
    monkeypatch.setattr(main.db, "get_lost_tips_for_user", lambda email: [{"id": 1, "proof_filename": TIP}])
    path = client.get("/api/lost-tips", headers=auth(main, "loser@iiitd.ac.in")).json()["tips"][0]["photo_links"][TIP]
    assert is_original(main, client.get(path), TIP, main.LOST_DIR)


@pytest.mark.parametrize("verdict,allowed", [("accept", True), ("needs_more_review", False), ("reject", False)])
def test_claimant_sees_the_photo_only_once_the_ai_passes_them(main, client, monkeypatch, verdict, allowed):
    monkeypatch.setattr(main.db, "get_claim_verification", lambda _id: {"claimant_email": "c@iiitd.ac.in", "item_filename": FOUND, "questions_json": "[]"})
    monkeypatch.setattr(main.db, "get_item_by_filename", lambda _f: main.matcher.metadata[0])
    monkeypatch.setattr(main.vlm, "evaluate_claim", lambda *_: {"recommendation": verdict, "confidence": 0.8, "reasoning": ""})
    r = client.post("/api/claims/1/submit", json={"answers": []}, headers=auth(main, "c@iiitd.ac.in"))
    assert r.status_code == 200, r.text
    assert set(r.json()["photo_links"]) == ({FOUND} if allowed else set())
    if allowed:
        photo = client.get(r.json()["photo_links"][FOUND])
        with Image.open(io.BytesIO(photo.content)) as img:
            assert img.size == (80, 60), "should be the photo as uploaded, not the copy with details hidden"


def test_clear_photo_carries_no_metadata(main, client):
    photo = client.get(main.photos.clean_path(main.SECRET_KEY, EXTRA))
    with Image.open(io.BytesIO(photo.content)) as img:
        assert img.size == (800, 600) and not img.getexif()
    assert b"secret-metadata" not in photo.content
