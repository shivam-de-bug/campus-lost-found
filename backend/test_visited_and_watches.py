"""Lost reports that name several places, and "tell me when" alerts without a report.
Run: python -m pytest test_visited_and_watches.py"""
import pytest

from app_for_tests import auth
from test_handover import ADMIN, FINDER, GUARD, OTHER, OWNER, add, client, main  # noqa: F401

CATEGORY = {"blue bottle": "Bottles", "brown wallet": "Accessories"}


@pytest.fixture(autouse=True)
def no_ai(main, monkeypatch):
    monkeypatch.setattr(main.privacy, "blur_sensitive_regions", lambda *_a, **_k: {})
    monkeypatch.setattr(main.vlm, "auto_tag_image", lambda *_a, **_k: {"summary": "", "brand": "Milton"})
    monkeypatch.setattr(main.storage, "upload_data", lambda *_a, **_k: None)
    monkeypatch.setattr(main.storage, "upload_soon", lambda *_a, **_k: None)


def titles(main, email):
    return [n["title"] for n in main.db.get_notifications(email)]


def lose(main, client, visited, what="blue bottle", location="Library"):
    r = client.post("/report-lost", headers=auth(main, OWNER), data={
        "location": location, "contact": "1", "description": what, "category": CATEGORY[what], "visited": visited})
    assert r.status_code == 200, r.text
    return r.json()["filename"]


def find(main, client, location, what="blue bottle", who=FINDER):
    r = client.post("/report-found", headers=auth(main, who), files={"file": ("a.jpg", b"x", "image/jpeg")}, data={
        "location": location, "contact": "1", "description": what, "category": CATEGORY[what]})
    assert r.status_code == 200, r.text
    return r.json()


def watch(main, client, who=OWNER, **body):
    return client.post("/api/watches", headers=auth(main, who), json=body)


# --- Several places in one lost report ---
def test_visited_places_are_checked_and_kept(main, client):
    name = lose(main, client, "student-centre, nowhere,student-centre,lecture-hall-complex,<b>")
    assert main.db.get_item_by_filename(name)["visited"] == "student-centre,lecture-hall-complex"
    many = ",".join(list(main.places.PLACE_BY_ID)[:12])
    assert main.db.get_item_by_filename(lose(main, client, many))["visited"].count(",") == main.places.MOST_VISITED - 1
    assert main.db.get_item_by_filename(lose(main, client, "nowhere"))["visited"] is None


def test_only_the_owner_and_staff_see_where_somebody_went(main, client):
    lose(main, client, "student-centre")
    for who, role, sees in ((OWNER, "student", True), (OTHER, "student", False), (GUARD, "guard", True), (ADMIN, "admin", True)):
        item = client.get("/all-found", headers=auth(main, who, role)).json()["items"][0]
        assert ("visited" in item) == sees, who


def test_a_find_at_any_of_the_places_is_told(main, client):
    lose(main, client, "student-centre")
    find(main, client, "Lecture Hall Complex")
    assert titles(main, OWNER) == []
    find(main, client, "Student Centre", "brown wallet")  # the place fits, the item does not
    assert titles(main, OWNER) == []
    assert find(main, client, "Student Centre, near the stairs")["proactive_alerts"] == 1
    assert titles(main, OWNER) == ["Possible match where you went"]
    find(main, client, "Student Centre", who=OWNER)  # nobody is told about what they found themselves
    assert len(titles(main, OWNER)) == 1


def test_each_place_counts_as_the_place_of_the_report(main, client, monkeypatch):
    seen = []
    monkeypatch.setattr(main.matcher, "score_pair", lambda a, b, **_k: seen.append((a["location"], b["location"])) or 0.9)
    find(main, client, "Student Centre")
    lose(main, client, "student-centre")  # against what is there already
    assert seen == [("Student Centre", "Student Centre")]
    find(main, client, "Student Centre, 1st floor")
    assert seen[1] == ("Student Centre, 1st floor", "Student Centre, 1st floor")
    assert titles(main, OWNER).count("Possible Match Found") == 1 and "Possible match where you went" not in titles(main, OWNER)


# --- "Tell me when" ---
def test_watch_for_a_kind_a_place_or_both(main, client):
    assert watch(main, client, what="Wallets").status_code == 200
    assert watch(main, client, OTHER, place_id="library").status_code == 200
    assert watch(main, client, GUARD, what="bottle", place_id="library").status_code == 200
    find(main, client, "Student Centre", "brown wallet")
    assert [titles(main, who) for who in (OWNER, OTHER, GUARD)] == [["Found: something you asked about"], [], []]
    assert find(main, client, "Library, 2nd floor")["proactive_alerts"] == 0  # they are not owners
    assert [len(titles(main, who)) for who in (OWNER, OTHER, GUARD)] == [1, 1, 1]


def test_a_watch_never_answers_the_ownership_questions(main, client):
    watch(main, client, what="Milton")  # the brand, which only the AI's notes name
    find(main, client, "Library")
    assert titles(main, OWNER) == []


def test_one_alert_for_one_item_and_none_for_the_finder(main, client):
    lose(main, client, "student-centre")
    watch(main, client, what="bottle")
    watch(main, client, place_id="student-centre")
    watch(main, client, FINDER, what="bottle")
    find(main, client, "Student Centre")
    assert titles(main, OWNER) == ["Possible match where you went"] and titles(main, FINDER) == []


def test_watches_are_private_limited_and_can_be_removed(main, client):
    for body in ({}, {"what": "  "}, {"what": "!!"}, {"place_id": "moon"}):
        assert watch(main, client, **body).status_code == 400, body
    assert watch(main, client, what="x" * 41).status_code == 422
    first = watch(main, client, what="wallet").json()["id"]
    assert watch(main, client, what="Wallet ").json()["id"] == first
    for what in ("keys", "bag", "phone", "book"):
        assert watch(main, client, what=what).status_code == 200
    assert watch(main, client, what="card").status_code == 409
    assert watch(main, client, what="wallet").json()["id"] == first
    assert client.get("/api/watches", headers=auth(main, OTHER)).json()["watches"] == []
    assert client.delete(f"/api/watches/{first}", headers=auth(main, OTHER)).status_code == 404
    assert client.delete(f"/api/watches/{first}", headers=auth(main, OWNER)).status_code == 200
    mine = client.get("/api/watches", headers=auth(main, OWNER)).json()
    assert [w["what"] for w in mine["watches"]] == ["keys", "bag", "phone", "book"] and set(mine["watches"][0]) == {"id", "what", "place_id"}


def test_an_older_database_gets_the_new_parts(main, tmp_path):
    import sqlite3
    path = str(tmp_path / "old.db")
    main.DatabaseManager(path)
    with sqlite3.connect(path) as conn:
        conn.execute("DROP TABLE watches")
        conn.execute("ALTER TABLE items DROP COLUMN visited")
    db = main.DatabaseManager(path)
    assert db.get_watches() == [] and db.add_watch("a@b.c", "wallet", "", 5)
