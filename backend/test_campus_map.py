"""Exact spots, floors, hotspots and opening hours. Run: python -m pytest test_campus_map.py"""
import json
import os
import re
import time

import pytest
from fastapi.testclient import TestClient

import places
from app_for_tests import auth, load_app

HERE = os.path.dirname(__file__)
SPOT, NEAR, FAR = "28.544100,77.272400", "28.544200,77.272400", "28.547500,77.273900"


@pytest.mark.parametrize("text, floor", json.load(open(os.path.join(HERE, "floor_cases.json"), encoding="utf-8")))
def test_reads_floors(text, floor):
    assert places.floor_of(text) == floor


def test_only_spots_on_campus_are_kept():
    assert places.clean_spot(f" {SPOT} ") == SPOT
    for bad in ("", None, "28.6139,77.2090", "nan,nan", "28.5441", "<b>,1"):
        assert places.clean_spot(bad) is None


def similarity():
    """location_similarity without loading the AI model's libraries"""
    source = open(os.path.join(HERE, "matcher_siglip.py"), encoding="utf-8").read()
    zones = re.search(r"^CAMPUS_ZONES = \{.*?^\}", source, re.S | re.M)[0]
    body = source[source.index("    @staticmethod\n    def _zone_for"):source.index("    @staticmethod\n    def time_similarity")]
    space = {n: getattr(places, n) for n in ("floor_of", "metres_apart", "place_of", "read_spot")}
    exec(f"{zones}\nclass M:\n{body}", space)
    return space["M"].location_similarity


def test_floor_and_spot_count_when_matching():
    near = similarity()
    same, other, unknown = near("Library, 2nd floor", "library second floor near stairs"), near("Library, 2nd floor", "Library, 1st floor"), near("Library, 2nd floor", "Library")
    assert same > unknown > other
    assert near("Football Ground", "Library", SPOT, NEAR) > near("Football Ground", "Library", SPOT, FAR)
    assert near("Library, 2nd floor", "Library, 1st floor", SPOT, SPOT) == other


@pytest.fixture
def app(tmp_path):
    main = load_app(tmp_path)
    return main, TestClient(main.app)


def test_spot_is_saved_and_follows_the_place(app):
    main, client = app
    me = auth(main, "s@iiitd.ac.in")
    sent = {"location": "Library, 2nd floor", "contact": "s@iiitd.ac.in", "description": "Blue bottle", "category": "Bottles", "spot": SPOT}
    name = client.post("/report-lost", data=sent, headers=me).json()["filename"]
    shown = lambda: next(i for i in client.get("/all-found", headers=me).json()["items"] if i["filename"] == name)["spot"]
    assert shown() == SPOT == main.db.get_item_by_filename(name)["spot"]
    edit = {k: sent[k] for k in ("location", "contact", "description", "category")}
    save = lambda **more: client.put(f"/api/items/{name}", json={**edit, **more}, headers=me).status_code
    assert save(description="Blue steel bottle") == 200 and shown() == SPOT  # an older page does not know of spots
    assert save(location="Student Centre") == 200 and shown() is None
    assert save(spot=NEAR) == 200 and shown() == NEAR
    assert save(spot="") == 200 and shown() is None


def test_hotspots_count_erased_items_too(app):
    main, client = app
    now = int(time.time())
    for name, location, status, days in (("a", "Library", "held", 1), ("b", "library 2nd floor", "lost", 2), ("c", "Hotel", "held", 1), ("d", "Library", "held", 60)):
        main.db.add_item({"filename": name, "location": location, "contact": "x", "status": status, "timestamp": now - days * 86400})
    assert main.db.archive_and_erase_item("a", None, now)
    get = lambda days, role: client.get(f"/api/analytics/places?days={days}", headers=auth(main, f"{role}@iiitd.ac.in", role))
    assert get(30, "student").status_code == 403
    assert get(30, "guard").json() == {"places": {"library": {"lost": 1, "found": 1}}, "elsewhere": 1}
    assert get(90, "admin").json()["places"]["library"] == {"lost": 1, "found": 2}


def test_admins_set_opening_hours(app):
    main, client = app
    student, admin = auth(main, "s@iiitd.ac.in"), auth(main, "a@iiitd.ac.in", "admin")
    hours = {"places": ["student-centre", "library"], "days": "01234", "opens": "09:00", "closes": "18:00"}
    assert client.get("/api/collection-hours", headers=student).json() == {"hours": {}}
    for who in (student, auth(main, "g@iiitd.ac.in", "guard")):
        assert client.put("/api/collection-hours", json=hours, headers=who).status_code == 403
    for bad in ({"places": ["nescafe"]}, {"places": ["nowhere"]}):
        assert client.put("/api/collection-hours", json={**hours, **bad}, headers=admin).status_code == 400
    for bad in ({"opens": "25:00"}, {"days": "77"}, {"places": []}):
        assert client.put("/api/collection-hours", json={**hours, **bad}, headers=admin).status_code == 422
    assert client.put("/api/collection-hours", json=hours, headers=admin).status_code == 200
    assert client.put("/api/collection-hours", json={**hours, "places": ["library"], "days": ""}, headers=admin).status_code == 200
    assert client.get("/api/collection-hours", headers=student).json()["hours"] == {"student-centre": {"days": "01234", "opens": "09:00", "closes": "18:00"}}
