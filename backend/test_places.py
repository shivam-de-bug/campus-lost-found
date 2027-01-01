"""Written locations and the places on the campus map. Run: python -m pytest test_places.py"""
import json
import os

import pytest
from fastapi.testclient import TestClient

from app_for_tests import auth, load_app
from places import MAIN_DESK, PLACE_BY_ID, place_of

# The website reads locations with the same cases (frontend/scripts/campus/check-places.mjs)
CASES = json.load(open(os.path.join(os.path.dirname(__file__), "place_cases.json"), encoding="utf-8"))


@pytest.mark.parametrize("text, place", CASES)
def test_reads_written_locations(text, place):
    assert place_of(text) == place


def test_every_name_means_its_own_place():
    for place in PLACE_BY_ID.values():
        assert place_of(place["name"]) == place["id"]
        assert place_of(f"{place['name']}, 2nd floor") == place["id"]
    assert place_of(None) is None
    assert PLACE_BY_ID[place_of(MAIN_DESK)]["collection"] == "main"


def test_items_carry_their_place(tmp_path):
    main = load_app(tmp_path)
    main.matcher.metadata.append({"filename": "a.jpg", "location": "lhc c01", "status": "held", "reported_by": "x@iiitd.ac.in", "kept_at": "Library desk"})
    items = TestClient(main.app).get("/all-found", headers=auth(main, "s@iiitd.ac.in")).json()["items"]
    assert items[0]["place_id"] == "lecture-hall-complex"
    assert "kept_at" not in items[0] and "reported_by" not in items[0]


def test_bot_buttons_are_known_places():
    from telegram_bot import PLACE_BUTTONS
    for button in PLACE_BUTTONS:
        assert place_of(button["text"]) and len(button["callback_data"].encode()) <= 64
