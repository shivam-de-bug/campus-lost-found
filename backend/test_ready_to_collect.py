"""Approved items wait for their owner, who shows a code at the desk; and where staff keep items.
Run: python -m pytest test_ready_to_collect.py"""
import io
import json
import time

import pytest

from app_for_tests import auth
from test_handover import ADMIN, DAY, FINDER, GUARD, OTHER, OWNER, add, client, listed, main, start  # noqa: F401


def guard(main):
    return auth(main, GUARD, "guard")


def new_claim(main, name, email=OWNER, recommendation="needs_more_review"):
    claim = main.db.create_claim_verification({"item_filename": name, "claimant_email": email, "claimant_name": "Asha Rao", "questions": ["q"]})
    main.db.update_claim_evaluation(claim, ["a"], recommendation, 0.99, "")
    return claim


def decide(main, client, claim, decision="approved"):
    return client.post(f"/api/claims/{claim}/decide", json={"decision": decision}, headers=guard(main)).status_code


def set_status(main, client, name, status, **more):
    return client.post(f"/api/items/{name}/status", json={"status": status, **more}, headers=guard(main)).status_code


@pytest.fixture()
def ready(main, client):
    name = add(main, kept_at="Gate 1, shelf B")
    claim = new_claim(main, name)
    assert decide(main, client, claim) == 200
    return name, claim, main.db.get_item_by_filename(name)["pickup_code"]


def test_only_the_owner_gets_the_code(main, client, ready):
    name, _, code = ready
    assert len(code) == 4 and code.isdigit()
    assert listed(main, client, OWNER)["pickup"] == {"code": code, "place": "Gate 1"}
    assert start(client, main, name, OWNER).json()["pickup"]["code"] == code
    message = main.db.get_notifications(OWNER)[0]["message"]
    assert code in message and "Gate 1." in message and "shelf B" not in message
    for email, role in ((OTHER, "student"), (FINDER, "student"), (GUARD, "guard"), (ADMIN, "admin")):
        item = listed(main, client, email, role)
        assert item["status"] == "ready" and "pickup" not in item and "pickup_code" not in item
        found = client.post("/search-lost", data={"text_query": "card"}, headers=auth(main, email, role))
        assert "pickup_code" not in found.text
        assert (item.get("kept_at") == "Gate 1, shelf B") is (role != "student")
    assert f'"{code}"' not in json.dumps(main.matcher.metadata)  # what is saved beside the search index


def test_handed_over_only_with_the_right_code(main, client, ready):
    name, _, code = ready
    lost = add(main, "lost_9_card.jpg", status="lost", reported_by=OWNER)
    wrong = f"{(int(code) + 1) % 10000:04d}"
    assert set_status(main, client, name, "claimed", pickup_code=wrong) == 400
    assert set_status(main, client, name, "claimed", pickup_code="") == 400
    assert set_status(main, client, name, "claimed") == 400
    item = main.db.get_item_by_filename(name)
    assert (item["status"], item["claimed_at"]) == ("ready", None) and main.db.get_item_by_filename(lost)["status"] == "lost"

    assert set_status(main, client, name, "claimed", pickup_code=code) == 200
    item = main.db.get_item_by_filename(name)
    assert (item["status"], item["claimed_by"], item["claimed_by_name"], item["handed_over_by"], item["pickup_code"]) == ("claimed", OWNER, "Asha Rao", GUARD, None)
    assert item["claimed_at"] >= int(time.time()) - 5 and main.db.get_item_by_filename(lost)["status"] == "resolved"
    assert set_status(main, client, name, "claimed", pickup_code=code) == 409


def test_the_id_card_works_without_a_code(main, client, ready):
    name = ready[0]
    assert set_status(main, client, name, "claimed", claimed_by="2023504", claimed_by_name="Asha Rao") == 200
    item = main.db.get_item_by_filename(name)
    assert (item["claimed_by"], item["claimed_by_name"]) == (OWNER, "Asha Rao, 2023504")
    assert listed(main, client, OWNER)["claimed_by_me"] is True


def test_students_cannot_collect_or_put_back_through_the_route(main, client, ready):
    name, _, code = ready
    for body in ({"status": "claimed", "pickup_code": code}, {"status": "held"}):
        assert client.post(f"/api/items/{name}/status", json=body, headers=auth(main, OWNER)).status_code == 403
    assert client.put(f"/api/items/{name}/kept-at", json={"kept_at": "x"}, headers=auth(main, OWNER)).status_code == 403


def test_waiting_items_are_not_erased_and_get_30_days_after_going_back(main, client):
    name = add(main, age_days=60)
    claim = new_claim(main, name)
    decide(main, client, claim)
    later = int(time.time()) + 90 * DAY
    assert main.erase_unclaimed_items(later) == [] and main.erase_handed_over_items(later) == []
    assert set_status(main, client, name, "held") == 200
    item = main.db.get_item_by_filename(name)
    assert (item["status"], item["claimed_by"], item["pickup_code"]) == ("held", None, None)
    assert main.db.get_claim_verification(claim)["admin_decision"] == "not_collected"
    assert main.db.get_notifications(OWNER)[0]["title"] == "No longer kept for you"
    assert main.erase_unclaimed_items() == [] and main.erase_unclaimed_items(int(time.time()) + 31 * DAY) == [name]


def test_others_wait_but_can_dispute(main, client, ready):
    name, claim, code = ready
    assert start(client, main, name, OTHER).status_code == 403
    second = new_claim(main, name, OTHER)
    assert decide(main, client, second) == 409
    assert main.db.get_claim_verification(second)["admin_decision"] == "pending"
    assert client.post(f"/api/items/{name}/dispute", json={}, headers=auth(main, OTHER)).status_code == 200
    item = main.db.get_item_by_filename(name)
    assert (item["status"], item["claimed_by"], item["pickup_code"]) == ("disputed", OWNER, None)
    assert "pickup" not in listed(main, client, OWNER)
    assert set_status(main, client, name, "claimed", pickup_code=code) == 409
    assert main.db.get_notifications(OWNER)[0]["title"] == "Collection on hold"  # their code stopped working


def test_second_person_to_pass_goes_to_a_guard(main, client):
    name = add(main)
    first, second = (new_claim(main, name, e, "accept") for e in (OWNER, OTHER))
    yes = lambda c, e: client.post(f"/api/claims/{c}/confirm", json={"is_mine": True}, headers=auth(main, e))
    assert yes(first, OWNER).json()["pickup"]["place"] == "Student Centre security desk"
    assert yes(second, OTHER).status_code == 409
    assert main.db.get_item_by_filename(name)["claimed_by"] == OWNER


def test_the_finder_cannot_remove_an_item_that_is_being_collected(main, client, ready):
    assert client.delete(f"/api/items/{ready[0]}", headers=auth(main, FINDER)).status_code == 409
    assert client.delete(f"/api/items/{ready[0]}", headers=auth(main, ADMIN, "admin")).status_code == 200


def test_where_an_item_is_kept(main, client):
    def report(email, role, place):
        r = client.post("/report-found", files={"file": ("a.jpg", io.BytesIO(b"x"), "image/jpeg")}, headers=auth(main, email, role),
                        data={"location": "L", "contact": "1", "description": "Pen", "category": "Others", "kept_at": place})
        return main.db.get_item_by_filename(r.json()["filename"])
    assert report(GUARD, "guard", "  Gate 1,  shelf B ")["kept_at"] == "Gate 1, shelf B"
    mine = report(OTHER, "student", "my room")
    assert mine["kept_at"] is None
    assert client.post(f"/api/items/{mine['filename']}/received", headers=guard(main)).status_code == 200
    assert client.put(f"/api/items/{mine['filename']}/kept-at", json={"kept_at": "Main Gate"}, headers=guard(main)).status_code == 200
    data = client.get("/all-found", headers=guard(main)).json()
    assert set(data["kept_places"]) == {"Gate 1, shelf B", "Main Gate"}
    assert "kept_places" not in client.get("/all-found", headers=auth(main, OTHER)).json()
    lost = add(main, "lost_1.jpg", status="lost")
    assert client.put(f"/api/items/{lost}/kept-at", json={"kept_at": "x"}, headers=guard(main)).status_code == 404


def test_the_link_to_the_way_only_for_an_item_that_can_be_collected(main):
    item = {"status": "ready", "kept_at": "Library, shelf B"}
    assert main.claims.way_to(item).endswith("/campus-map?to=library")
    assert main.claims.way_to({"status": "ready"}).endswith("/campus-map?to=student-centre")
    assert main.claims.way_to({**item, "kept_at": "With Ravi"}) is None  # the map has no such place
    for other in (None, {**item, "status": "held"}, {**item, "not_received": 1}):
        assert main.claims.way_to(other) is None
