"""Alerts that stay cleared, reminders, "Still missing?", the same item reported twice, and thanks
to the finder. Run: python -m pytest test_follow_ups.py"""
import time

import pytest

from app_for_tests import auth
from test_handover import ADMIN, DAY, FINDER, GUARD, OTHER, OWNER, add, client, listed, main  # noqa: F401
from test_ready_to_collect import decide, new_claim, ready, set_status  # noqa: F401


@pytest.fixture()
def saved(main, monkeypatch):
    """Counts the saves to the permanent storage."""
    calls = []
    monkeypatch.setattr(main.storage, "upload_soon", lambda *_a, **_k: calls.append(1))
    return calls


@pytest.fixture()
def people(main):
    for email, role in ((FINDER, "student"), (OWNER, "student"), (OTHER, "student"), (GUARD, "guard"), (ADMIN, "admin")):
        auth(main, email, role)


def titles(main, email):
    return [n["title"] for n in main.db.get_notifications(email)]


def run(main, days=0):
    return main.reminders.run(main.db, main.matcher, main.notifier, int(time.time()) + days * DAY)


# --- Alerts ---
def test_read_and_cleared_alerts_are_saved(main, client, saved):
    ids = [main.db.add_notification("Owner@iiitd.ac.in", "in_app", f"A{i}", "m") for i in range(3)]  # another spelling of the address
    me = auth(main, OWNER)
    assert client.post(f"/api/notifications/{ids[0]}/read", headers=me).status_code == 200
    assert [n["is_read"] for n in main.db.get_notifications(OWNER) if n["id"] == ids[0]] == [1]
    assert client.delete(f"/api/notifications/{ids[1]}", headers=me).status_code == 200
    assert len(saved) == 2
    assert {n["id"] for n in client.get("/api/notifications", headers=me).json()["notifications"]} == {ids[0], ids[2]}


def test_clearing_all_removes_every_alert_of_that_person_only(main, client, saved):
    for i in range(60):  # the list shows 50; the others must not turn up afterwards
        main.db.add_notification(OWNER, "in_app", f"A{i}", "m")
    main.db.add_notification(OTHER, "in_app", "Other", "m")
    assert client.delete("/api/notifications", headers=auth(main, OWNER)).status_code == 200
    assert titles(main, OWNER) == [] and titles(main, OTHER) == ["Other"] and saved
    assert client.delete("/api/notifications").status_code in (401, 403)


def test_a_burst_of_changes_is_saved_once(main, monkeypatch):
    from storage_manager import StorageManager
    storage = StorageManager(repo_id="x/y", token="t")
    done = []
    monkeypatch.setattr(storage, "upload_data", done.append)
    for _ in range(20):
        storage.upload_soon("dir", wait=0.2)
    time.sleep(0.6)
    assert done == ["dir"]


# --- Reminders ---
def test_the_owner_is_reminded_every_three_days_with_the_code(main, client, ready):
    name, _, code = ready
    sent = lambda: titles(main, OWNER).count(main.reminders.COLLECT_TITLE)  # noqa: E731
    run(main, 2)
    assert sent() == 0
    for day, total in ((3, 1), (4, 1), (6, 2), (9, 3), (13, 3)):
        run(main, day)
        assert sent() == total, day
    message = main.db.get_notifications(OWNER)[0]["message"]
    assert code in message and "Gate 1." in message and "shelf B" not in message
    assert sent() == 3 and main.reminders.COLLECT_TITLE not in titles(main, GUARD)


def test_staff_hear_once_about_items_that_leave_soon(main, people):
    add(main, "1_a.jpg", age_days=28, description="Red bag")
    add(main, "2_b.jpg", age_days=26.5, description="Blue cap")  # due within the next day: in the same list
    add(main, "3_c.jpg", age_days=5, description="New book")
    assert run(main) and not run(main)
    for email in (GUARD, ADMIN):
        assert titles(main, email) == ["Unclaimed items leave soon"]
    message = main.db.get_notifications(GUARD)[0]["message"]
    assert "Red bag, Blue cap" in message and "New book" not in message
    assert titles(main, OWNER) == []


# --- Still missing? ---
def lost(main, age_days):
    return add(main, "lost_1.jpg", age_days=age_days, status="lost", reported_by=OWNER, description="Black wallet")


def answer(main, client, name, yes, email=OWNER):
    return client.post(f"/api/items/{name}/still-missing", json={"still_missing": yes}, headers=auth(main, email)).status_code


def test_old_lost_reports_are_asked_about_then_closed(main, client):
    name = lost(main, 29)
    assert not run(main)
    assert run(main, 2) and not run(main, 3)
    assert titles(main, OWNER) == ["Still missing?"]
    assert listed(main, client, OWNER)["asked_at"] and "asked_at" not in listed(main, client, OTHER)
    assert run(main, 9)
    assert main.db.get_item_by_filename(name)["status"] == "resolved" and listed(main, client, OTHER) is None
    assert titles(main, OWNER)[0] == "Lost report closed"


def test_answering_keeps_or_closes_the_report(main, client):
    name = lost(main, 31)
    run(main)
    assert answer(main, client, name, True, OTHER) == 403
    assert answer(main, client, name, True) == 200
    assert not listed(main, client, OWNER).get("asked_at")
    assert not run(main, 20) and run(main, 31)  # asked again a month later
    assert answer(main, client, name, False) == 200
    assert main.db.get_item_by_filename(name)["status"] == "resolved"
    assert answer(main, client, name, True) == 409


# --- The same item twice ---
def report(main, client, **data):
    return client.post("/report-found", files={"file": ("a.jpg", b"photo", "image/jpeg")}, headers=auth(main, OTHER),
                       data={"location": "Library", "contact": "x", "description": "Card", "category": "ID Cards", "vlm_tags": '{"a": 1}', **data}).json()


@pytest.mark.parametrize("score,age,asks", [(0.8, 1, True), (0.7, 1, False), (0.95, 9, False)])
def test_a_likely_repeat_is_asked_about_before_saving(main, client, monkeypatch, score, age, asks):
    name = add(main, age_days=age)
    monkeypatch.setattr(main.matcher, "hybrid_search", lambda **_: [{"filename": name, "raw_score": score, "timestamp": time.time() - age * DAY}], raising=False)
    before = sorted(main.os.listdir(main.FOUND_DIR) + main.os.listdir(main.FOUND_RAW_DIR))
    r = report(main, client, ask_if_same="true")
    if asks:
        assert r == {"status": "same_item", "filename": name} and len(main.db.get_items()) == 1
        assert sorted(main.os.listdir(main.FOUND_DIR) + main.os.listdir(main.FOUND_RAW_DIR)) == before
        assert report(main, client)["status"] == "success"  # "No, it's different"
    else:
        assert r["status"] == "success"
    assert len(main.db.get_items()) == 2


# --- Thanks ---
def test_finder_hears_of_the_return_and_can_be_thanked_once(main, client, ready, people, saved):
    name, _, code = ready
    assert client.post(f"/api/items/{name}/thanks", json={}, headers=auth(main, OWNER)).status_code == 409  # not collected yet
    assert set_status(main, client, name, "claimed", pickup_code=code) == 200
    assert titles(main, FINDER)[0] == "Your find is back with its owner" and titles(main, OWNER)[0] == "Item collected"
    assert "Ready to collect" not in titles(main, OWNER)  # that code no longer works
    assert OWNER not in main.db.get_notifications(FINDER)[0]["message"] and FINDER not in main.db.get_notifications(OWNER)[0]["message"]
    assert listed(main, client, OWNER)["can_thank"] and "can_thank" not in listed(main, client, OTHER)
    thank = lambda who, note="": client.post(f"/api/items/{name}/thanks", json={"note": note}, headers=auth(main, who)).status_code  # noqa: E731
    assert thank(OTHER) == 403 and thank(OWNER, "x" * 301) == 422
    assert thank(OWNER, "You saved my week") == 200 and thank(OWNER) == 409
    assert "You saved my week" in main.db.get_notifications(FINDER)[0]["message"]
    assert "can_thank" not in listed(main, client, OWNER)


def test_items_added_by_staff_have_no_finder_to_thank(main, client, people):
    name = add(main, reported_by=GUARD)
    decide(main, client, new_claim(main, name))
    assert set_status(main, client, name, "claimed", pickup_code=main.db.get_item_by_filename(name)["pickup_code"]) == 200
    assert "Item collected" not in titles(main, OWNER) and "can_thank" not in listed(main, client, OWNER)


# --- Email and Google sign-in with the new steps ---
def test_the_code_is_also_emailed_and_gmail_staff_can_use_the_new_steps(main, client, monkeypatch):
    mails = []
    monkeypatch.setattr(main.notifier, "send_email", lambda *a: mails.append(a) or True)
    client.post("/api/staff", json={"email": "gate.guard@gmail.com", "name": "Gate", "role": "guard"}, headers=auth(main, ADMIN, "admin"))
    user = main._upsert_google_user({"email": "GateGuard+x@gmail.com", "email_verified": True, "name": "Gate"})
    me = {"Authorization": "Bearer " + main.generate_token(user)}
    owner = main._upsert_google_user({"email": "Asha@iiitd.ac.in", "email_verified": "true", "name": "Asha"})
    name = add(main)
    claim = new_claim(main, name, owner["email"])
    assert client.put(f"/api/items/{name}/kept-at", json={"kept_at": "Gate 1, shelf B"}, headers=me).status_code == 200
    assert client.post(f"/api/claims/{claim}/decide", json={"decision": "approved"}, headers=me).status_code == 200
    code = main.db.get_item_by_filename(name)["pickup_code"]
    [(to, subject, body)] = [m for m in mails if m[0] == "asha@iiitd.ac.in"]
    assert subject == "[404 Found] Ready to collect" and code in body and "Gate 1." in body and "/campus-map?to=gate-1" in body
    mine = client.get("/all-found", headers={"Authorization": "Bearer " + main.generate_token(owner)}).json()["items"][0]
    assert mine["pickup"]["code"] == code
    assert client.post(f"/api/items/{name}/status", json={"status": "claimed", "pickup_code": code}, headers=me).status_code == 200


