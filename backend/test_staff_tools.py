"""Item history, undoing a handover, deleted items that can come back, and several items at once.
Run: python -m pytest test_staff_tools.py"""
import time

import pytest
from fastapi.testclient import TestClient

from app_for_tests import auth, load_app
from test_handover import ADMIN, DAY, FINDER, GUARD, OTHER, OWNER, add, hand_over, listed, photo_files, reclaim


@pytest.fixture()
def main(tmp_path):
    app = load_app(tmp_path)
    app.ensure_default_users()
    for who in (FINDER, OWNER, OTHER):
        auth(app, who)
    return app


@pytest.fixture()
def client(main):
    return TestClient(main.app)


def guard(main):
    return auth(main, GUARD, "guard")


def admin(main):
    return auth(main, ADMIN, "admin")


def history(main, client, name):
    return client.get(f"/api/items/{name}/history", headers=guard(main)).json()["events"]


def titles(main, email):
    return [n["title"] for n in main.db.get_notifications(email)]


def make_ready(main, client, monkeypatch, name):
    claim_id, _ = reclaim(main, client, monkeypatch, name, recommendation="needs_more_review", confidence=0.5)
    assert client.post(f"/api/claims/{claim_id}/decide", json={"decision": "approved"}, headers=guard(main)).status_code == 200
    return main.db.get_item_by_filename(name)["pickup_code"]


def test_history_tells_who_did_what(main, client, monkeypatch):
    name = add(main)
    client.put(f"/api/items/{name}/kept-at", json={"kept_at": "Gate 1, shelf B"}, headers=guard(main))
    client.put(f"/api/items/{name}", headers=guard(main), json={
        "description": "Id card", "location": "RND", "contact": "98765", "category": "ID Cards", "time_window": ""})
    code = make_ready(main, client, monkeypatch, name)
    client.post(f"/api/items/{name}/status", json={"status": "claimed", "pickup_code": code}, headers=guard(main))
    found = history(main, client, name)
    assert [e["action"] for e in found] == ["handed_over", "approved", "edited", "moved", "reported"]
    assert found[0]["by"] == GUARD and found[0]["role"] == "guard"
    assert "Library → RND" in found[2]["detail"]
    for secret in (code, "98765", "secret sticker"):
        assert secret not in str(found)


def test_history_of_an_item_from_before_the_log(main, client, monkeypatch):
    name = add(main)
    make_ready(main, client, monkeypatch, name)
    hand_over(main, client, name)
    with main.db.get_connection() as conn:
        conn.execute("DELETE FROM item_log")
        conn.execute("UPDATE items SET claimed_at = claimed_at + 1, status = 'claimed'")
    assert [e["action"] for e in history(main, client, name)] == ["handed_over", "approved", "reported"]


def test_history_is_only_for_staff(main, client):
    name = add(main)
    assert client.get(f"/api/items/{name}/history", headers=auth(main, FINDER)).status_code == 403


def test_undo_gives_the_same_code_back(main, client, monkeypatch):
    name = add(main)
    add(main, "lost_1.jpg", status="lost", reported_by=OTHER)
    code = make_ready(main, client, monkeypatch, name)
    client.post(f"/api/items/{name}/status", json={"status": "claimed", "pickup_code": code}, headers=guard(main))
    assert main.db.get_item_by_filename("lost_1.jpg")["status"] == "resolved"
    assert "Your find is back with its owner" in titles(main, FINDER)
    shown = next(i for i in client.get("/all-found", headers=guard(main)).json()["items"] if i["filename"] == name)
    assert shown["undo_until"] > time.time()
    assert client.post(f"/api/items/{name}/undo-handover", headers=auth(main, OTHER)).status_code == 403

    assert client.post(f"/api/items/{name}/undo-handover", headers=guard(main)).json()["new_status"] == "ready"
    item = main.db.get_item_by_filename(name)
    assert (item["status"], item["pickup_code"], item["claimed_at"]) == ("ready", code, None)
    assert main.db.get_item_by_filename("lost_1.jpg")["status"] == "lost"
    assert "Ready to collect" in titles(main, OTHER)
    assert "Your find is back with its owner" not in titles(main, FINDER) and "Not collected yet" in titles(main, FINDER)
    everyone = client.get("/all-found", headers=guard(main)).json()["items"]
    assert code not in str([i for i in everyone if i["filename"] == name])
    # Given again, and only the latest handover can be undone
    assert client.post(f"/api/items/{name}/status", json={"status": "claimed", "pickup_code": code}, headers=guard(main)).status_code == 200
    assert client.post(f"/api/items/{name}/undo-handover", headers=guard(main)).status_code == 200


def test_undo_ends_after_ten_minutes_or_a_dispute(main, client):
    old, disputed = add(main), add(main, "200_bag.jpg")
    hand_over(main, client, old)
    hand_over(main, client, disputed)
    with main.db.get_connection() as conn:
        conn.execute("UPDATE items SET claimed_at = claimed_at - 601 WHERE filename = ?", (old,))
        conn.execute("UPDATE handovers SET claimed_at = claimed_at - 601 WHERE filename = ?", (old,))
    client.post(f"/api/items/{disputed}/dispute", headers=auth(main, OTHER))
    for name in (old, disputed):
        assert client.post(f"/api/items/{name}/undo-handover", headers=guard(main)).status_code == 409
    assert main.db.get_item_by_filename(old)["status"] == "claimed"


def test_deleted_item_can_come_back(main, client, monkeypatch):
    name = add(main)
    code = make_ready(main, client, monkeypatch, name)
    assert client.delete(f"/api/items/{name}", headers=admin(main)).status_code == 200
    assert listed(main, client, GUARD, "guard") is None
    assert len(photo_files(main)) == 4
    assert client.get("/api/admin/deleted", headers=guard(main)).status_code == 403
    reply = client.get("/api/admin/deleted", headers=admin(main)).json()["items"]
    assert reply[0]["filename"] == name and code not in str(reply) and "secret" not in str(reply)

    assert client.post(f"/api/admin/deleted/{name}/restore", headers=admin(main)).status_code == 200
    item = main.db.get_item_by_filename(name)
    assert (item["status"], item["pickup_code"], item["hidden_detail"]) == ("ready", code, "secret sticker")
    assert "pickup_code" not in main.matcher.metadata[-1]
    assert main.matcher.index.ntotal == len(main.matcher.metadata) == 1
    assert [e["action"] for e in history(main, client, name)][:2] == ["restored", "deleted"]
    assert client.post(f"/api/admin/deleted/{name}/restore", headers=admin(main)).status_code == 404


def test_deleted_items_are_erased_after_a_week(main, client):
    name = add(main)
    client.delete(f"/api/items/{name}", headers=admin(main))
    now = int(time.time())
    assert not main.erase_deleted_items(now + 6 * DAY) and len(photo_files(main)) == 4
    assert main.erase_deleted_items(now + 7 * DAY + 5) and photo_files(main) == []
    assert main.db.get_deleted_items() == [] and main.db.get_log(name) == []


def test_restored_old_item_is_not_erased_at_once(main, client):
    name = add(main, age_days=40)
    client.delete(f"/api/items/{name}", headers=admin(main))
    client.post(f"/api/admin/deleted/{name}/restore", headers=admin(main))
    now = int(time.time())
    assert main.erase_unclaimed_items(now) == []
    assert main.erase_unclaimed_items(now + 8 * DAY) == [name]


def test_delete_now_and_students_own_reports_are_gone_for_good(main, client):
    first, second = add(main), add(main, "200_bag.jpg")
    client.delete(f"/api/items/{first}", headers=admin(main))
    assert client.delete(f"/api/admin/deleted/{first}", headers=admin(main)).status_code == 200
    assert client.delete(f"/api/items/{second}", headers=auth(main, FINDER)).status_code == 200
    assert photo_files(main) == [] and main.db.get_deleted_items() == []


def test_several_items_at_once(main, client):
    desk, other = add(main), add(main, "200_bag.jpg")
    lost = add(main, "lost_1.jpg", status="lost")
    names = [desk, other, lost, "nothing.jpg"]
    move = {"filenames": names, "kept_at": " Gate 2,  shelf A "}
    assert client.post("/api/items/move", json=move, headers=guard(main)).status_code == 403
    assert client.post("/api/items/delete", json={"filenames": names}, headers=guard(main)).status_code == 403
    assert client.post("/api/items/move", json=move, headers=admin(main)).json() == {"moved": 2}
    assert main.db.get_item_by_filename(other)["kept_at"] == "Gate 2, shelf A"
    assert main.db.get_item_by_filename(lost)["kept_at"] is None
    assert client.post("/api/items/delete", json={"filenames": [desk, lost, lost]}, headers=admin(main)).json() == {"deleted": 2}
    assert [i["filename"] for i in main.matcher.metadata] == [other]


def report(main, client, who, role="student"):
    """A found item reported on the website."""
    main.notifier.check_found_against_lost_and_registry = lambda *_a, **_k: []
    main.vlm.auto_tag_image = lambda *_a, **_k: {}
    main.privacy.blur_sensitive_regions = lambda *_a, **_k: {}
    sent = client.post("/report-found", headers=auth(main, who, role), files={"file": ("a.jpg", b"photo", "image/jpeg")},
                       data={"location": "Library", "contact": "1", "description": "Id card", "category": "ID Cards"}).json()
    return sent["filename"]


def seen_by(main, client, who, name):
    return next(i for i in client.get("/all-found", headers=auth(main, who)).json()["items"] if i["filename"] == name)


def test_nobody_is_sent_to_the_desk_before_a_guard_has_the_item(main, client, monkeypatch):
    name = report(main, client, FINDER)
    assert seen_by(main, client, OWNER, name)["not_received"] == 1
    assert client.put(f"/api/items/{name}/kept-at", json={"kept_at": "Gate 1"}, headers=guard(main)).status_code == 409
    assert client.post("/api/items/move", json={"filenames": [name], "kept_at": "Gate 1"}, headers=admin(main)).json() == {"moved": 0}
    code = make_ready(main, client, monkeypatch, name)
    # Approved: the owner waits without a code, and the finder is asked to bring it
    assert titles(main, OTHER)[0] == "Claim approved" and "Ready to collect" not in titles(main, OTHER)
    assert code not in str(main.db.get_notifications(OTHER))
    assert seen_by(main, client, OTHER, name)["pickup"] is None
    again = client.post("/api/claims/start", json={"item_filename": name}, headers=auth(main, OTHER)).json()
    assert again["not_received"] is True and again["pickup"] is None
    assert titles(main, FINDER) == ["Please hand in the item"]

    for who in (FINDER, OTHER):
        assert client.post(f"/api/items/{name}/received", headers=auth(main, who)).status_code == 403
    for _ in range(2):  # two guards at once: the owner is told once
        assert client.post(f"/api/items/{name}/received", headers=guard(main)).status_code == 200
    assert titles(main, OTHER).count("Ready to collect") == 1 and "Claim approved" not in titles(main, OTHER)
    assert titles(main, FINDER) == []
    assert seen_by(main, client, OTHER, name)["pickup"]["code"] == code
    assert [e["action"] for e in history(main, client, name)][0] == "received"


def test_handing_over_or_a_guards_own_report_counts_as_received(main, client):
    assert not main.db.get_item_by_filename(report(main, client, GUARD, "guard"))["not_received"]
    name = report(main, client, FINDER)
    assert client.post(f"/api/items/{name}/status", json={"status": "claimed", "claimed_by": OTHER, "claimed_by_name": "Owner"}, headers=guard(main)).json()["can_undo"]
    assert client.post(f"/api/items/{name}/undo-handover", headers=guard(main)).status_code == 200
    assert not main.db.get_item_by_filename(name)["not_received"]


def test_the_finder_is_reminded_and_the_owner_is_not(main, client, monkeypatch):
    name = report(main, client, FINDER)
    start = int(time.time())
    due = lambda days: main.reminders.run(main.db, main.matcher, main.notifier, start + int(days * DAY))
    assert not due(0.5) and due(1.1) and not due(2) and due(4.2) and not due(20)
    assert titles(main, FINDER) == ["Please hand in the item"] * 2
    make_ready(main, client, monkeypatch, name)
    main.reminders.run(main.db, main.matcher, main.notifier, start + 4 * DAY)
    assert "Reminder: collect your item" not in titles(main, OTHER)
    client.post(f"/api/items/{name}/received", headers=guard(main))
    assert main.reminders.run(main.db, main.matcher, main.notifier, int(time.time()) + 4 * DAY)
    assert "Reminder: collect your item" in titles(main, OTHER)
