"""Handed-over items: who sees what, claiming again, disputes, and erasing after two weeks.
Run: python -m pytest test_handover.py"""
import os
import time

import pytest
from fastapi.testclient import TestClient

from app_for_tests import auth, load_app

DAY = 86400
FINDER, OWNER, OTHER = "finder@iiitd.ac.in", "owner@iiitd.ac.in", "other@iiitd.ac.in"
GUARD, ADMIN = "guard@iiitd.ac.in", "admin@iiitd.ac.in"


@pytest.fixture()
def main(tmp_path):
    app = load_app(tmp_path)
    app.ensure_default_users()
    return app


@pytest.fixture()
def client(main):
    return TestClient(main.app)


def add(main, name="100_card.jpg", age_days=1, status="held", **extra):
    item = {"filename": name, "location": "Library", "contact": "123", "description": "Id card", "category": "ID Cards",
            "status": status, "timestamp": int(time.time()) - age_days * DAY, "reported_by": FINDER,
            "hidden_detail": "secret sticker", "extra_photos": f'["x_{name}"]', **extra}
    main.db.add_item(item)
    main.matcher.metadata.append(main.db.get_item_by_filename(name))
    for folder in (main.FOUND_DIR, main.FOUND_RAW_DIR):
        for n in (name, f"x_{name}"):
            with open(os.path.join(folder, n), "wb") as f:
                f.write(b"photo")
    return name


def hand_over(main, client, name, role="guard", to=OWNER):
    email = GUARD if role == "guard" else ADMIN
    return client.post(f"/api/items/{name}/status", json={"status": "claimed", "claimed_by": to, "claimed_by_name": "Owner"}, headers=auth(main, email, role))


def listed(main, client, email=None, role="student"):
    items = client.get("/all-found", headers=auth(main, email, role) if email else {}).json()["items"]
    return items[0] if items else None


def photo_files(main):
    return os.listdir(main.FOUND_DIR) + os.listdir(main.FOUND_RAW_DIR)


def reclaim(main, client, monkeypatch, name, recommendation="accept", confidence=0.99):
    monkeypatch.setattr(main.vlm, "generate_verification_questions", lambda _i: ["q"])
    monkeypatch.setattr(main.vlm, "evaluate_claim", lambda *_: {"recommendation": recommendation, "confidence": confidence, "reasoning": ""})
    who = auth(main, OTHER)
    claim_id = client.post("/api/claims/start", json={"item_filename": name}, headers=who).json()["claim_id"]
    return claim_id, client.post(f"/api/claims/{claim_id}/submit", json={"answers": ["a"]}, headers=who).json()


@pytest.mark.parametrize("role,code", [("guard", 200), ("admin", 200), ("student", 403)])
def test_only_staff_can_close_an_item(main, client, role, code):
    name = add(main)
    r = client.post(f"/api/items/{name}/status", json={"status": "claimed"}, headers=auth(main, OTHER, role))
    assert r.status_code == code


def test_students_cannot_rewrite_the_handover_through_the_status_route(main, client):
    name = add(main)
    r = client.post(f"/api/items/{name}/status", json={"status": "disputed", "claimed_by": OTHER}, headers=auth(main, OTHER))
    assert r.status_code == 403


def test_handed_over_item_stays_visible_without_naming_the_recipient(main, client):
    name = add(main)
    hand_over(main, client, name)
    item = listed(main, client, OTHER)
    assert item["status"] == "claimed" and item["claimed_by_me"] is False
    assert item["erase_at"] - item["claimed_at"] == 14 * DAY
    assert not {"claimed_by", "claimed_by_name", "handed_over_by", "hidden_detail"} & set(item)
    assert listed(main, client, OWNER)["claimed_by_me"] is True
    assert listed(main, client, GUARD, "guard")["claimed_by"] == OWNER


def test_dispute_keeps_the_handover_record_and_alerts_staff(main, client):
    name = add(main)
    hand_over(main, client, name)
    assert client.post(f"/api/items/{name}/dispute", json={"reason": "mine"}, headers=auth(main, OTHER)).status_code == 200
    item = main.db.get_item_by_filename(name)
    assert (item["status"], item["claimed_by"], item["handed_over_by"]) == ("disputed", OWNER, GUARD)
    assert main.db.get_notifications(GUARD) and main.db.get_notifications(ADMIN)


def test_the_person_who_has_the_item_cannot_dispute_it(main, client):
    name = add(main)
    hand_over(main, client, name)
    assert client.post(f"/api/items/{name}/dispute", json={}, headers=auth(main, OWNER)).status_code == 409
    assert main.db.get_item_by_filename(name)["status"] == "claimed" and main.db.get_notifications(ADMIN) == []


def test_second_claim_is_never_approved_automatically(main, client, monkeypatch):
    name = add(main)
    hand_over(main, client, name)
    claim_id, res = reclaim(main, client, monkeypatch, name)
    assert (res["auto_approved"], res["contested"], res["photo_links"]) == (False, True, {})
    assert main.db.get_notifications(GUARD)
    # approving it keeps the item for the new person, until they collect it
    r = client.post(f"/api/claims/{claim_id}/decide", json={"decision": "approved"}, headers=auth(main, ADMIN, "admin"))
    assert r.status_code == 200
    item = main.db.get_item_by_filename(name)
    assert (item["status"], item["claimed_by"]) == ("ready", OTHER)


def test_recipient_cannot_claim_the_same_item_again(main, client):
    name = add(main)
    hand_over(main, client, name)
    assert client.post("/api/claims/start", json={"item_filename": name}, headers=auth(main, OWNER)).status_code == 403


def test_item_is_erased_after_two_weeks_leaving_only_text(main, client, monkeypatch):
    name, now = add(main), int(time.time())
    hand_over(main, client, name)
    main.db.add_notification(OWNER, "in_app", "t", "m", found_filename=name)
    assert main.erase_handed_over_items(now + 14 * DAY - 60) == []
    assert main.db.get_item_by_filename(name)

    monkeypatch.setattr(main, "ERASE_AFTER_SECONDS", -1)
    main.run_erase_job()
    assert main.db.get_item_by_filename(name) is None and listed(main, client, ADMIN, "admin") is None
    assert photo_files(main) == [] and main.db.get_notifications(OWNER) == []
    records = client.get("/api/admin/archive", headers=auth(main, ADMIN, "admin")).json()["items"]
    assert [(r["filename"], r["description"], r["claimed_by"], r["handed_over_by"]) for r in records] == [(name, "Id card", OWNER, GUARD)]
    assert not {"hidden_detail", "extra_photos", "vlm_tags"} & set(records[0])
    for role in ("guard", "student"):
        assert client.get("/api/admin/archive", headers=auth(main, OTHER, role)).status_code == 403


def test_disputed_and_reclaimed_items_wait_for_a_decision(main, client, monkeypatch):
    later = int(time.time()) + 20 * DAY
    disputed, contested = add(main, "1_a.jpg"), add(main, "2_b.jpg")
    for name in (disputed, contested):
        hand_over(main, client, name)
    client.post(f"/api/items/{disputed}/dispute", json={}, headers=auth(main, OTHER))
    monkeypatch.setattr(main.db, "has_open_reclaim", lambda *_a, real=main.db.has_open_reclaim: real(_a[0], _a[1] - 5))
    claim_id, _ = reclaim(main, client, monkeypatch, contested)
    assert main.erase_handed_over_items(later) == []
    client.post(f"/api/claims/{claim_id}/decide", json={"decision": "rejected"}, headers=auth(main, GUARD, "guard"))
    assert main.erase_handed_over_items(later) == [contested]


def test_nothing_is_erased_when_the_stored_photos_cannot_be(main, client, monkeypatch):
    name = add(main)
    hand_over(main, client, name)
    monkeypatch.setattr(main.storage, "delete_files", lambda _p: False)
    assert main.erase_handed_over_items(int(time.time()) + 20 * DAY) == []
    assert main.db.get_item_by_filename(name) and len(photo_files(main)) == 4


def test_old_handover_without_a_date_gets_two_weeks_from_now(main):
    name, now = add(main, status="claimed"), int(time.time())
    assert main.erase_handed_over_items(now) == []
    assert main.db.get_item_by_filename(name)["claimed_at"] == now
    assert main.erase_handed_over_items(now + 15 * DAY) == [name]


def test_startup_keeps_a_recent_handover_of_an_old_report(main):
    now = int(time.time())
    add(main, "old_held.jpg", age_days=40)
    add(main, "old_recent.jpg", age_days=40, status="claimed", claimed_at=now - DAY)
    add(main, "old_done.jpg", age_days=40, status="claimed", claimed_at=now - 15 * DAY)
    with TestClient(main.app):
        assert [i["filename"] for i in main.matcher.metadata] == ["old_recent.jpg"]
    assert {r["filename"]: r["status"] for r in main.db.get_item_archive()} == {"old_done.jpg": "claimed", "old_held.jpg": "unclaimed"}


def test_unclaimed_item_leaves_a_text_record_after_30_days(main, client):
    now = int(time.time())
    old, recent = add(main, "1_old.jpg", age_days=31), add(main, "2_recent.jpg", age_days=29)
    lost, disputed = add(main, "3_lost.jpg", age_days=40, status="lost"), add(main, "4_disputed.jpg", age_days=40, status="disputed")
    main.run_erase_job()
    assert {i["filename"] for i in main.db.get_items()} == {i["filename"] for i in main.matcher.metadata} == {recent, lost, disputed}
    assert not [f for f in photo_files(main) if old in f]
    record, = client.get("/api/admin/archive", headers=auth(main, ADMIN, "admin")).json()["items"]
    assert (record["filename"], record["status"], record["description"], record["location"], record["claimed_at"]) == (old, "unclaimed", "Id card", "Library", None)
    assert record["erased_at"] >= now and not {"hidden_detail", "extra_photos", "vlm_tags"} & set(record)


@pytest.mark.parametrize("recommendation,decision,waits", [
    ("needs_more_review", "pending", True), ("accept", "auto_approved", True),
    ("pending", "pending", False), ("reject", "pending", False), ("accept", "rejected", False),
])
def test_unclaimed_item_waits_for_a_claim_in_progress(main, recommendation, decision, waits):
    name = add(main, age_days=31)
    claim = main.db.create_claim_verification({"item_filename": name, "claimant_email": OTHER, "claimant_name": "O", "questions": ["q"]})
    main.db.update_claim_evaluation(claim, ["a"], recommendation, 0.9, "")
    if decision != "pending":
        main.db.decide_claim(claim, decision, GUARD)
    assert main.erase_unclaimed_items() == ([] if waits else [name])
    if decision == "auto_approved":  # never collected
        assert main.erase_unclaimed_items(int(time.time()) + 15 * DAY) == [name]


def test_unclaimed_item_stays_when_its_photos_cannot_be_erased(main, monkeypatch):
    name = add(main, age_days=31)
    monkeypatch.setattr(main.storage, "delete_files", lambda _p: False)
    assert main.erase_unclaimed_items() == [] and main.db.get_item_by_filename(name) and main.db.get_item_archive() == []


def test_existing_archive_records_count_as_handed_over(main, client):
    name = add(main)
    hand_over(main, client, name)
    assert main.erase_handed_over_items(int(time.time()) + 15 * DAY) == [name]
    with main.db.get_connection() as conn:
        conn.execute("ALTER TABLE item_archive DROP COLUMN status")
    main.db._init_db()
    assert main.db.get_item_archive()[0]["status"] == "claimed"


def test_erased_photos_are_removed_from_the_dataset_too(main):
    calls = []

    class Api:
        def list_repo_files(self, *_a, **_k):
            return ["found_items/a.jpg", "database.db"]

        def create_commit(self, **k):
            calls.append([o.path_in_repo for o in k["operations"]])

    main.storage.repo_id, main.storage.token, main.storage.api = "r", "t", Api()
    assert main.storage.delete_files(["found_items/a.jpg", "lost_items/a.jpg"])
    assert calls == [["found_items/a.jpg"]]


def test_messages_name_the_item_not_its_file(main, client):
    name = "100_card.jpg"
    add(main, name)
    claim = main.db.create_claim_verification({"item_filename": name, "claimant_email": OTHER, "claimant_name": "O", "questions": ["q"]})
    guard = auth(main, "guard@iiitd.ac.in", "guard")
    assert client.post(f"/api/claims/{claim}/decide", json={"decision": "rejected"}, headers=guard).status_code == 200
    message = main.db.get_notifications(OTHER)[0]["message"]
    assert name not in message and main.db.get_item_by_filename(name)["description"] in message


def start(client, main, name, email=OTHER):
    return client.post("/api/claims/start", json={"item_filename": name}, headers=auth(main, email))


def confirm(client, main, claim_id, is_mine, email=OTHER):
    return client.post(f"/api/claims/{claim_id}/confirm", json={"is_mine": is_mine}, headers=auth(main, email)).status_code


@pytest.mark.parametrize("confidence", [0.99, 0.6])
def test_yes_to_the_photo_keeps_the_item_for_its_owner(main, client, monkeypatch, confidence):
    name = add(main)
    claim_id, res = reclaim(main, client, monkeypatch, name, confidence=confidence)
    assert res["check_photo"] and list(res["photo_links"]) == [name]
    # Closed the window: claiming again goes on with the photo instead of refusing
    again = start(client, main, name).json()
    assert (again["claim_id"], again["check_photo"], again["confirmed"]) == (claim_id, True, False)
    assert confirm(client, main, claim_id, True) == 200
    assert "Student Centre security desk" in main.db.get_notifications(OTHER)[0]["message"]
    assert start(client, main, name).json()["confirmed"] is True
    assert confirm(client, main, claim_id, False) == 409
    claim = main.db.get_claim_verification(claim_id)
    assert (claim["owner_confirmed"], claim["admin_decision"]) == (1, "auto_approved")
    item = main.db.get_item_by_filename(name)
    assert (item["status"], item["claimed_by"], item["claimed_at"]) == ("ready", OTHER, None)


def test_no_to_the_photo_closes_the_claim(main, client, monkeypatch):
    name = add(main)
    claim_id, _ = reclaim(main, client, monkeypatch, name)
    assert confirm(client, main, claim_id, False) == 200
    claim = main.db.get_claim_verification(claim_id)
    assert (claim["owner_confirmed"], claim["admin_decision"], claim["decided_by"]) == (0, "rejected", OTHER)
    assert start(client, main, name).status_code == 403
    assert confirm(client, main, claim_id, True) == 409


def test_only_a_claimant_who_passed_can_confirm(main, client, monkeypatch):
    name = add(main)
    claim_id, res = reclaim(main, client, monkeypatch, name, recommendation="needs_more_review")
    assert not res["check_photo"] and confirm(client, main, claim_id, True) == 409
    passed, _ = reclaim(main, client, monkeypatch, add(main, "101_bag.jpg"))
    assert confirm(client, main, passed, True, OWNER) == 404
    hand_over(main, client, "101_bag.jpg")
    assert confirm(client, main, passed, True) == 409
    assert start(client, main, "101_bag.jpg").status_code == 403


def test_getting_one_item_back_leaves_other_lost_reports_open(main, client):
    name = add(main)
    same = add(main, "lost_5_card.jpg", status="lost", reported_by=OWNER)
    other = add(main, "lost_6_phone.jpg", status="lost", reported_by=OWNER, category="Electronics")
    hand_over(main, client, name)
    status = {i["filename"]: i["status"] for i in main.db.get_items()}
    assert (status[same], status[other]) == ("resolved", "lost")
    assert status == {i["filename"]: i["status"] for i in main.matcher.metadata}


def test_disputes_are_only_for_found_items_and_alert_staff_once(main, client):
    name, lost = add(main), add(main, "lost_7_bag.jpg", status="lost")
    who = auth(main, OTHER)
    assert client.post(f"/api/items/{lost}/dispute", json={}, headers=who).status_code == 409
    assert client.post(f"/api/items/{name}/dispute", json={}, headers=who).status_code == 409  # nobody has it yet
    hand_over(main, client, name)
    assert client.post(f"/api/items/{name}/dispute", json={}, headers=who).status_code == 200
    assert client.post(f"/api/items/{name}/dispute", json={}, headers=who).status_code == 409
    assert len(main.db.get_notifications(GUARD)) == 1


def test_a_claim_is_decided_once(main, client, monkeypatch):
    name = add(main)
    claim_id, _ = reclaim(main, client, monkeypatch, name, "needs_more_review", 0.5)
    guard = auth(main, GUARD, "guard")
    assert client.post(f"/api/claims/{claim_id}/decide", json={"decision": "rejected"}, headers=guard).status_code == 200
    assert client.post(f"/api/claims/{claim_id}/decide", json={"decision": "approved"}, headers=guard).status_code == 409
    assert main.db.get_item_by_filename(name)["status"] == "held"


def test_photos_with_the_same_name_do_not_overwrite_each_other(main):
    from types import SimpleNamespace
    photo = SimpleNamespace(filename="my photo #1.JPG")
    names = {main._photo_name("lost_", photo) for _ in range(50)}
    assert len(names) == 50 and all(n.startswith("lost_") and n.endswith(".jpg") and "#" not in n for n in names)
    assert main._photo_name("", SimpleNamespace(filename="odd.name/../x")).endswith(".jpg")
