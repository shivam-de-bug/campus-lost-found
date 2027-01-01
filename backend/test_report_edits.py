"""Reporters correct their own open reports, dismiss their own alerts and hear about new messages.
Run: python -m pytest test_report_edits.py"""
import pytest
from fastapi.testclient import TestClient

from app_for_tests import auth, load_app

ANA, BEN = "ana@iiitd.ac.in", "ben@iiitd.ac.in"
NEW = {"description": " Black Casio watch ", "location": "LHC", "contact": "98", "category": "Accessories", "time_window": "Noon"}


@pytest.fixture()
def main(tmp_path):
    app = load_app(tmp_path)
    for name, status in (("1_watch.jpg", "held"), ("no_image_2.png", "lost"), ("3_pen.jpg", "claimed"), ("4_cap.jpg", "disputed")):
        app.db.add_item({"filename": name, "location": "Library", "contact": "1", "description": "Watch", "category": "Others",
                         "status": status, "timestamp": 1, "reported_by": ANA})
    app.matcher.metadata = app.db.get_items()
    app.client = TestClient(app.app)
    return app


def edit(main, name, who, **changes):
    return main.client.put(f"/api/items/{name}", json={**NEW, **changes}, headers=who)


def test_the_reporter_edits_and_everyone_sees_it(main):
    assert edit(main, "1_watch.jpg", auth(main, ANA)).status_code == 200
    saved = main.db.get_item_by_filename("1_watch.jpg")
    assert (saved["description"], saved["location"], saved["status"], saved["reported_by"]) == ("Black Casio watch", "LHC", "held", ANA)
    seen = main.client.get("/all-found", headers=auth(main, BEN)).json()["items"]
    assert "Black Casio watch" in [i["description"] for i in seen]


@pytest.mark.parametrize("role", ["guard", "admin"])
def test_staff_edit_any_item_and_only_its_words_change(main, role):
    who = auth(main, f"{role}@iiitd.ac.in", role)
    for name, status in (("1_watch.jpg", "held"), ("3_pen.jpg", "claimed"), ("4_cap.jpg", "disputed")):
        assert edit(main, name, who).status_code == 200
        saved = main.db.get_item_by_filename(name)
        assert (saved["description"], saved["status"], saved["reported_by"]) == ("Black Casio watch", status, ANA)


def test_another_student_cannot_edit_it(main):
    assert edit(main, "1_watch.jpg", auth(main, BEN)).status_code == 403
    assert main.db.get_item_by_filename("1_watch.jpg")["description"] == "Watch"


def test_closed_and_disputed_reports_stay_as_they_are(main):
    who = auth(main, ANA)
    assert edit(main, "3_pen.jpg", who).status_code == edit(main, "4_cap.jpg", who).status_code == 409
    assert edit(main, "missing.jpg", who).status_code == 404


@pytest.mark.parametrize("bad", [{"description": "   "}, {"location": ""}, {"category": "Cars"}, {"description": "x" * 1001}])
def test_bad_details_are_refused(main, bad):
    assert edit(main, "1_watch.jpg", auth(main, ANA), **bad).status_code in (400, 422)
    assert main.db.get_item_by_filename("1_watch.jpg")["description"] == "Watch"


def test_only_a_report_without_a_photo_is_indexed_again(main, monkeypatch):
    rebuilt = []
    monkeypatch.setattr(main.matcher, "rebuild_index", rebuilt.append)
    edit(main, "1_watch.jpg", auth(main, ANA))
    assert not rebuilt
    edit(main, "no_image_2.png", auth(main, ANA))
    assert len(rebuilt) == 1


def test_people_dismiss_only_their_own_alerts(main):
    mine = main.db.add_notification(ANA, "in_app", "Match", "m")
    main.db.add_notification(ANA, "telegram", "Match", "m")  # the copy sent to Telegram is not listed twice
    ana, ben = auth(main, ANA), auth(main, BEN)
    assert len(main.client.get("/api/notifications", headers=ana).json()["notifications"]) == 1
    assert main.client.delete(f"/api/notifications/{mine}", headers=ben).status_code == 404
    assert main.client.delete(f"/api/notifications/{mine}", headers=ana).status_code == 200
    assert main.client.get("/api/notifications", headers=ana).json()["notifications"] == []


def test_a_reply_alerts_the_student_once_until_read(main):
    ana, guard = auth(main, ANA), auth(main, "g@iiitd.ac.in", "guard")
    send = lambda who: main.client.post(f"/api/chat/threads/guard_{ANA}", json={"body": "hi"}, headers=who)
    assert send(ana).status_code == 200
    assert main.db.get_notifications(ANA) == []
    send(guard), send(guard)
    alerts = main.db.get_notifications(ANA)
    assert [(a["title"], a["message"]) for a in alerts] == [("New message", "Security sent you a message.")]
    main.db.mark_notification_read(alerts[0]["id"], ANA)
    send(guard)
    assert len(main.db.get_notifications(ANA)) == 2
