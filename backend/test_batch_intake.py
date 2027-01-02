"""A guard adds several found items at once. Run: python -m pytest test_batch_intake.py"""
import io
import json

import pytest
from fastapi.testclient import TestClient

from app_for_tests import auth, load_app

GUARD = "g@iiitd.ac.in"


@pytest.fixture
def main(tmp_path, monkeypatch):
    app = load_app(tmp_path)
    app.client, app.uploads = TestClient(app.app), []
    monkeypatch.setattr(app.privacy, "blur_sensitive_regions", lambda *_a, **_k: {})
    monkeypatch.setattr(app.vlm, "auto_tag_image", lambda *_a, **_k: {"summary": "Seen by the AI", "suggested_category": "Bags"})
    monkeypatch.setattr(app.storage, "upload_data", app.uploads.append)
    return app


def send(main, rows, sizes=None, role="guard", **more):
    sizes = sizes or [10] * len(rows)
    return main.client.post(
        "/api/items/batch-found", headers=auth(main, GUARD, role),
        data={"location": "Library", "contact": "111", "kept_at": " Gate 1,  shelf B ", "details": json.dumps(rows), **more},
        files=[("files", (f"{n}.jpg", io.BytesIO(b"x" * size), "image/jpeg")) for n, size in enumerate(sizes)])


def test_all_are_added_with_one_save(main):
    r = send(main, [{"description": "Black wallet", "category": "Accessories"}, {"description": "", "category": ""}])
    assert [x["status"] for x in r.json()["results"]] == ["success", "success"] and len(main.uploads) == 1
    first, second = (main.db.get_item_by_filename(x["filename"]) for x in r.json()["results"])
    assert (first["description"], first["category"]) == ("Black wallet", "Accessories")
    assert (second["description"], second["category"]) == ("Seen by the AI", "Bags")
    for item in (first, second):
        assert (item["status"], item["location"], item["kept_at"], item["reported_by"], item["not_received"]) == ("held", "Library", "Gate 1, shelf B", GUARD, 0)
    assert {i["filename"] for i in main.matcher.metadata} == {first["filename"], second["filename"]}


def test_one_that_fails_does_not_hold_up_the_others(main):
    r = send(main, [{"description": "A"}, {"description": "B"}, {"description": "C"}], [10, main.MAX_PHOTO_BYTES + 1, 10])
    assert [x["status"] for x in r.json()["results"]] == ["success", "error", "success"] and "10 MB" in r.json()["results"][1]["detail"]
    assert len(main.db.get_items()) == 2


def test_a_repeat_is_asked_about_but_not_within_the_batch(main, monkeypatch):
    main.db.add_item({"filename": "old.jpg", "location": "x", "contact": "x", "description": "Old", "category": "Bags",
                      "status": "held", "timestamp": 1, "reported_by": GUARD})
    monkeypatch.setattr(main.notifier, "find_same_item", lambda *_: {"filename": "old.jpg"})
    rows = [{"description": "A"}, {"description": "B", "ask_if_same": False}]
    assert [(x["status"], x["filename"] == "old.jpg") for x in send(main, rows).json()["results"]] == [("same_item", True), ("success", False)]
    monkeypatch.setattr(main.notifier, "find_same_item", lambda matcher, *_: matcher.metadata[-1])
    main.matcher.metadata.clear()
    main.matcher.metadata.append({"filename": "none.jpg"})
    assert [x["status"] for x in send(main, [{"description": "C", "ask_if_same": False}, {"description": "D"}]).json()["results"]] == ["success", "success"]


def test_who_may_and_what_is_refused(main):
    assert send(main, [{"description": "A"}], role="student").status_code == 403
    assert send(main, [{"description": "A"}] * 2, [10]).status_code == 422
    assert send(main, [{"description": "A"}] * 11).status_code == 422
    assert send(main, [], [10], details="nonsense").status_code == 422
    assert send(main, [{"description": "A"}], location="").status_code == 422
    assert main.db.get_items() == [] and main.uploads == []
