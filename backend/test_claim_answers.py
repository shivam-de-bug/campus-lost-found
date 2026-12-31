"""The AI's expected answers help staff and must never reach the claimant.
Run: python -m pytest test_claim_answers.py"""
import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from app_for_tests import auth, load_app

QUESTIONS = ["What is held in the photo?", "Where was it lost?"]
AI = {"expected_answers": ["A paintbrush", None], "recommendation": "reject", "confidence": 0.8, "reasoning": "It is a paintbrush."}


@pytest.fixture()
def main(tmp_path, monkeypatch):
    app = load_app(tmp_path)
    app.db.add_item({"filename": "1_card.jpg", "location": "Library", "contact": "1", "description": "Id card", "category": "ID Cards",
                     "status": "held", "timestamp": 1, "reported_by": "finder@iiitd.ac.in"})
    monkeypatch.setattr(app.vlm, "api_key", "test")
    app.reply = dict(AI)
    monkeypatch.setattr(app.vlm, "_call_gemini", lambda *_a, **_k: json.dumps(app.reply))
    return app


def claim(main):
    return main.db.create_claim_verification({"item_filename": "1_card.jpg", "claimant_email": "c@iiitd.ac.in", "claimant_name": "C", "questions": QUESTIONS})


def test_staff_see_expected_answers_and_the_claimant_does_not(main):
    client, who = TestClient(main.app), auth(main, "c@iiitd.ac.in")
    sent = client.post(f"/api/claims/{claim(main)}/submit", json={"answers": ["Pencils", "Gym"]}, headers=who)
    assert sent.status_code == 200 and sent.json()["recommendation"] == "reject"
    own = client.get("/api/claims", headers=who)
    assert json.loads(own.json()["claims"][0]["answers_json"]) == ["Pencils", "Gym"]
    for r in (sent, own):
        assert "paintbrush" not in r.text and "expected" not in r.text and "reasoning" not in r.text
    for role in ("guard", "admin"):
        seen = client.get("/api/claims", headers=auth(main, f"{role}@iiitd.ac.in", role)).json()["claims"][0]
        assert json.loads(seen["expected_answers_json"]) == ["A paintbrush", None]
        assert seen["reasoning"] == "It is a paintbrush."


@pytest.mark.parametrize("expected", [None, "A paintbrush", ["only one"], ["a", "b", "c"]])
def test_answers_that_do_not_line_up_are_dropped(main, expected):
    main.reply["expected_answers"] = expected
    result = main.vlm.evaluate_claim({"filename": ""}, QUESTIONS, ["x", "y"])
    assert result["expected_answers"] == [] and result["recommendation"] == "reject"


@pytest.mark.parametrize("hidden", ["", "torn corner on page nine"])
def test_nobody_fails_because_the_ai_is_unavailable(main, monkeypatch, hidden):
    monkeypatch.setattr(main.vlm, "_call_gemini", lambda *_a, **_k: None)
    result = main.vlm.evaluate_claim({"filename": "", "hidden_detail": hidden}, QUESTIONS, ["x", "y"])
    assert result["recommendation"] == "needs_more_review" and "unavailable" in result["reasoning"]


@pytest.mark.parametrize("confidence", [None, "high"])
def test_an_odd_confidence_does_not_lose_the_answers(main, confidence):
    main.reply["confidence"] = confidence
    assert main.vlm.evaluate_claim({"filename": ""}, QUESTIONS, ["x", "y"])["confidence"] == 0.5


def test_existing_database_gets_the_new_column(main):
    with sqlite3.connect(main.db.db_path) as conn:
        conn.execute("ALTER TABLE claim_verifications DROP COLUMN expected_answers_json")
    old = claim(main)
    main.db._init_db()
    assert main.db.get_claim_verification(old)["expected_answers_json"] is None
