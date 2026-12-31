"""The AI's expected answers help staff and must never reach the claimant.
Run: python -m pytest test_claim_answers.py"""
import json
import sqlite3
import sys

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
    app.vlm_asks = sys.modules[type(app.vlm).__module__].asks_where_or_when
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


@pytest.mark.parametrize("question, public", [
    ("Where and when did you misplace or lose this book on campus?", True),
    ("Where and approximately what time did you lose this item?", True),
    ("Which building did you leave it in?", True),
    ("On what date did you last see it?", True),
    ("Where is the scratch on the case?", False),
    ("What date is printed on the cover?", False),
    ("Is there a sticker on the left side?", False),
])
def test_questions_about_where_and_when_are_recognised(main, question, public):
    assert main.vlm_asks(question) is public


def test_nobody_is_asked_what_the_card_shows(main, monkeypatch):
    item = main.db.get_item_by_filename("1_card.jpg")
    asked = ["Where did you lose it?", "What name is printed?", "Any stickers?", "What colour is the strap?"]
    monkeypatch.setattr(main.vlm, "_call_gemini", lambda *_a, **_k: json.dumps(asked))
    assert main.vlm.generate_verification_questions(item) == asked[1:]
    monkeypatch.setattr(main.vlm, "_call_gemini", lambda *_a, **_k: None)
    backup = main.vlm.generate_verification_questions({"filename": "other.jpg"})
    assert len(backup) == 4 and not any(map(main.vlm_asks, backup))


def test_claim_opened_with_old_questions_gets_new_ones(main, monkeypatch):
    monkeypatch.setattr(main.vlm, "generate_verification_questions", lambda _i: ["What name is printed?"])
    client, who, old = TestClient(main.app), auth(main, "c@iiitd.ac.in"), claim(main)
    for _ in range(2):
        started = client.post("/api/claims/start", json={"item_filename": "1_card.jpg"}, headers=who).json()
        assert (started["claim_id"], started["questions"]) == (old, ["What name is printed?"])
    saved, = main.db.get_claim_verifications()
    assert json.loads(saved["questions_json"]) == ["What name is printed?"]


def test_answers_are_not_sent_to_students(main, monkeypatch):
    found = {"filename": "1_card.jpg", "status": "held", "reported_by": "finder@iiitd.ac.in", "description": "Id card",
             "hidden_detail": "SECRET-DETAIL", "vlm_tags": '{"unique_marks": "SECRET-MARK"}'}
    main.matcher.metadata = [found]
    monkeypatch.setattr(main.matcher, "hybrid_search", lambda **_k: [dict(found)], raising=False)
    client = TestClient(main.app)

    def seen(who):
        search = client.post("/search-lost", data={"text_query": "card", "use_rerank": "false"}, headers=who)
        assert len(search.json()["matches"]) == 1
        return client.get("/all-found", headers=who).text + search.text
    assert "SECRET" not in seen(auth(main, "c@iiitd.ac.in"))
    assert "SECRET-DETAIL" not in seen(auth(main, "finder@iiitd.ac.in"))
    staff = seen(auth(main, "guard@iiitd.ac.in", "guard"))
    assert "SECRET-DETAIL" in staff and "SECRET-MARK" in staff


@pytest.mark.parametrize("status", ["held", "claimed", "disputed", "lost"])
def test_reporters_details_reach_only_staff_and_the_reporter(main, monkeypatch, status):
    item = {"filename": "1_card.jpg", "status": status, "reported_by": "finder@iiitd.ac.in", "contact": "98765", "description": "Id card"}
    main.matcher.metadata = [item]
    monkeypatch.setattr(main.matcher, "hybrid_search", lambda **_k: [dict(item)], raising=False)
    client = TestClient(main.app)

    def seen(email, role="student"):
        who = auth(main, email, role)
        search = client.post("/search-lost", data={"text_query": "card", "use_rerank": "false"}, headers=who)
        items = client.get("/all-found", headers=who).json()["items"] + search.json()["matches"]
        assert len(items) == 2
        return [(i.get("reported_by"), i.get("contact")) for i in items]
    assert seen("c@iiitd.ac.in") == [(None, None)] * 2
    for person in (("finder@iiitd.ac.in",), ("guard@iiitd.ac.in", "guard"), ("admin@iiitd.ac.in", "admin")):
        assert seen(*person) == [("finder@iiitd.ac.in", "98765")] * 2


def test_a_tip_does_not_reveal_the_other_persons_email(main):
    main.db.create_lost_tip({"lost_filename": "lost_1.jpg", "finder_email": "f@iiitd.ac.in", "finder_name": "F", "owner_email": "o@iiitd.ac.in",
                             "handoff_type": "direct_connect", "note": "Found it", "proof_filename": None, "status": "pending"})
    client = TestClient(main.app)
    for mine, other in (("f@iiitd.ac.in", "o@iiitd.ac.in"), ("o@iiitd.ac.in", "f@iiitd.ac.in")):
        tips = client.get("/api/lost-tips", headers=auth(main, mine))
        assert len(tips.json()["tips"]) == 1 and mine in tips.text and other not in tips.text


def test_existing_database_gets_the_new_column(main):
    with sqlite3.connect(main.db.db_path) as conn:
        conn.execute("ALTER TABLE claim_verifications DROP COLUMN expected_answers_json")
    old = claim(main)
    main.db._init_db()
    assert main.db.get_claim_verification(old)["expected_answers_json"] is None
