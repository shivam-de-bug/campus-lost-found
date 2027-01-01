"""Ticks (seen) and replies in chats. Run: python -m pytest test_chat_seen.py"""
import pytest
from fastapi.testclient import TestClient

from app_for_tests import auth, load_app

ANA, BEN, GUARD, GUARD2 = "ana@iiitd.ac.in", "ben@iiitd.ac.in", "g@iiitd.ac.in", "g2@iiitd.ac.in"
THREAD = f"/api/chat/threads/guard_{ANA}"


@pytest.fixture()
def main(tmp_path):
    app = load_app(tmp_path)
    app.client = TestClient(app.app)
    return app


def say(main, who, body, **more):
    return main.client.post(THREAD, json={"body": body, **more}, headers=who).json()["id"]


def messages(main, who):
    return main.client.get(THREAD, headers=who).json()["messages"]


def see(main, who, last_id):
    return main.client.post(f"{THREAD}/seen", json={"last_id": last_id}, headers=who).status_code


def test_seen_only_once_the_other_side_opened_the_chat(main):
    ana, guard, guard2 = auth(main, ANA), auth(main, GUARD, "guard"), auth(main, GUARD2, "guard")
    first, second = say(main, ana, "hi"), say(main, ana, "hello?")
    messages(main, guard)  # loading it in advance is not reading it
    see(main, ana, second)
    assert [m["seen"] for m in messages(main, ana)] == [False, False]
    assert see(main, guard, first) == 200
    assert [m["seen"] for m in messages(main, ana)] == [True, False]
    assert see(main, guard, second) == see(main, guard, first) == 200  # never goes back
    answer = say(main, guard, "yes")
    see(main, guard2, answer)
    assert [m["seen"] for m in messages(main, guard)] == [True, True, False]  # a colleague does not count
    see(main, ana, answer)
    assert messages(main, guard)[-1]["seen"] is True


def test_only_people_of_the_chat_and_its_own_messages(main):
    ana = auth(main, ANA)
    hi = say(main, ana, "hi")
    other = main.db.add_chat_message(f"guard_{BEN}", BEN, "Ben", "student", "secret")
    assert see(main, auth(main, BEN), hi) == 403
    assert see(main, ana, other) == see(main, ana, 999) == 404
    reply = say(main, ana, "about that", reply_to=hi)
    stray = say(main, ana, "x", reply_to=other)
    assert {m["id"]: m["reply_to"] for m in messages(main, ana)} == {hi: None, reply: hi, stray: None}
