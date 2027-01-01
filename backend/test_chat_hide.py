"""Any message can be deleted from one's own view of a chat, without touching what others see.
Run: python -m pytest test_chat_hide.py"""
import pytest
from fastapi.testclient import TestClient

from app_for_tests import auth, load_app

ANA, BEN, GUARD = "ana@iiitd.ac.in", "ben@iiitd.ac.in", "g@iiitd.ac.in"
THREAD = f"guard_{ANA}"


@pytest.fixture()
def main(tmp_path):
    app = load_app(tmp_path)
    app.client = TestClient(app.app)
    return app


def hide(main, who, *ids):
    return main.client.post("/api/chat/messages/hide", json={"ids": ids}, headers=who).status_code


def view(main, who):
    thread = next(t for t in main.client.get("/api/chat/threads", headers=who).json()["threads"] if t["thread_id"] == THREAD)
    messages = main.client.get(f"/api/chat/threads/{THREAD}", headers=who).json()["messages"]
    return thread["last_msg"], thread["count"], [m["hidden"] for m in messages]


def test_removed_only_for_the_person_who_asked(main):
    ana, guard = auth(main, ANA), auth(main, GUARD, "guard")
    main.db.add_chat_message(THREAD, GUARD, "G", "guard", "hello")
    gone = main.db.add_chat_message(THREAD, ANA, "Ana", "student", "oops")
    assert main.client.delete(f"/api/chat/messages/{gone}", headers=ana).status_code == 200
    assert hide(main, ana, gone) == 200
    assert hide(main, ana, gone) == 200  # twice does no harm
    assert view(main, ana) == ("hello", 2, [False, True])
    assert view(main, guard) == ("🚫 This message was deleted", 2, [False, False])


def test_message_of_the_other_side_stays_for_them(main):
    ana, guard = auth(main, ANA), auth(main, GUARD, "guard")
    main.db.add_chat_message(THREAD, ANA, "Ana", "student", "hi")
    theirs = main.db.add_chat_message(THREAD, GUARD, "G", "guard", "hello")
    assert main.client.delete(f"/api/chat/messages/{theirs}", headers=ana).status_code == 403  # not for everyone
    assert hide(main, ana, theirs) == 200
    assert view(main, ana) == ("hi", 2, [False, True])
    assert view(main, guard) == ("hello", 2, [False, False])


def test_only_messages_of_own_chats(main):
    ana, ben = auth(main, ANA), auth(main, BEN)
    live = main.db.add_chat_message(THREAD, ANA, "Ana", "student", "hi")
    assert hide(main, ben, live) == 404
    assert hide(main, ana, live, 9999) == 404
    assert main.db.get_hidden_chat_ids(ANA) == set()
    assert main.client.post("/api/chat/messages/hide", json={"ids": [live]}).status_code == 401
