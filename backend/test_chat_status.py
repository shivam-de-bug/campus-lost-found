"""Chats show "Online" only while somebody on the other side is using the app.
Run: python -m pytest test_chat_status.py"""
import pytest
from fastapi.testclient import TestClient

from app_for_tests import auth, load_app

ANA, GUARD, ADMIN = "ana@iiitd.ac.in", "g@iiitd.ac.in", "a@iiitd.ac.in"


@pytest.fixture()
def main(tmp_path):
    app = load_app(tmp_path)
    app.client = TestClient(app.app)
    return app


def online(main, who):
    return {t["thread_id"]: t["online"] for t in main.client.get("/api/chat/threads", headers=who).json()["threads"]}


def test_a_desk_is_online_only_while_its_staff_are_active(main):
    ana, guard = auth(main, ANA), auth(main, GUARD, "guard")
    assert online(main, ana) == {f"guard_{ANA}": False, f"admin_{ANA}": False}
    main.client.get("/api/auth/me", headers=guard)
    assert online(main, ana) == {f"guard_{ANA}": True, f"admin_{ANA}": False}
    main.last_active[GUARD] = ("guard", main.time.time() - main.ONLINE_SECONDS - 1)
    assert online(main, ana)[f"guard_{ANA}"] is False


def test_staff_see_whether_the_student_is_active(main):
    main.db.add_chat_message(f"admin_{ANA}", ANA, "Ana", "student", "hi")
    admin = auth(main, ADMIN, "admin")
    assert online(main, admin) == {f"admin_{ANA}": False, "admin_desk": None}
    main.client.get("/api/auth/me", headers=auth(main, ANA))
    assert online(main, admin)[f"admin_{ANA}"] is True


def test_in_a_found_tip_chat_it_is_the_other_person(main):
    tip = main.db.create_lost_tip({"lost_filename": "x", "finder_email": "ben@iiitd.ac.in", "finder_name": "Ben", "owner_email": ANA,
                                   "handoff_type": "direct_connect", "note": "n", "proof_filename": None, "status": "accepted", "chat_thread_id": None})
    thread, ana = f"lost_tip_{tip}", auth(main, ANA)
    with main.db.get_connection() as conn:
        conn.execute("UPDATE lost_tips SET status = 'accepted', chat_thread_id = ? WHERE id = ?", (thread, tip))
    assert online(main, ana)[thread] is False
    main.client.get("/api/auth/me", headers=auth(main, "ben@iiitd.ac.in"))
    assert online(main, ana)[thread] is True
