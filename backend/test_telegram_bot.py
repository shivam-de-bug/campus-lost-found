"""The bot only works for chats connected from a signed-in campus account.
Run: python -m pytest test_telegram_bot.py"""
import time

import pytest
from fastapi.testclient import TestClient

from app_for_tests import auth, load_app

ANA, BEN, CHAT, OTHER_CHAT = "ana@iiitd.ac.in", "ben@iiitd.ac.in", 11, 22


@pytest.fixture()
def main(tmp_path, monkeypatch):
    app = load_app(tmp_path)
    pw, salt = app.hash_password("x")
    for email, role in ((ANA, "student"), (BEN, "student"), ("guard@iiitd.ac.in", "guard")):
        app.db.add_user({"name": email.split("@")[0], "email": email, "password_hash": pw, "salt": salt, "role": role, "roll_number": "N/A", "created_at": 1})
    monkeypatch.setattr(app.tg_handler, "token", "1:abc")
    monkeypatch.setattr(app.tg_handler, "bot_username", lambda: "found_bot")
    monkeypatch.setattr(app.tg_handler, "_download_telegram_file", lambda *_: False)
    app.sent = []
    app.notifier.send_telegram = lambda chat, text: app.sent.append((str(chat), text)) or True
    return app


@pytest.fixture()
def client(main):
    return TestClient(main.app)


def say(main, text, chat=CHAT, kind="private"):
    return main.tg_handler.handle_update({"message": {"chat": {"id": chat, "type": kind}, "text": text}})["text"]


def tap(main, data, chat=CHAT):
    return main.tg_handler.handle_update({"callback_query": {"data": data, "message": {"chat": {"id": chat, "type": "private"}}}})["text"]


def new_code(main, client, email=ANA):
    return client.post("/api/telegram/link", headers=auth(main, email)).json()["code"]


def connect(main, client, email=ANA, chat=CHAT):
    assert email in say(main, f"/start {new_code(main, client, email)}", chat)


def add_item(main, name="1_a.jpg", **extra):
    main.db.add_item({"filename": name, "location": "Library", "contact": "x", "description": "Id card", "timestamp": int(time.time()), "reported_by": BEN, **extra})
    return name


def test_unconnected_chats_can_do_nothing(main):
    name = add_item(main)
    for text in ("/start", "/found", "/lost keys", "/search wallet", f"/verify {name}", "/cancel", "/unlink", "🔍 Search Item", "hello"):
        assert "Connect your campus account" in say(main, text), text
    assert "Connect your campus account" in tap(main, f"verify:{name}")
    assert main.db.get_claim_verifications() == []


def test_an_email_address_is_no_longer_enough(main):
    assert "wrong, already used or expired" in say(main, f"/link {ANA}")
    assert main.db.get_chat_id_by_email(ANA) is None


def test_old_unchecked_links_stop_working(main):
    with main.db.get_connection() as conn:
        conn.execute("INSERT INTO user_telegram (chat_id, user_email, state_json, updated_at) VALUES (?, ?, '{}', 1)", (str(CHAT), ANA))
    assert "Connect your campus account" in say(main, "/search wallet")
    main.notifier.notify_user(ANA, "t", "m")
    assert main.sent == []


def test_code_connects_once_and_expires(main, client):
    code = new_code(main, client)
    assert ANA in say(main, f"/link {code.lower()}")
    assert client.get("/api/telegram/link", headers=auth(main, ANA)).json() == {"configured": True, "connected": True}
    assert "wrong, already used or expired" in say(main, f"/link {code}", OTHER_CHAT)
    old = main.db.create_telegram_code(BEN, -1)
    assert "wrong, already used or expired" in say(main, f"/link {old}", OTHER_CHAT)
    first, second = new_code(main, client, BEN), new_code(main, client, BEN)
    assert "wrong, already used or expired" in say(main, f"/link {first}", OTHER_CHAT)
    assert BEN in say(main, f"/link {second}", OTHER_CHAT)


def test_an_account_has_one_chat(main, client):
    connect(main, client, chat=CHAT)
    connect(main, client, chat=OTHER_CHAT)
    assert main.db.get_chat_id_by_email(ANA) == str(OTHER_CHAT)
    assert "Connect your campus account" in say(main, "/found", CHAT)


def test_groups_are_refused(main, client):
    code = new_code(main, client)
    assert "private chat" in say(main, f"/link {code}", -5, "group")
    assert main.db.get_chat_id_by_email(ANA) is None


@pytest.mark.parametrize("how", ["bot", "website"])
def test_disconnecting_stops_access_and_alerts(main, client, how):
    connect(main, client)
    if how == "bot":
        assert "Disconnected" in say(main, "/unlink")
    else:
        assert client.delete("/api/telegram/link", headers=auth(main, ANA)).status_code == 200
    assert "Connect your campus account" in say(main, "/found")
    main.notifier.notify_user(ANA, "t", "m")
    assert main.sent == []


def test_deleted_accounts_lose_the_bot(main, client):
    connect(main, client)
    with main.db.get_connection() as conn:
        conn.execute("DELETE FROM users WHERE email = ?", (ANA,))
    assert "Connect your campus account" in say(main, "/found")


def test_alerts_go_to_the_connected_chat_without_markup_from_others(main, client):
    connect(main, client)
    main.notifier.notify_user(ANA, "QR Tag Scanned", 'Finder message: <a href="https://evil.example">sign in</a>')
    assert main.sent[0][0] == str(CHAT) and "<a " not in main.sent[0][1]


def test_lost_report_is_filed_under_the_real_account(main, client):
    connect(main, client)
    for text in ("/lost <b>keys</b>", "Others", "Library", "skip"):
        reply = say(main, text)
    assert "Lost Report Logged" in reply and "&lt;b&gt;keys" in reply
    assert [i["reported_by"] for i in main.db.get_items()] == [ANA]


def test_bot_claims_follow_the_website_rules(main, client, monkeypatch):
    monkeypatch.setattr(main.vlm, "generate_verification_questions", lambda _i: ["q1"])
    monkeypatch.setattr(main.vlm, "evaluate_claim", lambda *_: {"recommendation": "accept", "confidence": 0.99, "reasoning": ""})
    connect(main, client)
    mine = add_item(main, "2_b.jpg", reported_by=ANA)
    got = add_item(main, "3_c.jpg", status="claimed", claimed_by=ANA, claimed_at=5)
    lost = add_item(main, "lost_4.jpg", status="lost")
    assert "you reported" in tap(main, f"verify:{mine}")
    assert "already handed over to you" in tap(main, f"verify:{got}")
    assert "lost report" in tap(main, f"verify:{lost}")

    taken = add_item(main, "5_d.jpg", status="claimed", claimed_by=BEN, claimed_at=5)
    assert "Question 1/1" in tap(main, f"verify:{taken}")
    assert "A guard will decide" in say(main, "blue sticker")
    claim = main.db.get_claim_verifications(item_filename=taken)[0]
    assert (claim["claimant_email"], claim["admin_decision"]) == (ANA, "pending")
    assert main.db.get_notifications("guard@iiitd.ac.in")
    assert "already attempted" in tap(main, f"verify:{taken}")


@pytest.mark.parametrize("verdict, confidence, reply, decision", [
    ("accept", 0.95, "Passed", "auto_approved"),
    ("accept", 0.6, "A guard will decide", "pending"),
    ("needs_more_review", 0.95, "A guard will decide", "pending"),
    ("reject", 0.95, "Not confirmed", "pending"),
])
def test_bot_answers_reach_staff_and_follow_the_website_approval_rule(main, client, monkeypatch, verdict, confidence, reply, decision):
    monkeypatch.setattr(main.vlm, "generate_verification_questions", lambda _i: ["q1", "q2"])
    monkeypatch.setattr(main.vlm, "evaluate_claim", lambda *_: {"recommendation": verdict, "confidence": confidence, "reasoning": ""})
    connect(main, client)
    tap(main, f"verify:{add_item(main)}")
    say(main, "one")
    said = say(main, "two")
    assert reply in said
    item, = main.db.get_items()
    assert (item["status"] == "ready") is (decision == "auto_approved") and (item["pickup_code"] or "Passed") in said + "Passed"
    claim, = client.get("/api/claims", headers=auth(main, "guard@iiitd.ac.in", "guard")).json()["claims"]
    assert (claim["answers_json"], claim["recommendation"], claim["admin_decision"]) == ('["one", "two"]', verdict, decision)
    assert len(main.db.get_notifications(ANA)) == (decision == "auto_approved")


def test_bot_says_so_when_answers_are_not_saved(main, client, monkeypatch):
    monkeypatch.setattr(main.vlm, "generate_verification_questions", lambda _i: ["q1"])
    monkeypatch.setattr(main.vlm, "evaluate_claim", lambda *_: {"recommendation": "accept", "confidence": 0.95, "reasoning": ""})
    connect(main, client)
    tap(main, f"verify:{add_item(main)}")
    with main.db.get_connection() as conn:
        conn.execute("DELETE FROM claim_verifications")
    assert "could not be saved" in say(main, "one")


def test_website_claim_answers_cannot_be_retried(main, client, monkeypatch):
    monkeypatch.setattr(main.vlm, "generate_verification_questions", lambda _i: ["q1"])
    monkeypatch.setattr(main.vlm, "evaluate_claim", lambda *_: {"recommendation": "reject", "confidence": 0.9, "reasoning": ""})
    name, who = add_item(main), auth(main, ANA)
    ids = [client.post("/api/claims/start", json={"item_filename": name}, headers=who).json()["claim_id"] for _ in range(2)]
    assert ids[0] == ids[1]  # opening it again continues the same claim
    saved = []
    monkeypatch.setattr(main.storage, "upload_data", saved.append)
    codes = [client.post(f"/api/claims/{ids[0]}/submit", json={"answers": ["a"]}, headers=who).status_code for _ in range(2)]
    assert codes == [200, 403] and saved == [main.BASE_DIR]
    claim, = client.get("/api/claims", headers=auth(main, "guard@iiitd.ac.in", "guard")).json()["claims"]
    assert (claim["answers_json"], claim["recommendation"]) == ('["a"]', "reject")


def test_reports_use_the_connected_account_as_contact(main, client, monkeypatch):
    connect(main, client)
    monkeypatch.setattr(main.tg_handler, "_download_telegram_file", lambda _id, path: open(path, "wb").write(b"photo") > 0)
    monkeypatch.setattr(main.privacy, "blur_sensitive_regions", lambda *_a, **_k: {"blurred": False})
    monkeypatch.setattr(main.vlm, "auto_tag_image", lambda *_a, **_k: {"summary": "Keys"})

    replies = [say(main, "/found")]
    photo = {"message": {"chat": {"id": CHAT, "type": "private"}, "photo": [{"file_id": "p"}]}}
    replies.append(main.tg_handler.handle_update(photo)["text"])
    replies += [say(main, "Car keys"), tap(main, "val:Others"), say(main, "Main gate")]
    assert [f"Step {n}/5" in r for n, r in enumerate(replies, 1)] == [True] * 5
    assert "Found Item Reported" in say(main, "Red keyring")
    found = main.matcher.metadata[-1]
    assert (found["contact"], found["location"], found["hidden_detail"], found["status"]) == (ANA, "Main gate", "Red keyring", "held")

    replies = [say(main, "/lost"), tap(main, "val:skip"), say(main, "Umbrella"), tap(main, "val:Others"), say(main, "Library")]
    assert [f"Step {n}/5" in r for n, r in enumerate(replies, 1)] == [True] * 5
    assert "Lost Report Logged" in say(main, "Today 10am")
    lost = main.matcher.metadata[-1]
    assert (lost["contact"], lost["location"], lost["time_window"], lost["status"]) == (ANA, "Library", "Today 10am", "lost")
    assert not [r for r in replies if "contact" in r.lower()]


def test_report_begun_before_the_update_can_be_finished(main, client):
    connect(main, client)
    data = {"save_path": None, "location": "Library", "description": "Umbrella", "category": "Others", "time_window": "Today"}
    main.db.set_telegram_state(str(CHAT), {"mode": "lost", "step": "contact", "data": data})
    assert "Lost Report Logged" in say(main, "9999999999")
    assert (main.matcher.metadata[-1]["contact"], main.matcher.metadata[-1]["time_window"]) == (ANA, "Today")


def test_a_repeat_is_asked_about_before_it_is_added(main, client, monkeypatch, tmp_path):
    connect(main, client)
    name = add_item(main)
    same = main.db.get_item_by_filename(name)
    monkeypatch.setattr(main.notifier, "find_same_item", lambda *_: same)
    data = {"save_path": str(tmp_path / "2_b.jpg"), "description": "Card", "category": "ID Cards", "location": "Gym", "contact": ANA, "timestamp": 5}
    for reply, total in (("val:same", 1), ("val:different", 2)):
        main.db.set_telegram_state(str(CHAT), {"mode": "found", "step": "hidden_detail", "data": dict(data)})
        assert "Is it this one?" in say(main, "a red sticker") and len(main.db.get_items()) == 1
        assert "tap a button" in say(main, "hm")
        tap(main, reply)
        assert len(main.db.get_items()) == total
    assert main.db.get_item_by_filename("2_b.jpg")["hidden_detail"] == "a red sticker"
