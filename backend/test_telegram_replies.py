"""The bot answers inside Telegram's own request, so it works even if we cannot reach Telegram.
Run: python -m pytest test_telegram_replies.py"""
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient

import app_for_tests
from app_for_tests import load_app

SECRET = {"X-Telegram-Bot-Api-Secret-Token": "s3cret"}


class FakeTelegram:
    """Stands in for both HTTP clients and records the calls."""

    def __init__(self, answer):
        self.calls, self.answer = [], answer

    def post(self, url, json=None):
        self.calls.append((url.rsplit("/", 1)[-1], json))
        result = self.answer(*self.calls[-1])
        if isinstance(result, Exception):
            raise result
        return result

    def get(self, url):
        return self.post(url)

    def sent(self, method="sendMessage"):
        return [body for name, body in self.calls if name == method]


@pytest.fixture()
def main(tmp_path, monkeypatch):
    app = load_app(tmp_path)
    monkeypatch.setattr(app.tg_handler, "token", "1:abc")
    monkeypatch.setattr(app.tg_handler, "webhook_secret", "s3cret")
    monkeypatch.setattr(app.tg_handler, "secure_webhook", lambda: True)
    app.bot_module = __import__("telegram_bot")
    return app


def use(main, answer):
    fake = FakeTelegram(answer)
    main.tg_handler._http = [fake, fake]
    return fake


def ok(*_):
    return httpx.Response(200, json={"ok": True, "result": {"url": "https://x.example/hook"}})


def message(uid, text="/start"):
    return {"update_id": uid, "message": {"chat": {"id": 5, "type": "private"}, "text": text}}


def wait_for(condition, seconds=5):
    end = time.time() + seconds
    while not condition() and time.time() < end:
        time.sleep(0.02)
    assert condition()


def test_reply_is_instant_when_telegram_cannot_be_reached(main):
    release = threading.Event()

    def hang(*_):
        release.wait(10)
        return httpx.ConnectTimeout("handshake timed out")

    use(main, hang)
    with TestClient(main.app) as client:
        start = time.time()
        for uid in range(1, 6):
            r = client.post("/api/telegram/webhook", json=message(uid), headers=SECRET).json()
            assert r["method"] == "sendMessage" and "Connect your campus account" in r["text"]
        assert time.time() - start < 2
        release.set()


def test_slow_work_is_sent_separately_and_only_once(main, monkeypatch):
    monkeypatch.setattr(main.bot_module, "INLINE_REPLY_SECONDS", 0.2)
    release, runs = threading.Event(), []

    def slow(update):
        runs.append(update)
        release.wait(10)
        return main.tg_handler._reply("5", "done")

    monkeypatch.setattr(main.tg_handler, "handle_update", slow)
    fake = use(main, ok)
    with TestClient(main.app) as client:
        for _ in range(2):  # Telegram repeats it
            assert client.post("/api/telegram/webhook", json=message(1), headers=SECRET).json() == {"ok": True}
        release.set()
        wait_for(lambda: fake.sent())
        time.sleep(0.2)
    assert len(runs) == 1 and len(fake.sent()) == 1


def test_repeat_of_an_unanswered_update_gets_the_same_reply(main, monkeypatch):
    runs = []
    monkeypatch.setattr(main.tg_handler, "handle_update", lambda u: runs.append(u) or main.tg_handler._reply("5", "hi"))
    use(main, ok)
    with TestClient(main.app) as client:
        replies = [client.post("/api/telegram/webhook", json=message(1), headers=SECRET).json() for _ in range(2)]
    assert replies[0] == replies[1] and replies[0]["text"] == "hi" and len(runs) == 1


def test_a_crash_still_gets_a_reply(main, monkeypatch):
    monkeypatch.setattr(main.tg_handler, "handle_update", lambda _u: 1 / 0)
    use(main, ok)
    with TestClient(main.app) as client:
        assert "Something went wrong" in client.post("/api/telegram/webhook", json=message(1), headers=SECRET).json()["text"]


def test_calls_are_retried_only_when_they_cannot_have_arrived(main, monkeypatch):
    monkeypatch.setattr(main.bot_module.time, "sleep", lambda _s: None)
    answers = [httpx.ConnectTimeout("x"), httpx.Response(502), httpx.Response(200, json={})]
    fake = use(main, lambda *_: answers.pop(0))
    assert main.tg_handler._tg_api("sendMessage", {}) is True and len(fake.calls) == 3
    fake = use(main, lambda *_: httpx.ReadTimeout("x"))
    assert main.tg_handler._tg_api("sendMessage", {}) is False and len(fake.calls) == 1


def test_the_working_connection_is_used_first_next_time(main, monkeypatch):
    monkeypatch.setattr(main.bot_module.time, "sleep", lambda _s: None)
    bad, good = FakeTelegram(lambda *_: httpx.ConnectTimeout("x")), FakeTelegram(ok)
    main.tg_handler._http = [bad, good]
    for _ in range(3):
        assert main.tg_handler._tg_api("sendMessage", {})
    assert len(bad.calls) == 1 and len(good.calls) == 3


def test_securing_the_webhook_keeps_trying(main, monkeypatch):
    results = [False, OSError("x"), True]

    def attempt():
        result = results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(main.bot_module, "SECURE_RETRY_SECONDS", 0.01)
    monkeypatch.setattr(main.tg_handler, "secure_webhook", attempt)
    use(main, ok)
    with TestClient(main.app):
        wait_for(lambda: not results)


def test_secure_webhook_reregisters_the_same_address(main):
    fake = use(main, ok)
    handler = main.tg_handler
    assert type(handler).secure_webhook(handler) is True and handler.webhook_secured
    assert fake.sent("setWebhook") == [{"url": "https://x.example/hook", "secret_token": "s3cret"}]


def test_a_slow_website_search_does_not_hold_up_the_bot(main, monkeypatch):
    started, release = threading.Event(), threading.Event()

    def slow_search(**_):
        started.set()
        release.wait(10)
        return []

    monkeypatch.setattr(main.matcher, "hybrid_search", slow_search)
    use(main, ok)
    who = app_for_tests.auth(main, "s@iiitd.ac.in")
    with TestClient(main.app) as client:
        search = threading.Thread(target=client.post, args=("/search-lost",), kwargs={"data": {"text_query": "bag"}, "headers": who})
        search.start()
        assert started.wait(5)
        start = time.time()
        assert client.post("/api/telegram/webhook", json=message(1), headers=SECRET).json()["method"] == "sendMessage"
        assert time.time() - start < 1
        release.set()
        search.join()


def test_registering_from_another_computer_is_enough(main, monkeypatch):
    import register_telegram_webhook as script

    calls = []
    monkeypatch.setattr(script, "call", lambda token, method, payload=None: calls.append((method, payload)) or {"username": "found_bot"})
    assert script.register("1:abc", "https://srv.example/") == "found_bot"
    sent = calls[-1][1]
    assert sent["url"] == "https://srv.example/api/telegram/webhook"

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "1:abc")
    handler = main.bot_module.TelegramBotHandler(main.db, main.matcher, main.vlm, main.privacy, main.notifier, main.BASE_DIR)
    assert sent["secret_token"] == handler.webhook_secret

    # The server cannot reach Telegram, yet accepts messages and stops retrying
    tries = []
    monkeypatch.setattr(main.bot_module, "SECURE_RETRY_SECONDS", 0.05)
    monkeypatch.setattr(main.tg_handler, "secure_webhook", lambda: tries.append(1) and False)
    monkeypatch.setattr(main.tg_handler, "webhook_secret", sent["secret_token"])
    use(main, lambda *_: httpx.ConnectTimeout("x"))
    with TestClient(main.app) as client:
        head = {"X-Telegram-Bot-Api-Secret-Token": sent["secret_token"]}
        assert client.post("/api/telegram/webhook", json=message(1), headers=head).json()["method"] == "sendMessage"
        time.sleep(0.3)
        count = len(tries)
        time.sleep(0.5)
        assert main.tg_handler.webhook_secured and len(tries) == count
