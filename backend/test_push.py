"""Notifications on phones. Nothing is really sent. Run: python -m pytest test_push.py"""
import types

import pytest
from fastapi.testclient import TestClient

from app_for_tests import auth, load_app

ANA, BEN = "ana@iiitd.ac.in", "ben@iiitd.ac.in"
PHONE = "https://fcm.googleapis.com/fcm/send/abc"


@pytest.fixture()
def main(tmp_path, monkeypatch):
    app = load_app(tmp_path)
    app.client = TestClient(app.app)
    app.sent = []
    monkeypatch.setattr(app.push, "webpush", lambda sub, text, **_: app.sent.append((sub["endpoint"], text)))
    return app


def subscribe(main, who, endpoint=PHONE):
    return main.client.post("/api/push/subscribe", json={"endpoint": endpoint, "keys": {"p256dh": "a", "auth": "b"}}, headers=who).status_code


def test_alerts_reach_the_phone_without_the_pickup_code(main):
    assert subscribe(main, auth(main, ANA)) == 200
    main.notifier.notify_user(ANA, "Ready to collect", "Collect it from Gate 1. Show the guard this code: 4821. Bring your college ID.")
    main.notifier.notify_new_message(ANA, "Security sent you a message.")
    main.notifier.notify_user(BEN, "For Ben", "x")
    assert len(main.sent) == 2 and "4821" not in main.sent[0][1] and "Gate 1" in main.sent[0][1]


def test_a_device_belongs_to_the_last_person_who_signed_in(main):
    ana, ben = auth(main, ANA), auth(main, BEN)
    subscribe(main, ana)
    subscribe(main, ben)
    main.notifier.notify_user(ANA, "t", "m")
    assert main.sent == []
    main.client.post("/api/push/unsubscribe", json={"endpoint": PHONE}, headers=ana)  # not hers any more
    assert len(main.db.get_push_subscriptions(BEN)) == 1
    main.client.post("/api/push/unsubscribe", json={"endpoint": PHONE}, headers=ben)
    assert main.db.get_push_subscriptions(BEN) == []


@pytest.mark.parametrize("endpoint", [
    "http://fcm.googleapis.com/x", "https://localhost/x", "https://169.254.169.254/x", "https://evilfcm.googleapis.com.example.com/x",
    "https://notfcm-googleapis.com/x", "https://fcm.googleapis.com:22/x", "https://a@fcm.googleapis.com/x", "nonsense", "https://[x"])
def test_only_real_push_services_are_called(main, endpoint):
    assert subscribe(main, auth(main, ANA), endpoint) == 400


@pytest.mark.parametrize("status,left", [(410, 0), (404, 0), (403, 0), (500, 1)])
def test_devices_that_are_gone_are_forgotten(main, monkeypatch, status, left):
    subscribe(main, auth(main, ANA))

    def refuse(*_a, **_k):
        raise main.push.WebPushException("no", response=types.SimpleNamespace(status_code=status))
    monkeypatch.setattr(main.push, "webpush", refuse)
    main.notifier.notify_user(ANA, "t", "m")
    assert len(main.db.get_push_subscriptions(ANA)) == left


def test_key_stays_the_same_for_the_same_server_secret(main):
    make = lambda secret: main.push.PushSender(main.db, secret)
    assert make("a").public_key == make("a").public_key != make("b").public_key
    assert len(make("a").public_key) == 87


def test_what_is_sent_can_be_read_by_the_phone_and_is_signed(main, monkeypatch):
    import pywebpush
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    http_ece = pywebpush.http_ece
    phone = ec.generate_private_key(ec.SECP256R1())
    point = phone.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
    posted = []
    monkeypatch.setattr(main.push, "webpush", pywebpush.webpush)
    monkeypatch.setattr(pywebpush.requests, "post", lambda url, **kw: posted.append((url, kw)) or types.SimpleNamespace(status_code=201, text="", reason=""))
    main.db.save_push_subscription(PHONE, ANA, main.push._base64(point), main.push._base64(b"0123456789abcdef"))
    main.notifier.notify_user(ANA, "Hello", "there")
    (url, kw), = posted
    text = http_ece.decrypt(kw["data"], private_key=phone, auth_secret=b"0123456789abcdef", version="aes128gcm")
    assert url == PHONE and b'"Hello"' in text and b"there" in text
    headers = {k.lower(): v for k, v in kw["headers"].items()}
    assert main.notifier.push.public_key in headers["authorization"]
