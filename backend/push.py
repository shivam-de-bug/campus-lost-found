"""Notifications on people's phones and laptops, also while the site is closed (Web Push)."""
import base64
import hashlib
import json
import re
from urllib.parse import urlsplit

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

try:
    from pywebpush import WebPushException, webpush
except ImportError:  # the site works without it; nobody is offered notifications then
    webpush = None

# The browsers' own push services. The address comes from the browser, so nothing else is called.
PUSH_HOSTS = ("fcm.googleapis.com", "push.services.mozilla.com", "push.apple.com", "notify.windows.com")
P256_ORDER = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
KEEP_SECONDS = 24 * 60 * 60  # how long the service tries to reach a phone that is off


def is_push_service(endpoint: str) -> bool:
    try:
        url = urlsplit(endpoint)
        host, port = (url.hostname or "").lower(), url.port
    except ValueError:
        return False
    return url.scheme == "https" and port in (None, 443) and not url.username and any(
        host == known or host.endswith("." + known) for known in PUSH_HOSTS)


def _base64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def without_code(message: str) -> str:
    """A locked phone shows notifications to anyone, so the pickup code stays in the app."""
    return re.sub(r"Show the guard this code: \d+\.", "Open 404 Found to see your code.", message)


class PushSender:
    def __init__(self, db, secret_key: str):
        self.db = db
        # Made from the server's own secret, so that it stays the same without one more setting
        number = int.from_bytes(hashlib.sha512(f"web-push:{secret_key}".encode()).digest(), "big") % (P256_ORDER - 1) + 1
        key = ec.derive_private_key(number, ec.SECP256R1())
        self._private_key = _base64(number.to_bytes(32, "big"))
        self.public_key = _base64(key.public_key().public_bytes(
            serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)) if webpush else ""

    def send(self, user_email: str, title: str, message: str):
        if not webpush:
            return
        text = json.dumps({"title": title, "body": without_code(message)})
        for sub in self.db.get_push_subscriptions(user_email):
            try:
                webpush(
                    {"endpoint": sub["endpoint"], "keys": {"p256dh": sub["p256dh"], "auth": sub["auth"]}},
                    text,
                    vapid_private_key=self._private_key,
                    vapid_claims={"sub": "https://campus-lost-found-rose-ten.vercel.app"},
                    ttl=KEEP_SECONDS,
                    headers={"Urgency": "high"},
                    timeout=10,
                )
            except WebPushException as e:
                status = e.response.status_code if e.response is not None else None
                if status in (403, 404, 410):  # turned off on that device, or asked with an older key
                    self.db.delete_push_subscription(sub["endpoint"])
                else:
                    print(f"PUSH: failed ({status})")
            except Exception as e:  # never the address: whoever has it can reach the device
                print(f"PUSH: {type(e).__name__}")
