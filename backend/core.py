"""What every part of the server shares: the folders, the database and other services, and who is signed in."""
import base64
import hashlib
import hmac
import json
import os
import re
import time
import uuid
from typing import Optional
from urllib.parse import urlsplit

from fastapi import Depends, HTTPException, Request, UploadFile
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

import photos
import push
from database import DatabaseManager
from matcher_siglip import LostAndFoundMatcher
from notifications import NotificationService
from privacy import PrivacyProtector
from storage_manager import StorageManager
from telegram_bot import TelegramBotHandler
from vlm_service import VLMService

# Use the current directory as base
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(os.path.dirname(BASE_DIR), "frontend")

FOUND_DIR = os.path.join(BASE_DIR, "found_items")
FOUND_RAW_DIR = os.path.join(BASE_DIR, "found_items_raw")
LOST_DIR = os.path.join(BASE_DIR, "lost_items")
REGISTRY_DIR = os.path.join(BASE_DIR, "registry_items")
CHAT_MEDIA_DIR = os.path.join(BASE_DIR, "chat_media")
STATIC_DIR = os.path.join(FRONTEND_DIR, "static")
DIST_ASSETS_DIR = os.path.join(FRONTEND_DIR, "dist", "assets")

os.makedirs(FOUND_DIR, exist_ok=True)
os.makedirs(FOUND_RAW_DIR, exist_ok=True)
os.makedirs(LOST_DIR, exist_ok=True)
os.makedirs(REGISTRY_DIR, exist_ok=True)
os.makedirs(CHAT_MEDIA_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(DIST_ASSETS_DIR, exist_ok=True)

storage = StorageManager()
# Pull latest persistent data from Hugging Face Dataset BEFORE initializing SQLite
storage.download_data(BASE_DIR)

db = DatabaseManager(os.path.join(BASE_DIR, "database.db"))

matcher = LostAndFoundMatcher()
matcher.load(path=BASE_DIR)

privacy = PrivacyProtector()
vlm = VLMService(db=db)
notifier = NotificationService(db=db)
print(notifier.email_setup())
tg_handler = TelegramBotHandler(db, matcher, vlm, privacy, notifier, BASE_DIR, persist=lambda: storage.upload_data(BASE_DIR))

security = HTTPBearer(auto_error=False)
SECRET_KEY = os.environ.get("JWT_SECRET_KEY", "").strip()
if not SECRET_KEY:
    # Never fall back to a key that is in the repository: anyone could sign themselves in as a guard.
    SECRET_KEY = os.urandom(32).hex()
    print("SECURITY: JWT_SECRET_KEY is not set. Using a temporary key, so everyone is signed out on restart.")
STAFF_ROLES = ("guard", "admin")
notifier.push = push.PushSender(db, SECRET_KEY)
ALLOWED_EMAIL_DOMAIN = os.environ.get("ALLOWED_EMAIL_DOMAIN", "iiitd.ac.in").strip().lower()
PUBLIC_FRONTEND_URL = os.environ.get("PUBLIC_FRONTEND_URL", "https://campus-lost-found-rose-ten.vercel.app").rstrip("/")


def hash_password(password: str, salt: str = None) -> tuple[str, str]:
    if not salt:
        salt = os.urandom(16).hex()
    pw_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        100000,
    ).hex()
    return pw_hash, salt


def verify_password(password: str, pw_hash: str, salt: str) -> bool:
    test_hash, _ = hash_password(password, salt)
    return test_hash == pw_hash


def generate_token(user_data: dict) -> str:
    payload = {
        "email": user_data["email"],
        "role": user_data["role"],
        "name": user_data["name"],
        "roll_number": user_data.get("roll_number", "N/A"),
        "picture": user_data.get("picture", ""),
        "exp": time.time() + 86400,
    }
    header = {"alg": "HS256", "typ": "JWT"}
    header_b64 = base64.urlsafe_b64encode(json.dumps(header).encode()).decode().rstrip("=")
    payload_b64 = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
    msg = f"{header_b64}.{payload_b64}".encode()
    sig = hmac.new(SECRET_KEY.encode(), msg, hashlib.sha256).digest()
    sig_b64 = base64.urlsafe_b64encode(sig).decode().rstrip("=")
    return f"{header_b64}.{payload_b64}.{sig_b64}"


def verify_token(token: str) -> dict | None:
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return None
        header_b64, payload_b64, sig_b64 = parts
        msg = f"{header_b64}.{payload_b64}".encode()
        expected_sig = hmac.new(SECRET_KEY.encode(), msg, hashlib.sha256).digest()
        expected_sig_b64 = base64.urlsafe_b64encode(expected_sig).decode().rstrip("=")
        if not hmac.compare_digest(sig_b64, expected_sig_b64):
            return None
        rem = len(payload_b64) % 4
        if rem > 0:
            payload_b64 += "=" * (4 - rem)
        payload = json.loads(base64.urlsafe_b64decode(payload_b64.encode()).decode())
        if payload.get("exp", 0) < time.time():
            return None
        return payload
    except Exception:
        return None


def get_current_user(credentials: Optional[HTTPAuthorizationCredentials] = Depends(security)) -> dict:
    user = signed_in_user(credentials.credentials) if credentials else None
    if not user:
        raise HTTPException(status_code=401, detail="Session expired or invalid token")
    last_active[user["email"].lower()] = (user["role"], time.time())
    return user


# When each person last used the app, for "Online" in chats. Starts empty after a restart.
last_active: dict[str, tuple[str, float]] = {}


def signed_in_user(token: str) -> dict | None:
    """The account behind a token, with its role as it is now. A removed account is signed out
    at once instead of when its token expires."""
    payload = verify_token(token)
    account = db.get_user_by_email(payload["email"]) if payload and payload.get("email") else None
    return {**payload, "role": account["role"]} if account else None


ERASE_AFTER_SECONDS = 14 * 24 * 60 * 60
UNCLAIMED_AFTER_SECONDS = 30 * 24 * 60 * 60  # also in frontend/src/components/WaitingLongest.jsx
DELETED_KEPT_SECONDS = 7 * 24 * 60 * 60  # an admin can bring a deleted item back; after that it is erased
RESTORED_KEPT_SECONDS = 7 * 24 * 60 * 60  # a restored item stays at least this long, however old it is
UNDO_HANDOVER_SECONDS = 10 * 60


def just_restored(item: dict, now: int) -> bool:
    return now - (item.get("restored_at") or 0) < RESTORED_KEPT_SECONDS


def erase_photos(item: dict) -> bool:
    """Deletes every photo of an item here and in the dataset. If the dataset copy cannot be
    removed nothing is deleted and False is returned."""
    names = {os.path.basename(n) for n in photos.photo_names(item)}
    folders = (FOUND_DIR, FOUND_RAW_DIR, LOST_DIR)
    if not storage.delete_files([f"{os.path.basename(d)}/{n}" for d in folders for n in names]):
        return False
    for folder in folders:
        for name in names:
            path = os.path.join(folder, name)
            if os.path.isfile(path):
                try:
                    os.remove(path)
                except OSError as e:
                    print(f"Error removing file {path}: {e}")
    return True


def our_websites() -> list[str]:
    """Where the site runs: its address, and any others set for the server."""
    extra = os.environ.get("ALLOWED_FRONTEND_URLS", "").split(",")
    return [PUBLIC_FRONTEND_URL, *(u.strip().rstrip("/") for u in extra if u.strip())]


def _allowed_frontend(request: Request, url: Optional[str]) -> str:
    """Google sign-in returns to this address and QR tags lead to it, so it must be one of ours."""
    url = (url or "").rstrip("/")
    if url in our_websites():
        return url
    try:
        parts = urlsplit(url)
        host = request.url.hostname
        if url == f"{parts.scheme}://{parts.netloc}" and "@" not in parts.netloc and "\\" not in url:
            if parts.scheme == "https" and parts.port is None and parts.hostname == host:
                return url
            if parts.scheme == "http" and parts.hostname in ("localhost", "127.0.0.1"):
                return url
    except ValueError:
        pass
    return PUBLIC_FRONTEND_URL


def _require_admin(user: dict):
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Only administrators can do this")


MAX_PHOTO_BYTES = 10 * 1024 * 1024
TOO_LARGE = "This photo is too large. Please use one of up to 10 MB"


def save_photo(upload: UploadFile, path: str):
    """Writes an uploaded photo piece by piece, and stops with nothing left behind if it is too large."""
    size = 0
    try:
        with open(path, "wb") as f:
            while piece := upload.file.read(1024 * 1024):
                size += len(piece)
                if size > MAX_PHOTO_BYTES:
                    raise HTTPException(status_code=413, detail=TOO_LARGE)
                f.write(piece)
    except HTTPException:
        os.remove(path)
        raise


def _photo_name(prefix: str, upload: UploadFile) -> str:
    """A name of its own for an uploaded photo. Phones call every photo image.jpg, so two people
    sending one in the same second would otherwise overwrite each other's."""
    ext = os.path.splitext(upload.filename or "")[1].lower()
    return f"{prefix}{int(time.time())}_{uuid.uuid4().hex[:8]}{ext if re.fullmatch(r'[.][a-z0-9]{1,5}', ext) else '.jpg'}"
