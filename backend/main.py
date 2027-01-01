from fastapi import BackgroundTasks, FastAPI, UploadFile, File, Form, Depends, HTTPException, Query, Request, WebSocket
from typing import List, Literal, Optional
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, RedirectResponse, StreamingResponse
import asyncio
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
import shutil, os, sys, time, logging, io, uuid
from urllib.parse import urlencode, urlsplit
import uvicorn
import hashlib
import hmac
import base64
import json
import re
import httpx
import qrcode

# Show each log line at once; Python holds them back when the log is not a terminal
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

# Use the current directory as base
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(os.path.dirname(BASE_DIR), "frontend")

from matcher_siglip import LostAndFoundMatcher
from storage_manager import StorageManager
from database import DatabaseManager
from privacy import PrivacyProtector
from vlm_service import VLMService
from notifications import NotificationService
from telegram_bot import TelegramBotHandler
from analytics import compute_analytics, reports_by_place
import claims
import history
import reminders
import photos
import places
import push
from live_map import LiveMap

# No public API docs: they would list every endpoint to visitors who are not signed in
app = FastAPI(title="404 Found - Smart Campus Lost & Found API", docs_url=None, redoc_url=None, openapi_url=None)

class SmallerAnswers(GZipMiddleware):
    """Lists are sent packed, about a tenth of the size. Photos are packed already, and live connections must not wait."""
    async def __call__(self, scope, receive, send):
        photo = re.match(r"/(found_items|lost_items|registry_items|chat_media)/", scope.get("path", ""))
        await (self.app if photo or scope.get("path", "").endswith("/stream") else super().__call__)(scope, receive, send)


app.add_middleware(SmallerAnswers, minimum_size=1000, compresslevel=6)

# Add CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    max_age=7200,  # browsers ask for permission before each kind of request; let them remember the answer
)

# Ensure directories exist locally
FOUND_DIR = os.path.join(BASE_DIR, "found_items")
FOUND_RAW_DIR = os.path.join(BASE_DIR, "found_items_raw")
LOST_DIR = os.path.join(BASE_DIR, "lost_items")
REGISTRY_DIR = os.path.join(BASE_DIR, "registry_items")
CHAT_MEDIA_DIR = os.path.join(BASE_DIR, "chat_media")
STATIC_DIR = os.path.join(FRONTEND_DIR, "static")
DIST_ASSETS_DIR = os.path.join(FRONTEND_DIR, "dist", "assets")
USERS_FILE = os.path.join(BASE_DIR, "users.json")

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

# Mount Static Directories
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
# User uploads are served by routes further down, not mounts: they need a signed link.
app.mount("/assets", StaticFiles(directory=DIST_ASSETS_DIR), name="assets")

# JWT security setup
security = HTTPBearer(auto_error=False)
SECRET_KEY = os.environ.get("JWT_SECRET_KEY", "").strip()
if not SECRET_KEY:
    # Never fall back to a key that is in the repository: anyone could sign themselves in as a guard.
    SECRET_KEY = os.urandom(32).hex()
    print("SECURITY: JWT_SECRET_KEY is not set. Using a temporary key, so everyone is signed out on restart.")
STAFF_ROLES = ("guard", "admin")
notifier.push = push.PushSender(db, SECRET_KEY)
ALLOWED_EMAIL_DOMAIN = os.environ.get("ALLOWED_EMAIL_DOMAIN", "iiitd.ac.in").strip().lower()
GOOGLE_CLIENT_ID = os.environ.get("GOOGLE_CLIENT_ID", "").strip()
GOOGLE_CLIENT_SECRET = os.environ.get("GOOGLE_CLIENT_SECRET", "").strip()
GOOGLE_REDIRECT_URI = os.environ.get("GOOGLE_REDIRECT_URI", "").strip()
PUBLIC_FRONTEND_URL = os.environ.get("PUBLIC_FRONTEND_URL", "https://campus-lost-found-rose-ten.vercel.app").rstrip("/")


# Cryptography helpers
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


def ensure_default_users():
    users = db.get_users()
    if not users:
        roles = ["student", "guard", "admin"]
        for role in roles:
            pw_hash, salt = hash_password(f"{role}123")
            db.add_user({
                "name": f"Demo {role.capitalize()}",
                "email": f"{role}@iiitd.ac.in",
                "password_hash": pw_hash,
                "salt": salt,
                "role": role,
                "roll_number": "2023504" if role == "student" else "N/A",
                "created_at": int(time.time()),
            })


def get_current_user(credentials: Optional[HTTPAuthorizationCredentials] = Depends(security)) -> dict:
    user = signed_in_user(credentials.credentials) if credentials else None
    if not user:
        raise HTTPException(status_code=401, detail="Session expired or invalid token")
    last_active[user["email"].lower()] = (user["role"], time.time())
    return user


# When each person last used the app, for "Online" in chats. Starts empty after a restart.
last_active: dict[str, tuple[str, float]] = {}
ONLINE_SECONDS = 5 * 60


def signed_in_user(token: str) -> dict | None:
    """The account behind a token, with its role as it is now. A removed account is signed out
    at once instead of when its token expires."""
    payload = verify_token(token)
    account = db.get_user_by_email(payload["email"]) if payload and payload.get("email") else None
    return {**payload, "role": account["role"]} if account else None


# Players of the explore game on the campus map. Asks for the sign-in itself, as its first message.
live_map = LiveMap(signed_in_user)


@app.websocket("/ws/map")
async def live_map_socket(ws: WebSocket):
    await live_map.serve(ws)


# ======================================================================
# Uploaded files: only through the signed links that signed-in API responses contain
# ======================================================================
def _send_photo(path: str, small: bool):
    """The file as it is, or its copy in the size of a card. Only after the link was checked."""
    headers = {"Cache-Control": "private, max-age=3600", "X-Content-Type-Options": "nosniff"}
    copy = photos.small_copy(path) if small else None
    return Response(copy, media_type="image/jpeg", headers=headers) if copy else FileResponse(path, headers=headers)


def _serve_photo(directory: str, folder: str, filename: str, expires, sig, small: bool = False):
    if folder == "found_items" and photos.is_valid(SECRET_KEY, f"unedited/{folder}", filename, expires, sig):
        # Older items may have no separate upload; staff then get the usual copy
        raw = photos.safe_file(FOUND_RAW_DIR, filename) or photos.safe_file(directory, filename)
        if not raw:
            raise HTTPException(status_code=404, detail="Photo not found")
        return _send_photo(raw, small)
    if folder == "found_items" and photos.is_valid(SECRET_KEY, f"clean/{folder}", filename, expires, sig):
        raw = photos.safe_file(FOUND_RAW_DIR, filename) or photos.safe_file(directory, filename)
        clean = photos.clean_copy(raw) if raw else None
        if clean is None:
            raise HTTPException(status_code=404, detail="Photo not found")
        return Response(clean, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})
    original = photos.is_valid(SECRET_KEY, folder, filename, expires, sig) or photos.is_valid(SECRET_KEY, f"unedited/{folder}", filename, expires, sig)
    if not original and not photos.is_valid(SECRET_KEY, f"blurred/{folder}", filename, expires, sig):
        raise HTTPException(status_code=401, detail="Sign in to see this photo")
    path = photos.safe_file(directory, filename)
    if not path:
        raise HTTPException(status_code=404, detail="Photo not found")
    if original:
        return _send_photo(path, small)
    blurred = photos.blurred_copy(path)
    if blurred is None:
        raise HTTPException(status_code=404, detail="Photo not found")
    return Response(blurred, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


@app.get("/found_items/{filename}")
def found_photo(filename: str, expires: Optional[str] = None, sig: Optional[str] = None, small: bool = False):
    return _serve_photo(FOUND_DIR, "found_items", filename, expires, sig, small)


@app.get("/lost_items/{filename}")
def lost_photo(filename: str, expires: Optional[str] = None, sig: Optional[str] = None, small: bool = False):
    return _serve_photo(LOST_DIR, "lost_items", filename, expires, sig, small)


@app.get("/registry_items/{filename}")
def registry_photo(filename: str, expires: Optional[str] = None, sig: Optional[str] = None):
    return _serve_photo(REGISTRY_DIR, "registry_items", filename, expires, sig)


@app.get("/chat_media/{filename}")
def chat_photo(filename: str, expires: Optional[str] = None, sig: Optional[str] = None):
    return _serve_photo(CHAT_MEDIA_DIR, "chat_media", filename, expires, sig)


# Pydantic models
class RegisterRequest(BaseModel):
    email: str
    password: str
    name: str
    roll_number: str = "N/A"
    role: str = "student"


class StaffRequest(BaseModel):
    name: str
    email: str
    role: str


class LoginRequest(BaseModel):
    email: str
    password: str


class GoogleAuthRequest(BaseModel):
    id_token: str


class StatusRequest(BaseModel):
    status: str
    claimed_by: Optional[str] = None
    claimed_by_name: Optional[str] = None
    pickup_code: Optional[str] = None


class KeptAtRequest(BaseModel):
    kept_at: str = Field(default="", max_length=80)


class ItemsRequest(BaseModel):
    filenames: List[str] = Field(min_length=1, max_length=500)


class MoveItemsRequest(ItemsRequest):
    kept_at: str = Field(min_length=1, max_length=80)


class EditReportRequest(BaseModel):
    description: str = Field(min_length=1, max_length=1000)
    location: str = Field(min_length=1, max_length=200)
    contact: str = Field(min_length=1, max_length=200)
    category: Literal["Electronics", "Bottles", "ID Cards", "Bags", "Books", "Accessories", "Others"]
    time_window: str = Field(default="", max_length=200)
    spot: Optional[str] = Field(default=None, max_length=40)  # left out by pages from before there were spots


class DeskHoursRequest(BaseModel):
    places: List[str] = Field(min_length=1, max_length=60)
    days: str = Field(pattern=r"^0?1?2?3?4?5?6?$")
    opens: str = Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    closes: str = Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")


class DisputeRequest(BaseModel):
    reason: Optional[str] = ""


class TranslateRequest(BaseModel):
    texts: List[str]
    target: Optional[str] = "hinglish"


class ClaimStartRequest(BaseModel):
    item_filename: str


class ClaimSubmitRequest(BaseModel):
    answers: List[str]


class ClaimConfirmRequest(BaseModel):
    is_mine: bool


class ClaimDecisionRequest(BaseModel):
    decision: str  # "approved" | "rejected"


class StillMissingRequest(BaseModel):
    still_missing: bool


class ThanksRequest(BaseModel):
    note: str = Field("", max_length=300)


class QRNotifyRequest(BaseModel):
    message: str = ""
    location: str = ""
    contact: str = ""


class ChatMessageRequest(BaseModel):
    body: str
    reply_to: Optional[int] = None


class SeenRequest(BaseModel):
    last_id: int


class PushKeys(BaseModel):
    p256dh: str = Field(max_length=200)
    auth: str = Field(max_length=100)


class PushSubscription(BaseModel):
    endpoint: str = Field(max_length=1000)
    keys: PushKeys


class WatchRequest(BaseModel):
    what: str = Field("", max_length=40)
    place_id: str = Field("", max_length=60)


class PushEndpoint(BaseModel):
    endpoint: str = Field(max_length=1000)


class HideMessagesRequest(BaseModel):
    ids: List[int] = Field(max_length=500)


ERASE_AFTER_SECONDS = 14 * 24 * 60 * 60
UNCLAIMED_AFTER_SECONDS = 30 * 24 * 60 * 60  # also in frontend/src/components/WaitingLongest.jsx
ERASE_CHECK_SECONDS = 60 * 60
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


def erase_handed_over_items(now: Optional[int] = None) -> list:
    """Two weeks after handover an item is erased; only its text record stays, for the admin CSV.
    Disputed items, and items someone else is claiming, wait until staff have decided."""
    now = now or int(time.time())
    erased = []
    for item in db.get_items():
        if item.get("status") != "claimed":
            continue
        filename, claimed_at = item["filename"], item.get("claimed_at")
        if not claimed_at:
            db.start_erase_timer(filename, now)
            for m_item in matcher.metadata:
                if m_item["filename"] == filename:
                    m_item["claimed_at"] = now
            continue
        if now - claimed_at < ERASE_AFTER_SECONDS or just_restored(item, now) or db.has_open_reclaim(filename, claimed_at):
            continue
        if erase_photos(item) and db.archive_and_erase_item(filename, claimed_at, now):
            erased.append(filename)
    return erased


def erase_unclaimed_items(now: Optional[int] = None) -> list:
    """After 30 days an item nobody collected is erased; only its text record stays, for the admin
    CSV. Items with a claim in progress wait."""
    now = now or int(time.time())
    erased = []
    for item in db.get_items():
        filename = item["filename"]
        waiting_since = item.get("held_since") or item.get("timestamp") or now
        if (item.get("status") or "held") != "held" or now - waiting_since <= UNCLAIMED_AFTER_SECONDS:
            continue
        if just_restored(item, now) or db.has_live_claim(filename, now - ERASE_AFTER_SECONDS):
            continue
        if erase_photos(item) and db.archive_and_erase_item(filename, None, now):
            erased.append(filename)
    return erased


def erase_deleted_items(now: Optional[int] = None) -> bool:
    """Items deleted a week ago are gone for good, with their photos."""
    due = [d for d in db.get_deleted_items() if (now or int(time.time())) - d["deleted_at"] >= DELETED_KEPT_SECONDS]
    gone = [d for d in due if erase_photos(d["item"])]
    for d in gone:
        db.forget_deleted_item(d["filename"])
    return bool(gone)


def run_erase_job():
    db.forget_handovers(int(time.time()) - UNDO_HANDOVER_SECONDS)
    if erase_deleted_items():
        storage.upload_soon(BASE_DIR)
    if reminders.run(db, matcher, notifier, int(time.time())):
        storage.upload_soon(BASE_DIR)
    erased = set(erase_handed_over_items() + erase_unclaimed_items())
    if erased:
        print(f"Erased {len(erased)} old item(s), keeping their text records")
        with matcher.lock:
            matcher.metadata = [i for i in matcher.metadata if i["filename"] not in erased]
            matcher.rebuild_index(BASE_DIR)
            matcher.save(path=BASE_DIR)
        storage.upload_data(BASE_DIR)


async def erase_loop():
    await asyncio.sleep(60)  # after the start-up work
    while True:
        try:
            await asyncio.to_thread(run_erase_job)
        except Exception as e:
            print(f"Erase job failed, will retry: {e}")
        await asyncio.sleep(ERASE_CHECK_SECONDS)


@app.on_event("startup")
async def startup_event():
    print("=" * 50)
    print("404 FOUND BACKEND STARTING (Semester 3)")
    print(f"BASE_DIR: {BASE_DIR}")
    print(f"VLM Gemini Configured: {vlm.is_configured()}")

    db.migrate_from_json(USERS_FILE, os.path.join(BASE_DIR, "metadata.json"))
    ensure_default_users()

    print(f"Registered Users count: {len(db.get_users())}")

    # Items handed over two weeks ago or unclaimed for 30 days; checked again every hour while running
    pruned = bool(erase_handed_over_items() + erase_unclaimed_items())
    app.state.erase_task = asyncio.create_task(erase_loop())
    app.state.webhook_task = asyncio.create_task(tg_handler.keep_securing_webhook())

    # Reports closed 30 days ago are removed. Open lost reports stay; reminders.py asks about old ones
    now = int(time.time())
    items = db.get_items()
    valid_items = []

    for item in items:
        closed_at = item.get("closed_at") or item.get("timestamp") or now
        is_old = item.get("status") == "resolved" and now - closed_at > UNCLAIMED_AFTER_SECONDS and not just_restored(item, now)

        if is_old:
            print(f"Pruning expired item {item['filename']} (closed 30 days ago)")
            erase_photos(item)
            db.delete_item(item["filename"])
            pruned = True
        else:
            valid_items.append(item)

    matcher.metadata = [{k: v for k, v in i.items() if k != "pickup_code"} for i in valid_items]

    if len(matcher.metadata) != matcher.index.ntotal:
        print(f"Index mismatch detected! Metadata length: {len(matcher.metadata)}, Index length: {matcher.index.ntotal}")
        pruned = True
    if pruned:
        print("Rebuilding FAISS index...")
        matcher.rebuild_index(BASE_DIR)
        matcher.save(path=BASE_DIR)
        storage.upload_data(BASE_DIR)

    print(f"Items currently in database: {len(matcher.metadata)}")
    print("=" * 50)


# ======================================================================
# Authentication Endpoints (Password + Google OAuth @iiitd.ac.in)
# ======================================================================
@app.post("/api/auth/register")
def register(req: RegisterRequest, user: dict = Depends(get_current_user)):
    """Admins add password accounts, staff included. Everyone else signs in with campus Google."""
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Only administrators can create accounts")
    email = req.email.strip().lower()
    if db.get_user_by_email(email):
        raise HTTPException(status_code=400, detail="Email is already registered")

    pw_hash, salt = hash_password(req.password)
    new_user = {
        "name": req.name.strip(),
        "email": email,
        "password_hash": pw_hash,
        "salt": salt,
        "role": req.role if req.role in ("student", "guard", "admin") else "student",
        "roll_number": req.roll_number.strip() if req.roll_number else "N/A",
        "created_at": int(time.time()),
    }
    db.add_user(new_user)
    storage.upload_data(BASE_DIR)
    return {
        "user": {
            "name": new_user["name"],
            "email": new_user["email"],
            "role": new_user["role"],
            "roll_number": new_user["roll_number"],
        },
    }


@app.post("/api/auth/login")
def login(req: LoginRequest):
    email = req.email.strip().lower()
    user = db.get_user_by_email(email)
    if not user or not verify_password(req.password, user["password_hash"], user["salt"]):
        raise HTTPException(status_code=400, detail="Invalid email or password")

    token = generate_token(user)
    return {
        "token": token,
        "user": {
            "name": user["name"],
            "email": user["email"],
            "role": user["role"],
            "roll_number": user["roll_number"],
        },
    }


def _same_mailbox(email: str) -> str:
    """Gmail ignores dots and +tags, so j.doe@gmail.com and jdoe@gmail.com are one person."""
    name, _, domain = email.strip().lower().partition("@")
    if domain in ("gmail.com", "googlemail.com"):
        return name.split("+")[0].replace(".", "") + "@gmail.com"
    return f"{name}@{domain}"


def _find_staff(email: str) -> dict | None:
    key = _same_mailbox(email)
    return next((u for u in db.get_users() if u["role"] in STAFF_ROLES and _same_mailbox(u["email"]) == key), None)


def _upsert_google_user(info: dict) -> dict:
    """Account for a Google profile: anyone on the campus domain, plus staff an admin has added
    with any other address, such as Gmail."""
    clean_email = (info.get("email") or "").strip().lower()
    name, picture = info.get("name", ""), info.get("picture", "")
    if str(info.get("email_verified")).lower() != "true":
        raise HTTPException(status_code=403, detail="Google has not verified this email address")

    user = _find_staff(clean_email)
    if not user and not clean_email.endswith(f"@{ALLOWED_EMAIL_DOMAIN}"):
        raise HTTPException(
            status_code=403,
            detail=f"Use your @{ALLOWED_EMAIL_DOMAIN} account. Staff can use the address an admin has added.",
        )
    if user:
        clean_email = user["email"]
    else:
        user = db.get_user_by_email(clean_email)
    if not user:
        pw_hash, salt = hash_password(uuid.uuid4().hex)
        user = {
            "name": name or clean_email.split("@")[0],
            "email": clean_email,
            "password_hash": pw_hash,
            "salt": salt,
            "role": "student",
            "roll_number": "N/A",
            "picture": picture or "",
            "created_at": int(time.time()),
        }
        db.add_user(user)
        storage.upload_data(BASE_DIR)
    elif picture and user.get("picture") != picture:
        user["picture"] = picture
        db.update_user_picture(clean_email, picture)
        storage.upload_data(BASE_DIR)
    return user


def _allowed_frontend(request: Request, url: Optional[str]) -> str:
    """Google sign-in hands the login token to this address, so it must be one of ours."""
    url = (url or "").rstrip("/")
    extra = [u.strip().rstrip("/") for u in os.environ.get("ALLOWED_FRONTEND_URLS", "").split(",") if u.strip()]
    if url in (PUBLIC_FRONTEND_URL, *extra):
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


def _resolve_google_callback_uri(request: Request) -> str:
    if GOOGLE_REDIRECT_URI:
        return GOOGLE_REDIRECT_URI
    url = str(request.url_for("google_oauth_callback"))
    if request.headers.get("x-forwarded-proto") == "https" and url.startswith("http://"):
        url = "https://" + url[len("http://"):]
    return url


@app.get("/api/auth/google/config")
def google_oauth_config():
    return {
        "enabled": bool(GOOGLE_CLIENT_ID),
        "client_id": GOOGLE_CLIENT_ID,
        "oauth_flow": bool(GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET),
        "allowed_domain": ALLOWED_EMAIL_DOMAIN,
    }


@app.get("/api/auth/google/authorize")
def google_oauth_authorize(request: Request, frontend_url: Optional[str] = None):
    if not GOOGLE_CLIENT_ID or not GOOGLE_CLIENT_SECRET:
        raise HTTPException(status_code=503, detail="Google OAuth is not configured on the server")
    target_fe = _allowed_frontend(request, frontend_url)
    state = base64.urlsafe_b64encode(json.dumps({"frontend_url": target_fe}).encode()).decode()
    params = urlencode({
        "client_id": GOOGLE_CLIENT_ID,
        "redirect_uri": _resolve_google_callback_uri(request),
        "response_type": "code",
        "scope": "openid email profile",
        "access_type": "online",
        "prompt": "select_account",
        "state": state,
    })
    return RedirectResponse(f"https://accounts.google.com/o/oauth2/v2/auth?{params}")


@app.get("/api/auth/google/callback", name="google_oauth_callback")
def google_oauth_callback(
    request: Request,
    code: Optional[str] = None,
    state: Optional[str] = None,
    error: Optional[str] = None,
):
    target_fe = PUBLIC_FRONTEND_URL
    if state:
        try:
            decoded = json.loads(base64.urlsafe_b64decode(state.encode()).decode())
            target_fe = _allowed_frontend(request, decoded.get("frontend_url"))
        except Exception:
            pass

    if error or not code:
        msg = error or "Google sign-in was cancelled"
        return RedirectResponse(f"{target_fe}/login?{urlencode({'oauth_error': msg})}")

    if not GOOGLE_CLIENT_ID or not GOOGLE_CLIENT_SECRET:
        return RedirectResponse(f"{target_fe}/login?{urlencode({'oauth_error': 'Google OAuth not configured'})}")

    try:
        with httpx.Client(timeout=12.0) as client:
            token_resp = client.post(
                "https://oauth2.googleapis.com/token",
                data={
                    "code": code,
                    "client_id": GOOGLE_CLIENT_ID,
                    "client_secret": GOOGLE_CLIENT_SECRET,
                    "redirect_uri": _resolve_google_callback_uri(request),
                    "grant_type": "authorization_code",
                },
            )
            if token_resp.status_code != 200:
                raise HTTPException(status_code=401, detail="Failed to exchange Google authorization code")
            access_token = token_resp.json().get("access_token")
            if not access_token:
                raise HTTPException(status_code=401, detail="Missing Google access token")

            user_resp = client.get(
                "https://www.googleapis.com/oauth2/v3/userinfo",
                headers={"Authorization": f"Bearer {access_token}"},
            )
            if user_resp.status_code != 200:
                raise HTTPException(status_code=401, detail="Failed to fetch Google user profile")
            info = user_resp.json()

        user = _upsert_google_user(info)
        jwt_token = generate_token(user)
        return RedirectResponse(f"{target_fe}/login?{urlencode({'oauth_token': jwt_token})}")
    except HTTPException as he:
        return RedirectResponse(f"{target_fe}/login?{urlencode({'oauth_error': str(he.detail)})}")
    except Exception as e:
        return RedirectResponse(f"{target_fe}/login?{urlencode({'oauth_error': f'Google sign-in error: {e}'})}")


@app.post("/api/auth/google")
def google_oauth_login(req: GoogleAuthRequest):
    """Verifies Google ID token and restricts access to campus accounts and staff."""
    if not GOOGLE_CLIENT_ID:
        raise HTTPException(status_code=503, detail="Google sign-in is not configured on the server")
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get("https://oauth2.googleapis.com/tokeninfo", params={"id_token": req.id_token})
            if resp.status_code != 200:
                raise HTTPException(status_code=401, detail="Invalid Google ID token")
            info = resp.json()
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Google verification error: {e}")

    if info.get("aud") != GOOGLE_CLIENT_ID:
        raise HTTPException(status_code=401, detail="Google token audience mismatch")

    user = _upsert_google_user(info)

    token = generate_token(user)
    return {
        "token": token,
        "user": {
            "name": user["name"],
            "email": user["email"],
            "role": user["role"],
            "roll_number": user["roll_number"],
            "picture": user.get("picture", ""),
        },
    }


@app.get("/api/auth/me")
def get_me(user: dict = Depends(get_current_user)):
    return {"user": user}


def _require_admin(user: dict):
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Only administrators can do this")


def _photo_name(prefix: str, upload: UploadFile) -> str:
    """A name of its own for an uploaded photo. Phones call every photo image.jpg, so two people
    sending one in the same second would otherwise overwrite each other's."""
    ext = os.path.splitext(upload.filename or "")[1].lower()
    return f"{prefix}{int(time.time())}_{uuid.uuid4().hex[:8]}{ext if re.fullmatch(r'[.][a-z0-9]{1,5}', ext) else '.jpg'}"


def _close_lost_reports(email: str, item: dict | None) -> list:
    """Someone got this item back, so their lost reports of that kind are done. Others stay open.
    Returns those it closed."""
    closed = db.resolve_lost_requests(email, (item or {}).get("category"))
    for known in matcher.metadata:
        if known["filename"] in closed:
            known["status"] = "resolved"
    return closed


def _staff_view(u: dict) -> dict:
    return {k: u.get(k) for k in ("id", "name", "email", "role", "created_at")}


@app.get("/api/staff")
def list_staff(user: dict = Depends(get_current_user)):
    _require_admin(user)
    return {"staff": [_staff_view(u) for u in db.get_users() if u["role"] in STAFF_ROLES]}


@app.post("/api/staff")
def add_staff(req: StaffRequest, user: dict = Depends(get_current_user)):
    """Adds a guard or admin by email. They sign in with that Google account, so no password is set."""
    _require_admin(user)
    name, email = req.name.strip(), req.email.strip().lower()
    if req.role not in STAFF_ROLES:
        raise HTTPException(status_code=400, detail="Choose guard or admin")
    if not name or len(name) > 80:
        raise HTTPException(status_code=400, detail="Enter their name")
    if len(email) > 254 or not re.fullmatch(r"[^@\s<>\"',;]+@[a-z0-9-]+(\.[a-z0-9-]+)+", email):
        raise HTTPException(status_code=400, detail="Enter a valid email address")
    existing = _find_staff(email)
    if existing:
        raise HTTPException(status_code=400, detail=f"{existing['email']} is already {'an admin' if existing['role'] == 'admin' else 'a guard'}")

    pw_hash, salt = hash_password(uuid.uuid4().hex)
    if db.get_user_by_email(email):
        db.make_staff(email, req.role, pw_hash, salt)
    else:
        db.add_user({
            "name": name, "email": email, "password_hash": pw_hash, "salt": salt,
            "role": req.role, "roll_number": "N/A", "created_at": int(time.time()),
        })
    storage.upload_data(BASE_DIR)
    return {"staff": _staff_view(db.get_user_by_email(email))}


@app.delete("/api/staff/{user_id}")
def remove_staff(user_id: int, user: dict = Depends(get_current_user)):
    """Deletes the account, which also signs it out everywhere. Their reports stay."""
    _require_admin(user)
    target = next((u for u in db.get_users() if u["id"] == user_id and u["role"] in STAFF_ROLES), None)
    if not target:
        raise HTTPException(status_code=404, detail="Staff member not found")
    if target["email"] == user["email"]:
        raise HTTPException(status_code=400, detail="You cannot remove your own account. Ask another admin.")
    if not db.remove_staff(user_id):
        raise HTTPException(status_code=400, detail="At least one admin must remain")
    db.unlink_telegram_email(target["email"])
    storage.upload_data(BASE_DIR)
    return {"status": "success"}


@app.get("/api/users")
def get_users(user: dict = Depends(get_current_user)):
    if user["role"] not in ("admin", "guard"):
        raise HTTPException(status_code=403, detail="Permission denied")
    safe_users = [
        {
            "name": u.get("name"),
            "email": u.get("email"),
            "role": u.get("role"),
            "roll_number": u.get("roll_number"),
        }
        for u in db.get_users()
    ]
    return {"users": safe_users}


# ======================================================================
# VLM Auto-Tagging & Privacy Endpoint
# ======================================================================
@app.post("/api/vlm/auto-tag")
def vlm_auto_tag(
    file: UploadFile = File(...),
    category: str = Form(""),
    user: dict = Depends(get_current_user),
):
    """Applies CPU privacy blur first, then extracts structured VLM tags (with cache & fallback)."""
    os.makedirs(LOST_DIR, exist_ok=True)
    tmp_path = os.path.join(LOST_DIR, _photo_name("preview_", file))
    try:
        with open(tmp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        blur_info = privacy.blur_sensitive_regions(tmp_path, category=category)
        tags = vlm.auto_tag_image(tmp_path)
        if not tags.get("suggested_category") or tags.get("suggested_category") == "Others":
            tags["suggested_category"] = matcher.classify_category(tmp_path)
        return {"tags": tags, "privacy": blur_info}
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass


# ======================================================================
# Item Management Endpoints (Auth restricted)
# ======================================================================
@app.post("/api/items/{filename}/status")
def update_item_status(filename: str, req: StatusRequest, user: dict = Depends(get_current_user)):
    if user["role"] not in ("guard", "admin"):
        raise HTTPException(status_code=403, detail="Only guards and admins can process handovers and item status changes")

    if req.status not in ("held", "claimed", "disputed", "lost", "resolved"):
        raise HTTPException(status_code=400, detail="Unknown status")
    current = db.get_item_by_filename(filename)
    if current and req.status == "disputed":
        # Flagging a dispute must not lose who the item was handed to
        req.claimed_by = req.claimed_by or current.get("claimed_by")
        req.claimed_by_name = req.claimed_by_name or current.get("claimed_by_name")
    if req.status == "claimed" and req.pickup_code is not None and (current or {}).get("status") != "ready":
        raise HTTPException(status_code=409, detail="This item is no longer waiting to be collected. Please reload the page")
    waiting = current if current and current.get("status") == "ready" else None
    if waiting and req.status == "claimed":
        # Given to the person it was kept for, who showed the code or else their ID card
        if req.pickup_code is not None:
            if req.pickup_code.strip() != waiting["pickup_code"]:
                raise HTTPException(status_code=400, detail="That code does not match. Ask for it again, or check their ID card")
            req.claimed_by_name = waiting["claimed_by_name"]
        else:
            seen = [(v or "").strip() for v in (req.claimed_by_name, req.claimed_by)]
            if not all(seen):
                raise HTTPException(status_code=400, detail="Enter the code, or the name and roll number from the ID card")
            req.claimed_by_name = ", ".join(seen)
        req.claimed_by = waiting["claimed_by"]

    if current and req.status == "claimed" and db.mark_received(filename):  # given by the guard, so they have it
        history.note(db, filename, "received", "Received at the desk", user)
        current = db.get_item_by_filename(filename)

    updated = db.update_item_status(filename, req.status, req.claimed_by, req.claimed_by_name, user["email"])
    if not updated:
        raise HTTPException(status_code=404, detail="Item not found")

    claims.refresh(db, matcher, filename)
    if waiting:
        db.delete_code_alerts(filename)

    can_undo = False
    closed_reports = _close_lost_reports(req.claimed_by, current) if req.status == "claimed" and req.claimed_by else []
    if req.status == "claimed":
        history.note(db, filename, "handed_over", history.handed_over_text({"claimed_by_name": req.claimed_by_name}), user)
        can_undo = current.get("status") != "claimed"
        if can_undo:
            db.remember_handover(current, closed_reports)
    elif req.status != current.get("status"):
        history.note(db, filename, req.status, {
            "held": "Approval cancelled" if current.get("not_received") else "Put back at the desk", "disputed": "Dispute opened", "lost": "Marked as lost", "resolved": "Closed"}[req.status], user)
    if req.status == "claimed" and current and not current.get("claimed_at"):
        _tell_finder_and_owner(filename)
    if waiting and req.status == "held":
        db.decide_claim(waiting["ready_claim_id"], "not_collected", user["email"])
        notifier.notify_user(
            user_email=waiting["claimed_by"],
            title="No longer kept for you",
            message=f"'{claims.item_name(waiting)}' was not {'handed in' if waiting.get('not_received') else 'collected'}, so others can claim it again. If it is yours, visit the Student Centre security desk with your college ID.",
            found_filename=filename,
        )

    storage.upload_data(BASE_DIR)
    return {"status": "success", "message": f"Item {filename} updated successfully", "can_undo": can_undo}


@app.post("/api/items/{filename}/undo-handover")
def undo_handover(filename: str, user: dict = Depends(get_current_user)):
    """Takes back a handover made a few minutes ago. The item is as it was before, also for a
    student who was about to collect it: their code works again."""
    if user["role"] not in STAFF_ROLES:
        raise HTTPException(status_code=403, detail="Only guards and admins can undo a handover")
    given = db.get_item_by_filename(filename)
    reports = db.undo_handover(filename, int(time.time()) - UNDO_HANDOVER_SECONDS)
    if reports is None:
        raise HTTPException(status_code=409, detail="This handover can no longer be undone")
    item = claims.refresh(db, matcher, filename)
    for report in reports:
        claims.refresh(db, matcher, report)
    db.delete_collected_alerts(filename)
    history.note(db, filename, "undone", "Handover taken back", user)

    name = claims.item_name(item)
    people = db.get_users()
    receiver = next((u for u in people if claims.was_handed_to(given, u)), None)
    waiting = item["status"] == "ready"
    if receiver:
        notifier.notify_user(
            user_email=receiver["email"],
            title=claims.READY_TITLE if waiting else "Handover taken back",
            message=f"'{name}' was marked as collected by mistake. " + (
                claims.ready_message(item) if waiting else "It is back at the desk. If you do have it, talk to a guard at the Student Centre security desk."),
            found_filename=filename,
            way=claims.way_to(item),
        )
    finder = db.get_user_by_email(item.get("reported_by") or "")
    if finder and finder["role"] not in STAFF_ROLES and not given.get("thanked_at") and not item.get("claimed_at") and (not receiver or finder["id"] != receiver["id"]):
        notifier.notify_user(
            user_email=finder["email"],
            title="Not collected yet",
            message=f"'{name}', which you reported, was marked as collected by mistake. It is still at the desk.",
            found_filename=filename,
        )
    storage.upload_data(BASE_DIR)
    return {"status": "success", "new_status": item["status"]}


@app.post("/api/items/{filename}/received")
def receive_item(filename: str, user: dict = Depends(get_current_user)):
    """The student who found the item has brought it to the desk. Whoever it is kept for may come now."""
    if user["role"] not in STAFF_ROLES:
        raise HTTPException(status_code=403, detail="Only guards and admins can receive an item")
    if not db.get_item_by_filename(filename):
        raise HTTPException(status_code=404, detail="Item not found")
    if db.mark_received(filename):  # else another guard was faster
        history.note(db, filename, "received", "Received at the desk", user)
        item = claims.refresh(db, matcher, filename)
        if item["status"] == "ready":
            notifier.notify_user(user_email=item["claimed_by"], title=claims.READY_TITLE, message=claims.ready_message(item), found_filename=filename, way=claims.way_to(item))
        storage.upload_data(BASE_DIR)
    return {"status": "success"}


@app.get("/api/items/{filename}/history")
def item_history(filename: str, user: dict = Depends(get_current_user)):
    if user["role"] not in STAFF_ROLES:
        raise HTTPException(status_code=403, detail="Only guards and admins can see what happened to an item")
    item = db.get_item_by_filename(filename)
    if not item:
        raise HTTPException(status_code=404, detail="Item not found")
    return {"events": history.events(db, item)}


def _tell_finder_and_owner(filename: str):
    """At the first handover of an item that a student had handed in."""
    item = db.get_item_by_filename(filename)
    finder = claims.finder_to_thank(db, item)
    if not finder:
        return
    name = claims.item_name(item)
    notifier.notify_user(
        user_email=finder["email"],
        title="Your find is back with its owner",
        message=f"'{name}', which you reported, has been collected. Thank you for helping!",
        found_filename=filename,
    )
    if db.get_user_by_email(item.get("claimed_by") or ""):
        notifier.notify_user(
            user_email=item["claimed_by"],
            title="Item collected",
            message=f"You have '{name}' back. A student found it. You can thank them on the item's card.",
            found_filename=filename,
        )


@app.post("/api/items/{filename}/thanks")
def thank_finder(filename: str, req: ThanksRequest, user: dict = Depends(get_current_user)):
    """One note from the owner to the finder. Neither learns who the other is."""
    item = db.get_item_by_filename(filename)
    if not item or not claims.was_handed_to(item, user):
        raise HTTPException(status_code=403, detail="Only the person who collected this item can thank its finder")
    finder = claims.finder_to_thank(db, item)
    if not finder:
        raise HTTPException(status_code=409, detail="The finder has already been thanked, or there is no one to thank")
    db.set_item_times(filename, thanked_at=int(time.time()))
    claims.refresh(db, matcher, filename)
    note = " ".join(req.note.split())
    notifier.notify_user(
        user_email=finder["email"],
        title="A thank-you from the owner",
        message=f"About '{claims.item_name(item)}': {note}" if note else f"The owner of '{claims.item_name(item)}' thanks you for handing it in.",
        found_filename=filename,
    )
    storage.upload_soon(BASE_DIR)
    return {"status": "success"}


@app.post("/api/items/{filename}/still-missing")
def answer_still_missing(filename: str, req: StillMissingRequest, user: dict = Depends(get_current_user)):
    """The owner keeps their lost report open for another month, or closes it."""
    item = db.get_item_by_filename(filename)
    if not item or (item.get("reported_by") or "").strip().lower() != user["email"].strip().lower():
        raise HTTPException(status_code=403, detail="Only the person who made this report can answer")
    if item.get("status") != "lost":
        raise HTTPException(status_code=409, detail="This report is already closed")
    now = int(time.time())
    if req.still_missing:
        db.set_item_times(filename, still_missing_at=now, asked_at=None)
    else:
        db.close_lost_report(filename, now)
    claims.refresh(db, matcher, filename)
    storage.upload_soon(BASE_DIR)
    return {"status": "success"}


@app.put("/api/items/{filename}/kept-at")
def set_kept_at(filename: str, req: KeptAtRequest, user: dict = Depends(get_current_user)):
    if user["role"] not in ("guard", "admin"):
        raise HTTPException(status_code=403, detail="Only guards and admins can change where an item is kept")
    item = db.get_item_by_filename(filename)
    if not item or item.get("status") in ("lost", "resolved"):
        raise HTTPException(status_code=404, detail="Item not found")
    if item.get("not_received"):
        raise HTTPException(status_code=409, detail="Mark the item as received first")
    _move_item(item, req.kept_at, user)
    storage.upload_data(BASE_DIR)
    return {"status": "success"}


def _move_item(item: dict, place: str, user: dict):
    place = " ".join(place.split()) or None
    if place == item.get("kept_at"):
        return
    db.set_kept_at(item["filename"], place)
    claims.refresh(db, matcher, item["filename"])
    history.note(db, item["filename"], "moved", f"Moved to {place}" if place else "Place removed", user,
                 f"Before: {item['kept_at']}" if item.get("kept_at") else "")


@app.post("/api/items/move")
def move_items(req: MoveItemsRequest, user: dict = Depends(get_current_user)):
    """Several items to one place. Those that are not at the desk are left out."""
    _require_admin(user)
    if not req.kept_at.strip():
        raise HTTPException(status_code=400, detail="Enter where the items are kept")
    items = [db.get_item_by_filename(f) for f in dict.fromkeys(req.filenames)]
    at_desk = [i for i in items if i and not i.get("not_received") and (i.get("status") or "held") in ("held", "ready", "disputed")]
    for item in at_desk:
        _move_item(item, req.kept_at, user)
    storage.upload_data(BASE_DIR)
    return {"moved": len(at_desk)}


@app.post("/api/items/{filename}/dispute")
def raise_item_dispute(filename: str, req: Optional[DisputeRequest] = None, user: dict = Depends(get_current_user)):
    item = db.get_item_by_filename(filename)
    if not item:
        raise HTTPException(status_code=404, detail="Item not found")
    reason = claims.dispute_block_reason(item, user)
    if reason:
        raise HTTPException(status_code=409, detail=reason)

    db.update_item_status(
        filename,
        "disputed",
        item.get("claimed_by"),
        item.get("claimed_by_name"),
        item.get("handed_over_by"),
    )
    claims.refresh(db, matcher, filename)
    history.note(db, filename, "disputed", "Dispute opened", user)

    db.delete_code_alerts(filename)
    if item.get("status") == "ready" and item.get("claimed_by") not in (None, user["email"]):
        notifier.notify_user(
            user_email=item["claimed_by"],
            title="Collection on hold",
            message=f"Someone else says '{claims.item_name(item)}' is theirs, so you cannot collect it for now. Talk to a guard at the Student Centre security desk.",
            found_filename=filename,
        )

    reason_text = f" Reason: {req.reason.strip()}" if (req and req.reason and req.reason.strip()) else ""
    for u in db.get_users():
        if u.get("role") in ("guard", "admin"):
            notifier.notify_user(
                user_email=u["email"],
                title=f"Dispute Raised: {claims.item_name(item)}",
                message=f"{user.get('name', user['email'])} ({user['email']}) raised a dispute on '{claims.item_name(item)}'.{reason_text}",
                found_filename=filename,
            )

    storage.upload_data(BASE_DIR)
    return {"status": "success", "filename": filename, "new_status": "disputed"}


@app.put("/api/items/{filename}")
def edit_report(filename: str, req: EditReportRequest, user: dict = Depends(get_current_user)):
    """Lets the reporter correct the words of their own open report, and staff those of any item. The photo stays as it is."""
    changes = {k: (v or "").strip() for k, v in req.model_dump().items()}
    if not all(changes[k] for k in ("description", "location", "contact")):
        raise HTTPException(status_code=400, detail="Fill in the description, location and contact")
    with matcher.lock:
        item = next((i for i in matcher.metadata if i["filename"] == filename), None)
        if not item:
            raise HTTPException(status_code=404, detail="Report not found")
        staff = user["role"] in STAFF_ROLES
        if not staff and (item.get("reported_by") or "").strip().lower() != user["email"].strip().lower():
            raise HTTPException(status_code=403, detail="Only the person who made this report can edit it")
        if not staff and item.get("status", "held") not in ("held", "lost"):
            raise HTTPException(status_code=409, detail="This report can no longer be edited")
        same_place = changes["location"] == (item.get("location") or "")
        changes["spot"] = places.clean_spot(req.spot) if req.spot is not None else item.get("spot") if same_place else None
        # A report without a photo is found by its words, so the search index must learn the new ones
        reindex = filename.startswith("no_image_") and any(
            changes[k] != (item.get(k) or "") for k in ("description", "category"))
        history.note_edit(db, item, changes, user)
        db.update_item_details(filename, changes)
        item.update(changes)
        if reindex:
            matcher.rebuild_index(BASE_DIR)
            matcher.save(path=BASE_DIR)
    storage.upload_data(BASE_DIR)
    return {"status": "success"}


@app.delete("/api/items/{filename}")
def delete_item(filename: str, user: dict = Depends(get_current_user)):
    idx_to_remove = -1
    for i, item in enumerate(matcher.metadata):
        if item["filename"] == filename:
            idx_to_remove = i
            break

    if idx_to_remove == -1:
        raise HTTPException(status_code=404, detail="Item not found")

    target_item = matcher.metadata[idx_to_remove]
    if user["role"] != "admin" and target_item.get("reported_by") != user["email"]:
        raise HTTPException(status_code=403, detail="Only administrators or the reporter can delete this item")
    if user["role"] != "admin" and target_item.get("status") == "ready":
        raise HTTPException(status_code=409, detail="The owner is about to collect this item, so the report cannot be removed")

    if user["role"] == "admin":
        _put_in_deleted([filename], user)
        return {"status": "success", "message": f"Item {filename} deleted successfully"}
    if not erase_photos(target_item):
        raise HTTPException(status_code=503, detail="The stored photos could not be deleted. Please try again.")

    db.delete_item(filename)
    _take_out_of_lists({filename})
    storage.upload_data(BASE_DIR)
    return {"status": "success", "message": f"Item {filename} deleted successfully"}


def _take_out_of_lists(filenames: set):
    with matcher.lock:
        matcher.metadata = [i for i in matcher.metadata if i["filename"] not in filenames]
        matcher.rebuild_index(BASE_DIR)
        matcher.save(path=BASE_DIR)


def _put_in_deleted(filenames: list, user: dict) -> int:
    """Takes items away from everyone at once. An admin can bring them back for a week."""
    gone = {f for f in dict.fromkeys(filenames) if db.put_in_deleted(f, user)}
    for filename in gone:
        history.note(db, filename, "deleted", "Deleted", user)
    if gone:
        _take_out_of_lists(gone)
        storage.upload_data(BASE_DIR)
    return len(gone)


@app.post("/api/items/delete")
def delete_items(req: ItemsRequest, user: dict = Depends(get_current_user)):
    _require_admin(user)
    return {"deleted": _put_in_deleted(req.filenames, user)}


@app.get("/api/admin/deleted")
def list_deleted_items(user: dict = Depends(get_current_user)):
    _require_admin(user)
    return {"items": [
        {**{k: d["item"].get(k) for k in ("filename", "description", "category", "location", "status", "reported_by", "timestamp")},
         "deleted_by": d["deleted_by_name"] or d["deleted_by"], "deleted_at": d["deleted_at"],
         "gone_at": d["deleted_at"] + DELETED_KEPT_SECONDS, "photo_links": photos.links_for(SECRET_KEY, d["item"], user)}
        for d in db.get_deleted_items()
    ]}


@app.post("/api/admin/deleted/{filename}/restore")
def restore_item(filename: str, user: dict = Depends(get_current_user)):
    _require_admin(user)
    with matcher.lock:
        if not db.restore_item(filename):
            raise HTTPException(status_code=404, detail="This item is no longer among the deleted ones")
        matcher.metadata.append({k: v for k, v in db.get_item_by_filename(filename).items() if k != "pickup_code"})
        matcher.rebuild_index(BASE_DIR)
        matcher.save(path=BASE_DIR)
    history.note(db, filename, "restored", "Brought back after it was deleted", user)
    storage.upload_data(BASE_DIR)
    return {"status": "success"}


@app.delete("/api/admin/deleted/{filename}")
def erase_deleted_item(filename: str, user: dict = Depends(get_current_user)):
    """For good, without waiting for the week to end."""
    _require_admin(user)
    found = next((d for d in db.get_deleted_items() if d["filename"] == filename), None)
    if not found:
        raise HTTPException(status_code=404, detail="This item is no longer among the deleted ones")
    if not erase_photos(found["item"]):
        raise HTTPException(status_code=503, detail="The stored photos could not be deleted. Please try again.")
    db.forget_deleted_item(filename)
    storage.upload_data(BASE_DIR)
    return {"status": "success"}


# ======================================================================
# Core Lost & Found Operations
# ======================================================================
@app.post("/report-found")
def report_found(
    file: UploadFile = File(...),
    location: str = Form(...),
    contact: str = Form(...),
    description: str = Form(""),
    category: str = Form(""),
    hidden_detail: str = Form(""),
    kept_at: str = Form("", max_length=80),
    spot: str = Form("", max_length=40),
    ask_if_same: bool = Form(False),
    vlm_tags: str = Form(""),
    extra_files: List[UploadFile] = File(default=[]),
    user: dict = Depends(get_current_user),
):
    try:
        reported_by = user["email"]

        os.makedirs(FOUND_DIR, exist_ok=True)
        os.makedirs(FOUND_RAW_DIR, exist_ok=True)
        timestamp = int(time.time())
        safe_filename = _photo_name("", file)
        raw_path = os.path.join(FOUND_RAW_DIR, safe_filename)
        save_path = os.path.join(FOUND_DIR, safe_filename)

        # Store unblurred original privately for backend AI claim verification
        with open(raw_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        shutil.copy2(raw_path, save_path)

        # Privacy Protection: blur faces & ID numbers on the public copy before storage/VLM auto-tag
        blur_info = privacy.blur_sensitive_regions(save_path, category=category)

        # Optional extra photos (2-3 photo pooling)
        extra_paths = []
        extra_names = []
        for ef in extra_files[:2]:
            if ef and ef.filename:
                ef_name = _photo_name("", ef)
                ef_raw_path = os.path.join(FOUND_RAW_DIR, ef_name)
                ef_path = os.path.join(FOUND_DIR, ef_name)
                with open(ef_raw_path, "wb") as f:
                    shutil.copyfileobj(ef.file, f)
                shutil.copy2(ef_raw_path, ef_path)
                privacy.blur_sensitive_regions(ef_path, category=category)
                extra_paths.append(ef_path)
                extra_names.append(ef_name)

        # VLM Auto-tagging if not already passed from frontend
        parsed_tags = {}
        if vlm_tags and vlm_tags.strip():
            try:
                parsed_tags = json.loads(vlm_tags)
            except Exception:
                parsed_tags = {}
        if not parsed_tags:
            parsed_tags = vlm.auto_tag_image(save_path)
        if not description.strip() and parsed_tags.get("summary"):
            description = parsed_tags["summary"]
        if not category.strip() and parsed_tags.get("suggested_category"):
            category = parsed_tags["suggested_category"]

        if ask_if_same:
            same = notifier.find_same_item(matcher, save_path, category, BASE_DIR)
            if same:
                # Nothing is saved: the person says first whether it is this one, and sends it again if not
                for name in (safe_filename, *extra_names):
                    for folder in (FOUND_DIR, FOUND_RAW_DIR):
                        os.remove(os.path.join(folder, name))
                return {"status": "same_item", "filename": same["filename"]}

        with matcher.lock:
            matcher.add_found_item(save_path, location, contact, description, category, extra_img_paths=extra_paths)

            item_meta = matcher.metadata[-1]
            item_meta["status"] = "held"
            item_meta["timestamp"] = timestamp
            item_meta["reported_by"] = reported_by
            item_meta["claimed_by"] = None
            item_meta["claimed_by_name"] = None
            item_meta["vlm_tags"] = json.dumps(parsed_tags)
            item_meta["hidden_detail"] = hidden_detail.strip()
            item_meta["kept_at"] = (" ".join(kept_at.split()) or None) if user["role"] in ("guard", "admin") else None
            item_meta["not_received"] = 0 if user["role"] in STAFF_ROLES else 1  # students still have it with them
            item_meta["extra_photos"] = json.dumps(extra_names)
            item_meta["spot"] = places.clean_spot(spot)
            item_meta["privacy_blurred"] = 1 if blur_info.get("blurred") else 0

            db.add_item(item_meta)
            matcher.save(path=BASE_DIR)

        # Proactive Matching against open lost reports + QR registry
        proactive_alerts = notifier.check_found_against_lost_and_registry(item_meta, matcher, BASE_DIR)
        storage.upload_data(BASE_DIR)

        return {
            "status": "success",
            "filename": safe_filename,
            "vlm_tags": parsed_tags,
            "privacy": blur_info,
            "proactive_alerts": len(proactive_alerts),
        }
    except Exception as e:
        print(f"CRITICAL ERROR in report_found: {str(e)}")
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/report-lost")
def report_lost(
    location: str = Form(...),
    contact: str = Form(...),
    description: str = Form(""),
    category: str = Form(""),
    time_window: str = Form(""),
    spot: str = Form("", max_length=40),
    visited: str = Form("", max_length=400),
    file: UploadFile = File(None),
    user: dict = Depends(get_current_user),
):
    try:
        reported_by = user["email"]

        os.makedirs(LOST_DIR, exist_ok=True)
        timestamp = int(time.time())
        save_path = None

        if file and file.filename:
            safe_filename = _photo_name("lost_", file)
            save_path = os.path.join(LOST_DIR, safe_filename)
            with open(save_path, "wb") as f:
                shutil.copyfileobj(file.file, f)
            privacy.blur_sensitive_regions(save_path, category=category)

        with matcher.lock:
            matcher.add_found_item(save_path, location, contact, description, category)
            item_meta = matcher.metadata[-1]
            item_meta["status"] = "lost"
            item_meta["timestamp"] = timestamp
            item_meta["reported_by"] = reported_by
            item_meta["claimed_by"] = None
            item_meta["claimed_by_name"] = None
            item_meta["time_window"] = time_window
            item_meta["spot"] = places.clean_spot(spot)
            item_meta["visited"] = places.clean_visited(visited)

            db.add_item(item_meta)
            matcher.save(path=BASE_DIR)

        # Immediately check against existing found items
        immediate_matches = notifier.check_lost_against_found(item_meta, matcher, BASE_DIR)
        storage.upload_data(BASE_DIR)

        return {
            "status": "success",
            "filename": item_meta["filename"],
            "immediate_matches": immediate_matches,
        }
    except Exception as e:
        print(f"CRITICAL ERROR in report_lost: {str(e)}")
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/search-lost")
def search_lost(
    file: UploadFile = File(None),
    text_query: str = Form(""),
    location: str = Form(""),
    category: str = Form(""),
    use_rerank: bool = Form(True),
    user_payload: dict = Depends(get_current_user),
):
    save_path = None
    try:
        os.makedirs(LOST_DIR, exist_ok=True)

        if file and file.filename:
            save_path = os.path.join(LOST_DIR, _photo_name("q_", file))
            with open(save_path, "wb") as f:
                shutil.copyfileobj(file.file, f)
            privacy.blur_sensitive_regions(save_path, category=category)

        if not (text_query and text_query.strip()) and not save_path:
            return JSONResponse(status_code=400, content={"error": "Provide image or text"})

        is_student = user_payload["role"] == "student"
        exclude = ("claimed", "lost", "resolved") if is_student else ("lost", "resolved")

        # Hybrid retrieval returns top 20 candidates
        candidates = matcher.hybrid_search(
            text_query=text_query,
            img_path=save_path,
            location=location,
            category=category,
            top_k=20,
            candidate_k=20,
            base_dir=BASE_DIR,
            status_exclude=exclude,
        )

        # VLM re-ranking on top 5 (with automatic fallback to hybrid scoring)
        reranked = False
        if use_rerank and candidates:
            candidates, reranked = vlm.rerank_candidates(
                query_text=text_query,
                query_img_path=save_path,
                candidates=candidates,
                found_dir=FOUND_DIR,
                top_n=5,
            )

        matches = [
            {**item_for(c, user_payload), "photo_links": photos.links_for(SECRET_KEY, c, user_payload)}
            for c in candidates[:5]
        ]
        return {"matches": matches, "reranked": reranked}
    except Exception as e:
        print(f"CRITICAL ERROR in search_lost: {str(e)}")
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})
    finally:
        # A search photo is only needed for the search; nobody can open it later
        if save_path and os.path.exists(save_path):
            try:
                os.remove(save_path)
            except OSError:
                pass


def item_for(item: dict, viewer: dict) -> dict:
    """The item without what this person may not see. Everyone may see that it was handed over, but
    only staff and its reporter see to whom. The private detail and the AI's notes about a found
    item (brand, marks) are the answers to the ownership questions, so claimants never get them.
    Other students never get the reporter's email or contact; the pages recognise a person's own
    reports by the email that is only left on those."""
    item = dict(item)
    reported_by = item.get("reported_by")
    item["claimed_by_me"] = claims.was_handed_to(item, viewer)
    item["place_id"] = places.place_of(item.get("location"))  # for the campus map
    item.pop("pickup_code", None)  # not even for staff: the owner has to show it
    is_reporter = (item.get("reported_by") or "").strip().lower() == (viewer.get("email") or "-").strip().lower()
    if viewer.get("role") not in ("guard", "admin") and not is_reporter:
        for key in ("claimed_by", "claimed_by_name", "handed_over_by", "reported_by", "contact"):
            item.pop(key, None)
        if item.get("status") != "lost":
            item.pop("vlm_tags", None)
        for key in ("asked_at", "still_missing_at", "handin_asked_at", "visited"):
            item.pop(key, None)
    if viewer.get("role") not in ("guard", "admin"):
        for key in ("hidden_detail", "kept_at", "ready_claim_id"):
            item.pop(key, None)
        if item.get("status") == "ready" and item["claimed_by_me"]:
            item["pickup"] = claims.pickup_for(db.get_item_by_filename(item["filename"]) or {}, viewer)
        if item["claimed_by_me"] and claims.finder_to_thank(db, {**item, "reported_by": reported_by}):
            item["can_thank"] = True
    return item


@app.get("/all-found")
def all_found(viewer: dict = Depends(get_current_user)):
    user_email = (viewer.get("email") or "").strip().lower()
    is_privileged = viewer.get("role") in ("admin", "guard")

    raw_items = matcher.metadata
    if not is_privileged:
        filtered = [
            i for i in raw_items
            if i.get("status", "held") != "resolved"
            or (user_email and (i.get("reported_by") or "").strip().lower() == user_email)
        ]
    else:
        filtered = [i for i in raw_items if i.get("status", "held") != "resolved"]

    just_given = db.get_handover_times(int(time.time()) - UNDO_HANDOVER_SECONDS) if is_privileged else {}
    safe_items = []
    for item in filtered:
        copy_item = item_for(item, viewer)
        if item.get("status") == "claimed" and item.get("claimed_at"):
            copy_item["erase_at"] = max(item["claimed_at"] + ERASE_AFTER_SECONDS, (item.get("restored_at") or 0) + RESTORED_KEPT_SECONDS)
            if just_given.get(item["filename"]) == item["claimed_at"]:
                copy_item["undo_until"] = item["claimed_at"] + UNDO_HANDOVER_SECONDS
        copy_item["has_hidden_detail"] = bool(item.get("hidden_detail"))
        copy_item["photo_links"] = photos.links_for(SECRET_KEY, item, viewer)
        safe_items.append(copy_item)

    reply = {"items": safe_items, "total": len(safe_items)}
    if is_privileged:  # the places used last, to pick from
        used = {}
        for item in sorted(raw_items, key=lambda i: i.get("timestamp") or 0, reverse=True):
            if item.get("kept_at"):
                used.setdefault(item["kept_at"].lower(), item["kept_at"])
        reply["kept_places"] = list(used.values())[:4]
    return JSONResponse(reply)


# ======================================================================
# Agentic Claim Verification Endpoints (Section 4.5)
# ======================================================================
def _photo_check(item: dict, confirmed: bool, pickup: Optional[dict] = None) -> dict:
    """What the page needs to ask a student who passed whether the item is theirs."""
    return {
        "check_photo": True,
        "confirmed": confirmed,
        "pickup": pickup,
        "not_received": bool(item.get("not_received")),
        "photo_links": {name: photos.clean_path(SECRET_KEY, name) for name in photos.photo_names(item)[:1]},
    }


@app.post("/api/claims/start")
def start_claim_verification(req: ClaimStartRequest, user: dict = Depends(get_current_user)):
    item = db.get_item_by_filename(req.item_filename)
    if not item:
        raise HTTPException(status_code=404, detail="Item not found")
    pickup = claims.pickup_for(item, user)
    if item.get("status") == "ready" and claims.was_handed_to(item, user):  # without a code while its finder has it
        return {"claim_id": item["ready_claim_id"], "questions": [], "item_filename": req.item_filename, **_photo_check(item, True, pickup)}
    done = claims.passed_claim(db, item, user["email"])
    if done:
        return {"claim_id": done["id"], "questions": [], "item_filename": req.item_filename, **_photo_check(item, bool(done["owner_confirmed"]))}
    blocked = claims.block_reason(db, item, user)
    if blocked:
        raise HTTPException(status_code=403, detail=blocked)
    claim_id, questions = claims.open_claim(db, vlm, item, user)
    return {"claim_id": claim_id, "questions": questions, "item_filename": req.item_filename}


@app.post("/api/claims/{claim_id}/submit")
def submit_claim_answers(claim_id: int, req: ClaimSubmitRequest, background: BackgroundTasks, user: dict = Depends(get_current_user)):
    claim = db.get_claim_verification(claim_id)
    if not claim:
        raise HTTPException(status_code=404, detail="Claim session not found")
    if claim["claimant_email"] != user["email"] and user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Not authorized for this claim")

    item = db.get_item_by_filename(claim["item_filename"])
    if not item:
        raise HTTPException(status_code=404, detail="Item not found")

    # One attempt per item: answers cannot be changed until the AI accepts them
    if claims.already_tried(db, claim["item_filename"], claim["claimant_email"]):
        raise HTTPException(status_code=403, detail=claims.ALREADY_TRIED)

    questions = json.loads(claim["questions_json"])
    eval_res = vlm.evaluate_claim(item, questions, req.answers)
    db.update_claim_evaluation(
        claim_id,
        req.answers,
        eval_res["recommendation"],
        eval_res["confidence"],
        eval_res["reasoning"],
        eval_res.get("expected_answers"),
    )
    background.add_task(storage.upload_data, BASE_DIR)  # after replying; a restart must not lose the answers

    contested = claims.is_contested(item)
    auto_approved = claims.settle(db, notifier, claim_id, item, user, eval_res)
    check = {"check_photo": False, "photo_links": {}}
    if claims.passed(item, eval_res["recommendation"]):
        check = _photo_check(item, False)
        notifier.notify_user(
            user_email=claim["claimant_email"],
            title=claims.CHECK_PHOTO_TITLE,
            message=claims.check_photo_message(item),
            found_filename=claim["item_filename"],
        )
    return {"claim_id": claim_id, "auto_approved": auto_approved, "contested": contested, **check, **claims.without_answers(eval_res)}


@app.post("/api/claims/{claim_id}/confirm")
def confirm_claim(claim_id: int, req: ClaimConfirmRequest, background: BackgroundTasks, user: dict = Depends(get_current_user)):
    """The claimant has seen the photo and says whether the item is theirs."""
    claim = db.get_claim_verification(claim_id)
    if not claim or claim["claimant_email"] != user["email"]:
        raise HTTPException(status_code=404, detail="Claim not found")
    item = db.get_item_by_filename(claim["item_filename"])
    if not item or not claims.passed(item, claim["recommendation"]):
        raise HTTPException(status_code=409, detail="This claim is now with a guard. Please visit the Student Centre security desk")
    if not db.confirm_claim(claim_id, req.is_mine, user["email"]):
        raise HTTPException(status_code=409, detail="You already answered this, or a guard has decided the claim")
    ready = None
    if req.is_mine:
        ready = claims.keep_for(db, matcher, claim, only_held=True)
        if ready:
            db.decide_claim(claim_id, "auto_approved", "ai_agent")
            claims.ask_finder(db, notifier, ready, int(time.time()))
        title, message = claims.approved_news(ready) if ready else (
            "A guard will check your claim",
            f"Your answers for '{claims.item_name(item)}' match, but someone else has asked for it too. "
            "Please visit the Student Centre security desk with your college ID.")
        notifier.notify_user(
            user_email=user["email"],
            title=title,
            message=message,
            found_filename=claim["item_filename"],
            way=claims.way_to(ready),
        )
    background.add_task(storage.upload_data, BASE_DIR)
    return {"is_mine": req.is_mine, "pickup": claims.pickup_for(ready, user) if ready else None,
            "not_received": bool(ready and ready.get("not_received"))}


@app.get("/api/claims")
def list_claims(user: dict = Depends(get_current_user)):
    if user["role"] in ["admin", "guard"]:
        records = db.get_claim_verifications()
    else:
        records = [claims.without_answers(c) for c in db.get_claim_verifications(claimant_email=user["email"])]
    return {"claims": records}


@app.post("/api/claims/{claim_id}/decide")
def decide_claim(claim_id: int, req: ClaimDecisionRequest, user: dict = Depends(get_current_user)):
    if user["role"] not in ("guard", "admin"):
        raise HTTPException(status_code=403, detail="Only guards and admins can decide claims")
    if req.decision not in ("approved", "rejected"):
        raise HTTPException(status_code=400, detail="Decision must be 'approved' or 'rejected'")

    claim = db.get_claim_verification(claim_id)
    if not claim:
        raise HTTPException(status_code=404, detail="Claim not found")

    if claim.get("admin_decision") not in (None, "", "pending", "auto_approved"):
        raise HTTPException(status_code=409, detail=f"This claim was already {claim['admin_decision']}")

    decided_item = db.get_item_by_filename(claim["item_filename"])
    name = claims.item_name(decided_item)

    if req.decision == "approved":
        # The item is handed over later, when its owner shows the code at the desk
        ready = claims.keep_for(db, matcher, claim, by=user)
        if not ready:
            raise HTTPException(status_code=409, detail=(
                f"This item is waiting for {decided_item['claimed_by_name']} to collect it. Put it back at the desk first"
                if (decided_item or {}).get("status") == "ready" else "This item is no longer listed"))
        db.decide_claim(claim_id, "approved", user["email"])
        claims.ask_finder(db, notifier, ready, int(time.time()))
        title, message = claims.approved_news(ready)
        notifier.notify_user(
            user_email=claim["claimant_email"],
            title=title,
            message=message,
            found_filename=claim["item_filename"],
            way=claims.way_to(ready),
        )
    else:
        db.decide_claim(claim_id, "rejected", user["email"])
        if decided_item and decided_item.get("status") == "ready" and decided_item.get("ready_claim_id") == claim_id:
            db.update_item_status(claim["item_filename"], "held", None, None, None)
            db.delete_code_alerts(claim["item_filename"])
            claims.refresh(db, matcher, claim["item_filename"])
        notifier.notify_user(
            user_email=claim["claimant_email"],
            title="Claim Not Approved",
            message=f"Your ownership claim for '{name}' could not be verified. You can still visit the Student Centre security desk with your student ID.",
            found_filename=claim["item_filename"],
        )

    storage.upload_data(BASE_DIR)
    return {"status": "success", "decision": req.decision}


# ======================================================================
# Belongings Registry & QR Tags Endpoints (Section 4.6)
# ======================================================================
@app.post("/api/registry")
def register_belonging(
    item_name: str = Form(...),
    category: str = Form("Others"),
    notes: str = Form(""),
    file: UploadFile = File(None),
    user: dict = Depends(get_current_user),
):
    os.makedirs(REGISTRY_DIR, exist_ok=True)
    qr_token = uuid.uuid4().hex[:10]
    filename = None
    vlm_tags = {}

    if file and file.filename:
        filename = _photo_name("reg_", file)
        save_path = os.path.join(REGISTRY_DIR, filename)
        with open(save_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        privacy.blur_sensitive_regions(save_path, category=category)
        vlm_tags = vlm.auto_tag_image(save_path)

    db.add_registry_item({
        "qr_token": qr_token,
        "owner_email": user["email"],
        "owner_name": user["name"],
        "item_name": item_name.strip(),
        "category": category.strip(),
        "notes": notes.strip(),
        "filename": filename,
        "vlm_tags": vlm_tags,
    })
    storage.upload_data(BASE_DIR)
    return {
        "status": "success",
        "qr_token": qr_token,
        "qr_url": f"{PUBLIC_FRONTEND_URL}/qr/{qr_token}",
        "vlm_tags": vlm_tags,
        "photo_links": qr_image_link(qr_token),
    }


def qr_image_link(qr_token: str) -> dict:
    return {f"qr:{qr_token}": photos.signed_url(SECRET_KEY, "qr", qr_token, f"/api/registry/{qr_token}/qr.png")}


@app.get("/api/registry")
def list_registry(user: dict = Depends(get_current_user)):
    items = db.get_registry_items(owner_email=None if user["role"] == "admin" else user["email"])
    for item in items:
        item["photo_links"] = qr_image_link(item["qr_token"])
    return {"items": items}


@app.delete("/api/registry/{qr_token}")
def remove_registry_item(qr_token: str, user: dict = Depends(get_current_user)):
    ok = db.delete_registry_item(qr_token, user["email"])
    if not ok:
        raise HTTPException(status_code=404, detail="Registered item not found")
    return {"status": "success"}


@app.get("/api/registry/{qr_token}/qr.png")
def get_qr_png(qr_token: str, base_url: Optional[str] = None, expires: Optional[str] = None, sig: Optional[str] = None):
    if not photos.is_valid(SECRET_KEY, "qr", qr_token, expires, sig):
        raise HTTPException(status_code=401, detail="Sign in to see this QR code")
    reg = db.get_registry_by_token(qr_token)
    if not reg:
        raise HTTPException(status_code=404, detail="QR token not found")
    target_url = f"{(base_url or PUBLIC_FRONTEND_URL).rstrip('/')}/qr/{qr_token}"
    img = qrcode.make(target_url)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


SAME_SCAN_SECONDS = 600  # reloading the page is not another scan
_tag_scans: dict[tuple[str, str], float] = {}  # (tag, who) -> when its owner was told


def _tell_owner_of_scan(reg: dict, user: dict) -> bool:
    """Saves that this person scanned the tag and alerts its owner. Returns whether the owner knows of it."""
    if (reg["owner_email"] or "").strip().lower() == user["email"].strip().lower():
        return False
    now = time.time()
    for scan, told_at in list(_tag_scans.items()):
        if now - told_at > SAME_SCAN_SECONDS:
            _tag_scans.pop(scan, None)
    if _tag_scans.setdefault((reg["qr_token"], user["email"]), now) == now:
        name = user.get("name") or user["email"]
        db.record_qr_scan(reg["qr_token"], None, None, None, scanner_email=user["email"], scanner_name=user.get("name"), scanner_roll=user.get("roll_number"))
        notifier.notify_user(
            user_email=reg["owner_email"],
            title=f"QR Tag Scanned: {reg['item_name']}",
            message=f"{name} ({user['email']}) scanned the QR tag on your '{reg['item_name']}'.",
        )
        storage.upload_soon(BASE_DIR)
    return True


@app.get("/api/qr/{qr_token}")
def get_qr_landing_info(qr_token: str, user: dict = Depends(get_current_user)):
    """What the finder sees after scanning a tag, without the owner's email or phone. The owner is told of the scan."""
    reg = db.get_registry_by_token(qr_token)
    if not reg:
        raise HTTPException(status_code=404, detail="QR tag not found")
    return {
        "owner_told": _tell_owner_of_scan(reg, user),
        "qr_token": qr_token,
        "item_name": reg["item_name"],
        "category": reg["category"],
        "notes": reg["notes"],
        "filename": reg["filename"],
        "photo_links": {reg["filename"]: photos.signed_url(SECRET_KEY, "registry_items", reg["filename"])} if reg["filename"] else {},
    }


@app.post("/api/qr/{qr_token}/notify")
def notify_qr_owner(qr_token: str, req: QRNotifyRequest, user: dict = Depends(get_current_user)):
    """Contact relay: notifies owner and logs who scanned the tag."""
    reg = db.get_registry_by_token(qr_token)
    if not reg:
        raise HTTPException(status_code=404, detail="QR tag not found")

    scanner_email, scanner_name, scanner_roll = user["email"], user.get("name"), user.get("roll_number")
    scanner_info = f"{scanner_name} ({scanner_email}, Roll: {scanner_roll})"
    msg = (
        f"Scanned by: {scanner_info}\n"
        f"Location: {req.location or 'Not specified'}\n"
        f"Finder message: {req.message or 'No message'}\n"
        f"Finder contact: {req.contact or scanner_email}"
    )
    notifier.notify_user(
        user_email=reg["owner_email"],
        title=f"QR Tag Scanned: {reg['item_name']}",
        message=msg,
    )
    if not db.add_message_to_scan(qr_token, scanner_email, int(time.time()) - 3600, req.message, req.location, req.contact or scanner_email):
        db.record_qr_scan(
            qr_token, req.message, req.location, req.contact or scanner_email,
            notified=1, scanner_email=scanner_email, scanner_name=scanner_name, scanner_roll=scanner_roll
        )
    storage.upload_data(BASE_DIR)
    return {"status": "success", "message": "Owner notified!"}


@app.get("/api/registry/{qr_token}/scans")
def get_registry_scans(qr_token: str, user: dict = Depends(get_current_user)):
    reg = db.get_registry_by_token(qr_token)
    if not reg:
        raise HTTPException(status_code=404, detail="QR token not found")
    if reg["owner_email"] != user["email"] and user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Not authorized to view scan logs for this item")
    return {"scans": db.get_qr_scans(qr_token)}


# ======================================================================
# Notifications, Telegram Bot & Loss Analytics
# ======================================================================
# Read and cleared alerts must be saved too, or they come back as new when the server restarts.
# People clear several in a row, so one save covers those of the next seconds.
ALERT_SAVE_WAIT = 15


@app.get("/api/notifications")
def get_notifications(user: dict = Depends(get_current_user)):
    return {"notifications": db.get_notifications(user["email"])}


@app.get("/api/notifications/stream")
async def stream_notifications(request: Request, token: Optional[str] = None):
    """Server-Sent Events (SSE) stream for real-time in-app alerts."""
    if not token:
        raise HTTPException(status_code=401, detail="Missing token")
    payload = signed_in_user(token)
    if not payload:
        raise HTTPException(status_code=401, detail="Invalid token")

    user_email = payload["email"]
    loop = asyncio.get_running_loop()
    q = notifier.subscribe(user_email, loop)

    async def event_generator():
        try:
            yield "retry: 10000\n: connected\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    item = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield f"data: {json.dumps(item)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            notifier.unsubscribe(user_email, q)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/notifications/{notif_id}/read")
def mark_notification_read(notif_id: int, user: dict = Depends(get_current_user)):
    if db.mark_notification_read(notif_id, user["email"]):
        storage.upload_soon(BASE_DIR, wait=ALERT_SAVE_WAIT)
    return {"status": "success"}


@app.delete("/api/notifications/{notif_id}")
def dismiss_notification(notif_id: int, user: dict = Depends(get_current_user)):
    if not db.delete_notification(notif_id, user["email"]):
        raise HTTPException(status_code=404, detail="Alert not found")
    storage.upload_soon(BASE_DIR, wait=ALERT_SAVE_WAIT)
    return {"status": "success"}


@app.delete("/api/notifications")
def clear_notifications(user: dict = Depends(get_current_user)):
    db.delete_all_notifications(user["email"])
    storage.upload_soon(BASE_DIR, wait=ALERT_SAVE_WAIT)
    return {"status": "success"}


@app.post("/api/telegram/webhook")
async def telegram_webhook(request: Request):
    # Telegram cannot sign in; it proves itself with the secret we gave it in secure_webhook()
    given = request.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
    if not tg_handler.token or not hmac.compare_digest(given.encode(), tg_handler.webhook_secret.encode()):
        raise HTTPException(status_code=401, detail="Not a Telegram request")
    update = await request.json()
    return await tg_handler.answer_update(update)


TELEGRAM_CODE_SECONDS = 10 * 60


@app.get("/api/telegram/link")
def get_telegram_link(user: dict = Depends(get_current_user)):
    return {"configured": bool(tg_handler.token), "connected": bool(db.get_chat_id_by_email(user["email"]))}


@app.post("/api/telegram/link")
def create_telegram_link(user: dict = Depends(get_current_user)):
    """One-time code that connects a Telegram chat to the signed-in account."""
    if not tg_handler.token:
        raise HTTPException(status_code=503, detail="The Telegram bot is not set up on the server")
    if not db.get_user_by_email(user["email"]):
        raise HTTPException(status_code=403, detail="Account not found")
    code = db.create_telegram_code(user["email"], TELEGRAM_CODE_SECONDS)
    username = tg_handler.bot_username()
    return {
        "code": code,
        "expires_in": TELEGRAM_CODE_SECONDS,
        "bot_username": username,
        "url": f"https://t.me/{username}?start={code}" if username else None,
    }


@app.delete("/api/telegram/link")
def remove_telegram_link(user: dict = Depends(get_current_user)):
    db.unlink_telegram_email(user["email"])
    storage.upload_data(BASE_DIR)
    return {"status": "success"}


@app.get("/api/telegram/status")
def telegram_status(user: dict = Depends(get_current_user)):
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Only administrators can read the bot status")
    return {
        "configured": bool(tg_handler.token),
        "valid_format": ":" in tg_handler.token,
        "webhook_secured": tg_handler.webhook_secured,
        "last_error": tg_handler.last_error,
    }


@app.get("/api/analytics")
def get_analytics(user: dict = Depends(get_current_user)):
    if user["role"] not in ["admin", "guard"]:
        raise HTTPException(status_code=403, detail="Permission denied")
    return compute_analytics(db)


@app.get("/api/analytics/places")
def get_reports_by_place(days: int = Query(30, ge=1, le=366), user: dict = Depends(get_current_user)):
    """For the hotspots on the campus map."""
    if user["role"] not in STAFF_ROLES:
        raise HTTPException(status_code=403, detail="Permission denied")
    return reports_by_place(db, int(time.time()) - days * 86400)


@app.get("/api/collection-hours")
def get_collection_hours(user: dict = Depends(get_current_user)):
    return {"hours": db.get_desk_hours()}


@app.put("/api/collection-hours")
def set_collection_hours(req: DeskHoursRequest, user: dict = Depends(get_current_user)):
    _require_admin(user)
    if not all(places.PLACE_BY_ID.get(p, {}).get("collection") for p in req.places):
        raise HTTPException(status_code=400, detail="That place has no collection point")
    db.set_desk_hours(req.places, req.days, req.opens, req.closes)
    storage.upload_data(BASE_DIR)
    return {"hours": db.get_desk_hours()}


# ======================================================================
# Campus Chat Endpoints
# ======================================================================
def _can_access_thread(thread_id: str, user: dict) -> bool:
    role = user.get("role", "student")
    email = user.get("email", "")
    if role == "guard":
        return thread_id == "gate_desk" or thread_id.startswith("guard_")
    if role == "admin":
        return thread_id == "admin_desk" or thread_id.startswith("admin_") or thread_id.startswith("support_")
    if thread_id.startswith("lost_tip_"):
        try:
            tip_id = int(thread_id[len("lost_tip_"):])
            tip = db.get_lost_tip(tip_id)
            return bool(tip and tip.get("status") == "accepted" and email in (tip.get("owner_email"), tip.get("finder_email")))
        except Exception:
            return False
    return thread_id in (f"guard_{email}", f"admin_{email}", f"support_{email}")


def _is_online(thread_id: str, viewer: dict) -> Optional[bool]:
    """Whether somebody on the other side of the chat is using the app. None for a shared desk."""
    now = time.time()
    active = {email: role for email, (role, at) in list(last_active.items()) if now - at < ONLINE_SECONDS}
    if thread_id.startswith("lost_tip_"):
        tip = db.get_lost_tip(int(thread_id[len("lost_tip_"):])) or {}
        others = {(tip.get(k) or "").lower() for k in ("owner_email", "finder_email")} - {viewer["email"].lower()}
        return any(email in active for email in others)
    prefix, _, student = thread_id.partition("_")
    if viewer["role"] in ("guard", "admin"):
        return None if thread_id in ("gate_desk", "admin_desk") else student.lower() in active
    return ("guard" if prefix == "guard" else "admin") in active.values()


def _alert_new_message(thread_id: str, sender: dict):
    """Tells the students in a chat that somebody wrote to them. Staff see their chats on their own page."""
    if thread_id.startswith("lost_tip_"):
        tip = db.get_lost_tip(int(thread_id[len("lost_tip_"):])) or {}
        students = {tip.get("owner_email"), tip.get("finder_email")}
    else:
        prefix, _, email = thread_id.partition("_")
        students = {email} if prefix in ("guard", "admin", "support") else set()
    who = {"guard": "Security", "admin": "Campus Admin"}.get(sender.get("role"), sender.get("name") or "Someone")
    for email in students - {sender["email"], None, ""}:
        notifier.notify_new_message(email, f"{who} sent you a message.")


def _format_thread_label(tid: str) -> str:
    if tid == "gate_desk":
        return places.MAIN_DESK
    if tid == "admin_desk":
        return "Campus Admin Desk"
    if tid.startswith("lost_tip_"):
        return f"Found Tip #{tid[len('lost_tip_'):]}"
    if tid.startswith("guard_"):
        return f"Guard: {tid[len('guard_'):]}"
    if tid.startswith("admin_"):
        return f"Admin: {tid[len('admin_'):]}"
    return tid.replace("support_", "Admin: ")


class LostTipDecisionRequest(BaseModel):
    decision: str  # "accept" | "dismiss"


@app.post("/api/lost-tips")
def create_lost_tip(
    lost_filename: str = Form(...),
    handoff_type: str = Form("direct_connect"),
    note: str = Form(...),
    file: UploadFile = File(None),
    user: dict = Depends(get_current_user),
):
    item = db.get_item_by_filename(lost_filename)
    if not item or item.get("status") != "lost":
        raise HTTPException(status_code=404, detail="Lost report not found or already resolved")

    owner_email = (item.get("reported_by") or "").strip()
    finder_email = (user.get("email") or "").strip()
    if owner_email == finder_email:
        raise HTTPException(status_code=400, detail="You cannot submit a found tip on your own lost report")

    if db.has_existing_lost_tip(lost_filename, finder_email):
        raise HTTPException(status_code=409, detail="You have already notified the owner about this item")

    if db.count_recent_lost_tips(finder_email, int(time.time()) - 86400) >= 5:
        raise HTTPException(status_code=429, detail="Daily limit reached (max 5 found tips per 24 hours)")

    clean_note = (note or "").strip()
    if len(clean_note) < 3:
        raise HTTPException(status_code=400, detail="Please include a short note (at least 3 characters)")

    if handoff_type not in ("guard_desk", "direct_connect"):
        handoff_type = "direct_connect"

    proof_filename = None
    if file and file.filename:
        os.makedirs(LOST_DIR, exist_ok=True)
        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in (".jpg", ".jpeg", ".png", ".webp"):
            ext = ".jpg"
        proof_filename = f"tip_{int(time.time())}_{uuid.uuid4().hex[:8]}{ext}"
        proof_path = os.path.join(LOST_DIR, proof_filename)
        with open(proof_path, "wb") as buf:
            shutil.copyfileobj(file.file, buf)
        privacy.blur_sensitive_regions(proof_path, category=item.get("category", ""))

    tip_id = db.create_lost_tip({
        "lost_filename": lost_filename,
        "finder_email": finder_email,
        "finder_name": user.get("name") or finder_email,
        "owner_email": owner_email,
        "handoff_type": handoff_type,
        "note": clean_note[:500],
        "proof_filename": proof_filename,
        "status": "pending",
    })

    if owner_email and owner_email != "anonymous":
        if handoff_type == "guard_desk":
            notifier.notify_user(
                user_email=owner_email,
                title="Lost Item Dropped at Security Desk!",
                message=f"Someone found '{claims.item_name(item)}' and left it at the Student Centre security desk. Note: {clean_note[:160]}",
                found_filename=lost_filename,
            )
        else:
            notifier.notify_user(
                user_email=owner_email,
                title="Someone Found Your Lost Item!",
                message=f"A finder wants to connect about '{claims.item_name(item)}': \"{clean_note[:160]}\". Open Alerts to accept or dismiss.",
                found_filename=lost_filename,
            )

    storage.upload_data(BASE_DIR)
    return {"status": "success", "tip_id": tip_id}


@app.get("/api/lost-tips")
def list_lost_tips(user: dict = Depends(get_current_user)):
    tips = db.get_lost_tips_for_user(user["email"])
    for tip in tips:
        for key in ("owner_email", "finder_email"):  # the other person's; they can talk in the chat
            if tip.get(key) != user["email"]:
                tip.pop(key, None)
        proof = tip.get("proof_filename")
        tip["photo_links"] = {proof: photos.signed_path(SECRET_KEY, proof)} if proof else {}
    return {"tips": tips}


@app.post("/api/lost-tips/{tip_id}/decide")
def decide_lost_tip(tip_id: int, req: LostTipDecisionRequest, user: dict = Depends(get_current_user)):
    tip = db.get_lost_tip(tip_id)
    if not tip:
        raise HTTPException(status_code=404, detail="Tip not found")
    if tip["owner_email"] != user["email"] and user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Only the item owner can respond to this tip")
    if req.decision not in ("accept", "dismiss"):
        raise HTTPException(status_code=400, detail="Decision must be 'accept' or 'dismiss'")

    if req.decision == "accept":
        thread_id = tip.get("chat_thread_id") or f"lost_tip_{tip_id}"
        db.update_lost_tip_status(tip_id, "accepted", chat_thread_id=thread_id)
        if not db.get_chat_messages(thread_id):
            db.add_chat_message(
                thread_id,
                tip["finder_email"],
                tip["finder_name"],
                "student",
                f"Hi! I found your lost item. Note: {tip['note']}",
                image_filename=None,
            )
        notifier.notify_user(
            user_email=tip["finder_email"],
            title="Owner Accepted Your Found Tip!",
            message="The owner accepted your connect request. Open Chat & Support to coordinate handover.",
            found_filename=tip["lost_filename"],
        )
        storage.upload_data(BASE_DIR)
        return {"status": "accepted", "chat_thread_id": thread_id}

    db.update_lost_tip_status(tip_id, "dismissed")
    storage.upload_data(BASE_DIR)
    return {"status": "dismissed"}


@app.get("/api/chat/threads")
def get_chat_threads(user: dict = Depends(get_current_user)):
    thread_ids = db.get_chat_threads(user["email"], user["role"])
    hidden = db.get_hidden_chat_ids(user["email"])
    threads = []
    for tid in thread_ids:
        msgs = db.get_chat_messages(tid)
        shown = [m for m in msgs if m["id"] not in hidden]
        default_msg = (
            "Start a conversation with Security Guard"
            if (tid == "gate_desk" or tid.startswith("guard_"))
            else "Start a conversation with Campus Admin"
        )
        if shown:
            lm = shown[-1]
            if lm.get("is_deleted"):
                last_msg = "🚫 This message was deleted"
            elif lm.get("image_filename") and not lm.get("body"):
                last_msg = "📷 Photo"
            elif lm.get("image_filename"):
                last_msg = f"📷 {lm['body']}"
            else:
                last_msg = lm["body"]
        else:
            last_msg = default_msg
        threads.append({"thread_id": tid, "name": _format_thread_label(tid), "last_msg": last_msg, "count": len(msgs), "online": _is_online(tid, user)})
    return {"threads": threads}


@app.get("/api/chat/threads/{thread_id}")
def get_thread_messages(thread_id: str, user: dict = Depends(get_current_user)):
    if not _can_access_thread(thread_id, user):
        raise HTTPException(status_code=403, detail="Access denied for this chat thread")
    messages = db.get_chat_messages(thread_id)
    hidden = db.get_hidden_chat_ids(user["email"])
    readers = db.get_chat_seen(thread_id)
    for m in messages:
        m["hidden"] = m["id"] in hidden  # still sent, as unread messages are found by counting
        m["seen"] = any(_has_seen(r, m, thread_id) for r in readers)
        name = m.get("image_filename")
        m["photo_links"] = {name: photos.signed_url(SECRET_KEY, "chat_media", name)} if name else {}
    return {"messages": messages}


def _has_seen(reader: dict, message: dict, thread_id: str) -> bool:
    if reader["last_id"] < message["id"] or reader["user_email"] == message["sender_email"]:
        return False
    # In a chat with a student, a guard reading another guard's message does not count
    with_student = thread_id.startswith(("guard_", "admin_", "support_")) and thread_id != "admin_desk"
    return not (with_student and reader["role"] in STAFF_ROLES and message["sender_role"] in STAFF_ROLES)


def _reply_target(thread_id: str, reply_to: Optional[int]) -> Optional[int]:
    """The message that is answered, if it is one of this chat."""
    msg = db.get_chat_message(reply_to) if reply_to else None
    return reply_to if msg and msg["thread_id"] == thread_id else None


@app.post("/api/chat/threads/{thread_id}/seen")
def mark_thread_seen(thread_id: str, req: SeenRequest, user: dict = Depends(get_current_user)):
    """This person has the chat open and has read up to this message."""
    if not _can_access_thread(thread_id, user):
        raise HTTPException(status_code=403, detail="Access denied for this chat thread")
    msg = db.get_chat_message(req.last_id)
    if not msg or msg["thread_id"] != thread_id:
        raise HTTPException(status_code=404, detail="Message not found")
    db.set_chat_seen(thread_id, user["email"], user["role"], req.last_id)
    return {"status": "success"}


@app.post("/api/chat/threads/{thread_id}")
def post_thread_message(thread_id: str, req: ChatMessageRequest, user: dict = Depends(get_current_user)):
    if not _can_access_thread(thread_id, user):
        raise HTTPException(status_code=403, detail="Access denied for this chat thread")
    body = req.body.strip()
    if not body:
        raise HTTPException(status_code=400, detail="Message cannot be empty")
    msg_id = db.add_chat_message(thread_id, user["email"], user["name"], user["role"], body, reply_to=_reply_target(thread_id, req.reply_to))
    _alert_new_message(thread_id, user)
    storage.upload_soon(BASE_DIR)
    return {"status": "success", "id": msg_id}


@app.post("/api/chat/threads/{thread_id}/upload")
def upload_chat_media(
    thread_id: str,
    file: UploadFile = File(...),
    body: str = Form(""),
    reply_to: Optional[int] = Form(None),
    user: dict = Depends(get_current_user),
):
    if not _can_access_thread(thread_id, user):
        raise HTTPException(status_code=403, detail="Access denied for this chat thread")
    os.makedirs(CHAT_MEDIA_DIR, exist_ok=True)
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in (".jpg", ".jpeg", ".png", ".webp", ".gif"):
        ext = ".jpg"
    fname = f"chat_{int(time.time())}_{uuid.uuid4().hex[:8]}{ext}"
    save_path = os.path.join(CHAT_MEDIA_DIR, fname)
    with open(save_path, "wb") as buf:
        shutil.copyfileobj(file.file, buf)
    msg_id = db.add_chat_message(thread_id, user["email"], user["name"], user["role"], (body or "").strip(), image_filename=fname, reply_to=_reply_target(thread_id, reply_to))
    _alert_new_message(thread_id, user)
    storage.upload_soon(BASE_DIR)
    return {"status": "success", "id": msg_id, "image_filename": fname}


@app.post("/api/chat/messages/hide")
def hide_chat_messages(req: HideMessagesRequest, user: dict = Depends(get_current_user)):
    """Deletes messages for this person only. Everyone else in the chat still sees them."""
    for msg_id in req.ids:
        msg = db.get_chat_message(msg_id)
        if not msg or not _can_access_thread(msg["thread_id"], user):
            raise HTTPException(status_code=404, detail="Message not found")
    db.hide_chat_messages(user["email"], req.ids)
    storage.upload_soon(BASE_DIR)
    return {"status": "success"}


@app.patch("/api/chat/messages/{msg_id}")
def edit_chat_message(msg_id: int, req: ChatMessageRequest, user: dict = Depends(get_current_user)):
    msg = db.get_chat_message(msg_id)
    if not msg:
        raise HTTPException(status_code=404, detail="Message not found")
    if msg["sender_email"] != user["email"]:
        raise HTTPException(status_code=403, detail="You can only edit your own messages")
    if msg.get("is_deleted"):
        raise HTTPException(status_code=400, detail="Cannot edit a deleted message")
    new_body = req.body.strip()
    if not new_body:
        raise HTTPException(status_code=400, detail="Message cannot be empty")
    db.update_chat_message(msg_id, new_body)
    storage.upload_soon(BASE_DIR)
    return {"status": "success"}


@app.delete("/api/chat/messages/{msg_id}")
def delete_chat_message(msg_id: int, user: dict = Depends(get_current_user)):
    msg = db.get_chat_message(msg_id)
    if not msg:
        raise HTTPException(status_code=404, detail="Message not found")
    if msg["sender_email"] != user["email"] and user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Not authorized to delete this message")
    db.delete_chat_message(msg_id)
    storage.upload_soon(BASE_DIR)
    return {"status": "success"}


@app.get("/api/push/key")
def get_push_key(user: dict = Depends(get_current_user)):
    """What a browser needs to receive our notifications. Empty if the server cannot send any."""
    return {"key": notifier.push.public_key}


@app.post("/api/push/subscribe")
def subscribe_to_push(req: PushSubscription, user: dict = Depends(get_current_user)):
    if not push.is_push_service(req.endpoint):
        raise HTTPException(status_code=400, detail="This browser's notifications are not supported")
    db.save_push_subscription(req.endpoint, user["email"], req.keys.p256dh, req.keys.auth)
    storage.upload_soon(BASE_DIR)
    return {"status": "success"}


@app.post("/api/push/unsubscribe")
def unsubscribe_from_push(req: PushEndpoint, user: dict = Depends(get_current_user)):
    db.delete_push_subscription(req.endpoint, user["email"])
    storage.upload_soon(BASE_DIR)
    return {"status": "success"}


MOST_WATCHES = 5


@app.get("/api/watches")
def list_watches(user: dict = Depends(get_current_user)):
    return {"watches": [{k: w[k] for k in ("id", "what", "place_id")} for w in db.get_watches(user["email"])], "most": MOST_WATCHES}


@app.post("/api/watches")
def add_watch(req: WatchRequest, user: dict = Depends(get_current_user)):
    """An alert for every new found item of a kind, from a place, or both, without a lost report."""
    what = " ".join(req.what.split())
    if not what and not req.place_id:
        raise HTTPException(status_code=400, detail="Choose an item, a place, or both")
    if what and not any(c.isalnum() for c in what):
        raise HTTPException(status_code=400, detail="Write what the item is, for example wallet")
    if req.place_id and req.place_id not in places.PLACE_BY_ID:
        raise HTTPException(status_code=400, detail="That place is not on the campus map")
    watch_id = db.add_watch(user["email"], what, req.place_id, MOST_WATCHES)
    if not watch_id:
        raise HTTPException(status_code=409, detail=f"You can have {MOST_WATCHES} of these. Remove one first.")
    storage.upload_soon(BASE_DIR)
    return {"id": watch_id}


@app.delete("/api/watches/{watch_id}")
def remove_watch(watch_id: int, user: dict = Depends(get_current_user)):
    if not db.delete_watch(watch_id, user["email"]):
        raise HTTPException(status_code=404, detail="This one is already removed")
    storage.upload_soon(BASE_DIR)
    return {"status": "success"}


@app.get("/api/admin/archive")
def get_item_archive(user: dict = Depends(get_current_user)):
    """Text records of erased handed-over items, for the CSV reports."""
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Only administrators can read the archive")
    return {"items": db.get_item_archive()}


@app.post("/api/admin/reset-data")
def reset_site_data(user: dict = Depends(get_current_user)):
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Only administrators can reset site data")

    db.clear_all_data()
    for folder in (FOUND_DIR, FOUND_RAW_DIR, LOST_DIR, REGISTRY_DIR, CHAT_MEDIA_DIR):
        if os.path.isdir(folder):
            for fname in os.listdir(folder):
                fpath = os.path.join(folder, fname)
                if os.path.isfile(fpath):
                    try:
                        os.remove(fpath)
                    except OSError:
                        pass

    with matcher.lock:
        matcher.metadata = []
        if hasattr(matcher, "index") and matcher.index is not None:
            matcher.index.reset()
        matcher.save(path=BASE_DIR)
    storage.upload_data(BASE_DIR)
    return {"status": "success", "message": "All site data cleared (user accounts preserved)."}


@app.post("/api/translate")
def translate_texts(req: TranslateRequest, user: dict = Depends(get_current_user)):
    clean_texts = [(t or "")[:1000] for t in (req.texts or [])[:40]]
    translated = vlm.translate_to_hinglish(clean_texts, target_lang=req.target or "hinglish")
    return {"translations": translated}


# Serve single page React app for all other routes (SPA routing support)
@app.get("/{catchall:path}", response_class=HTMLResponse)
def serve_spa(catchall: str):
    if catchall.startswith("api/") or catchall.startswith("found_items/") or catchall.startswith("lost_items/") or catchall.startswith("registry_items/") or catchall.startswith("chat_media/") or catchall.startswith("static/") or catchall.startswith("assets/"):
        return JSONResponse(status_code=404, content={"detail": "Not found"})

    dist_index = os.path.join(FRONTEND_DIR, "dist", "index.html")
    if os.path.exists(dist_index):
        with open(dist_index, encoding="utf-8") as f:
            return f.read()

    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_path):
        with open(index_path, encoding="utf-8") as f:
            return f.read()

    return HTMLResponse(
        """
        <html>
            <head><title>404 Found - Backend API</title></head>
            <body style="font-family:sans-serif;text-align:center;padding:50px;">
                <h1>404 Found API is Online</h1>
                <p>Semester 3 Backend Services Running.</p>
            </body>
        </html>
        """,
        status_code=200,
    )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860, ws_max_size=16384)
