"""Signing in: with a password or a campus Google account."""
import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
import uuid
from typing import Optional
from urllib.parse import urlencode

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

import limits
from core import (
    ALLOWED_EMAIL_DOMAIN, BASE_DIR, PUBLIC_FRONTEND_URL, SECRET_KEY, _allowed_frontend, db,
    generate_token, get_current_user, hash_password, storage, verify_password,
)
from routers.admin import _find_staff

router = APIRouter()

GOOGLE_CLIENT_ID = os.environ.get("GOOGLE_CLIENT_ID", "").strip()
GOOGLE_CLIENT_SECRET = os.environ.get("GOOGLE_CLIENT_SECRET", "").strip()
GOOGLE_REDIRECT_URI = os.environ.get("GOOGLE_REDIRECT_URI", "").strip()


class RegisterRequest(BaseModel):
    email: str
    password: str
    name: str
    roll_number: str = "N/A"
    role: str = "student"


class LoginRequest(BaseModel):
    email: str
    password: str


class GoogleAuthRequest(BaseModel):
    id_token: str


class OAuthExchangeRequest(BaseModel):
    code: str = Field(max_length=100)


@router.post("/api/auth/register")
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


@router.post("/api/auth/login")
def login(req: LoginRequest, request: Request):
    email = req.email.strip().lower()
    address = limits.address_of(request)
    limits.LOGIN_BY_ADDRESS.use(address)
    limits.LOGIN_BY_BOTH.use(f"{address} {email}")
    limits.LOGIN_BY_ACCOUNT.use(email)
    user = db.get_user_by_email(email)
    if not user or not verify_password(req.password, user["password_hash"], user["salt"]):
        raise HTTPException(status_code=400, detail="Invalid email or password")
    limits.LOGIN_BY_BOTH.forget(f"{address} {email}")
    limits.LOGIN_BY_ACCOUNT.forget(email)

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


def _upsert_google_user(info: dict) -> dict:
    """Account for a Google profile: anyone on the campus domain, plus staff an admin has added
    with any other address, such as Gmail."""
    clean_email = (info.get("email") or "").strip().lower()
    name, picture = info.get("name", ""), info.get("picture", "")
    if info.get("email_verified") not in (True, "true"):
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


STATE_SECONDS = 10 * 60  # to choose an account at Google
EXCHANGE_SECONDS = 30
_exchange_codes: dict[str, tuple[str, float]] = {}  # code -> (email, until when)
_exchange_lock = threading.Lock()


def _sign_state(text: str) -> str:
    return hmac.new(SECRET_KEY.encode(), b"google-state." + text.encode(), hashlib.sha256).hexdigest()


def _make_state(frontend_url: str, nonce: str) -> str:
    """What Google hands back to us unchanged. Signed, so that nobody else can write one."""
    data = {"frontend_url": frontend_url, "nonce": nonce, "exp": time.time() + STATE_SECONDS}
    text = base64.urlsafe_b64encode(json.dumps(data).encode()).decode()
    return f"{text}.{_sign_state(text)}"


def _read_state(state: Optional[str]) -> Optional[dict]:
    text, _, signature = (state or "").partition(".")
    if not hmac.compare_digest(signature.encode(), _sign_state(text).encode()):
        return None
    data = json.loads(base64.urlsafe_b64decode(text))
    return data if data["exp"] > time.time() else None


def _nonce_cookie(nonce: str) -> str:
    """One for each sign-in, so that two open tabs do not get in each other's way."""
    return f"google_sign_in_{nonce}"


def _make_exchange_code(email: str) -> str:
    """Goes into the address bar in place of the login itself, which would stay in the browser's
    history. Worth nothing once it was used or after half a minute."""
    code, now = secrets.token_urlsafe(32), time.time()
    with _exchange_lock:
        for old in [c for c, (_, until) in _exchange_codes.items() if until < now]:
            del _exchange_codes[old]
        _exchange_codes[code] = (email, now + EXCHANGE_SECONDS)
    return code


def _resolve_google_callback_uri(request: Request) -> str:
    if GOOGLE_REDIRECT_URI:
        return GOOGLE_REDIRECT_URI
    url = str(request.url_for("google_oauth_callback"))
    if request.headers.get("x-forwarded-proto") == "https" and url.startswith("http://"):
        url = "https://" + url[len("http://"):]
    return url


@router.get("/api/auth/google/config")
def google_oauth_config():
    return {
        "enabled": bool(GOOGLE_CLIENT_ID),
        "client_id": GOOGLE_CLIENT_ID,
        "oauth_flow": bool(GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET),
        "allowed_domain": ALLOWED_EMAIL_DOMAIN,
    }


@router.get("/api/auth/google/authorize")
def google_oauth_authorize(request: Request, frontend_url: Optional[str] = None):
    if not GOOGLE_CLIENT_ID or not GOOGLE_CLIENT_SECRET:
        raise HTTPException(status_code=503, detail="Google OAuth is not configured on the server")
    target_fe = _allowed_frontend(request, frontend_url)
    nonce = secrets.token_urlsafe(16)
    callback = _resolve_google_callback_uri(request)
    params = urlencode({
        "client_id": GOOGLE_CLIENT_ID,
        "redirect_uri": callback,
        "response_type": "code",
        "scope": "openid email profile",
        "access_type": "online",
        "prompt": "select_account",
        "state": _make_state(target_fe, nonce),
    })
    reply = RedirectResponse(f"https://accounts.google.com/o/oauth2/v2/auth?{params}")
    # Only the browser that began may finish, or a link could sign somebody into another person's account
    reply.set_cookie(_nonce_cookie(nonce), "1", max_age=STATE_SECONDS, path="/api/auth/google/callback",
                     secure=callback.startswith("https://"), httponly=True, samesite="lax")
    return reply


@router.get("/api/auth/google/callback", name="google_oauth_callback")
def google_oauth_callback(
    request: Request,
    code: Optional[str] = None,
    state: Optional[str] = None,
    error: Optional[str] = None,
):
    begun = _read_state(state)
    target_fe = _allowed_frontend(request, begun["frontend_url"]) if begun else PUBLIC_FRONTEND_URL

    if error or not code:
        msg = error or "Google sign-in was cancelled"
        return RedirectResponse(f"{target_fe}/login?{urlencode({'oauth_error': msg})}")

    if not begun or _nonce_cookie(begun["nonce"]) not in request.cookies:
        return RedirectResponse(f"{target_fe}/login?{urlencode({'oauth_error': 'That sign-in has run out. Please try again'})}")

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
        reply = RedirectResponse(f"{target_fe}/login?{urlencode({'oauth_code': _make_exchange_code(user['email'])})}")
        reply.delete_cookie(_nonce_cookie(begun["nonce"]), path="/api/auth/google/callback")
        return reply
    except HTTPException as he:
        return RedirectResponse(f"{target_fe}/login?{urlencode({'oauth_error': str(he.detail)})}")
    except Exception as e:
        return RedirectResponse(f"{target_fe}/login?{urlencode({'oauth_error': f'Google sign-in error: {e}'})}")


@router.post("/api/auth/google")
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

    return _signed_in(_upsert_google_user(info))


@router.post("/api/auth/oauth-exchange")
def exchange_oauth_code(req: OAuthExchangeRequest):
    """Gives the login for a code from the Google sign-in, once."""
    with _exchange_lock:
        email, until = _exchange_codes.pop(req.code, ("", 0))
    user = db.get_user_by_email(email) if until > time.time() else None
    if not user:
        raise HTTPException(status_code=400, detail="That sign-in has run out. Please try again")
    return _signed_in(user)


def _signed_in(user: dict) -> dict:
    return {
        "token": generate_token(user),
        "user": {
            "name": user["name"],
            "email": user["email"],
            "role": user["role"],
            "roll_number": user["roll_number"],
            "picture": user.get("picture", ""),
        },
    }


@router.get("/api/auth/me")
def get_me(user: dict = Depends(get_current_user)):
    return {"user": user}
