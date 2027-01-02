"""Alerts on the site, in the browser and on Telegram, and the watches that raise them."""
import asyncio
import hmac
import json
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

import places
import push
from core import BASE_DIR, db, get_current_user, notifier, signed_in_user, storage, tg_handler

router = APIRouter()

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


# Read and cleared alerts must be saved too, or they come back as new when the server restarts.
# People clear several in a row, so one save covers those of the next seconds.
ALERT_SAVE_WAIT = 15


@router.get("/api/notifications")
def get_notifications(user: dict = Depends(get_current_user)):
    return {"notifications": db.get_notifications(user["email"])}


@router.get("/api/notifications/stream")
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


@router.post("/api/notifications/{notif_id}/read")
def mark_notification_read(notif_id: int, user: dict = Depends(get_current_user)):
    if db.mark_notification_read(notif_id, user["email"]):
        storage.upload_soon(BASE_DIR, wait=ALERT_SAVE_WAIT)
    return {"status": "success"}


@router.delete("/api/notifications/{notif_id}")
def dismiss_notification(notif_id: int, user: dict = Depends(get_current_user)):
    if not db.delete_notification(notif_id, user["email"]):
        raise HTTPException(status_code=404, detail="Alert not found")
    storage.upload_soon(BASE_DIR, wait=ALERT_SAVE_WAIT)
    return {"status": "success"}


@router.delete("/api/notifications")
def clear_notifications(user: dict = Depends(get_current_user)):
    db.delete_all_notifications(user["email"])
    storage.upload_soon(BASE_DIR, wait=ALERT_SAVE_WAIT)
    return {"status": "success"}


@router.post("/api/telegram/webhook")
async def telegram_webhook(request: Request):
    # Telegram cannot sign in; it proves itself with the secret we gave it in secure_webhook()
    given = request.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
    if not tg_handler.token or not hmac.compare_digest(given.encode(), tg_handler.webhook_secret.encode()):
        raise HTTPException(status_code=401, detail="Not a Telegram request")
    update = await request.json()
    return await tg_handler.answer_update(update)


TELEGRAM_CODE_SECONDS = 10 * 60


@router.get("/api/telegram/link")
def get_telegram_link(user: dict = Depends(get_current_user)):
    return {"configured": bool(tg_handler.token), "connected": bool(db.get_chat_id_by_email(user["email"]))}


@router.post("/api/telegram/link")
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


@router.delete("/api/telegram/link")
def remove_telegram_link(user: dict = Depends(get_current_user)):
    db.unlink_telegram_email(user["email"])
    storage.upload_data(BASE_DIR)
    return {"status": "success"}


@router.get("/api/telegram/status")
def telegram_status(user: dict = Depends(get_current_user)):
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Only administrators can read the bot status")
    return {
        "configured": bool(tg_handler.token),
        "valid_format": ":" in tg_handler.token,
        "webhook_secured": tg_handler.webhook_secured,
        "last_error": tg_handler.last_error,
    }


@router.get("/api/push/key")
def get_push_key(user: dict = Depends(get_current_user)):
    """What a browser needs to receive our notifications. Empty if the server cannot send any."""
    return {"key": notifier.push.public_key}


@router.post("/api/push/subscribe")
def subscribe_to_push(req: PushSubscription, user: dict = Depends(get_current_user)):
    if not push.is_push_service(req.endpoint):
        raise HTTPException(status_code=400, detail="This browser's notifications are not supported")
    db.save_push_subscription(req.endpoint, user["email"], req.keys.p256dh, req.keys.auth)
    storage.upload_soon(BASE_DIR)
    return {"status": "success"}


@router.post("/api/push/unsubscribe")
def unsubscribe_from_push(req: PushEndpoint, user: dict = Depends(get_current_user)):
    db.delete_push_subscription(req.endpoint, user["email"])
    storage.upload_soon(BASE_DIR)
    return {"status": "success"}


MOST_WATCHES = 5


@router.get("/api/watches")
def list_watches(user: dict = Depends(get_current_user)):
    return {"watches": [{k: w[k] for k in ("id", "what", "place_id")} for w in db.get_watches(user["email"])], "most": MOST_WATCHES}


@router.post("/api/watches")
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


@router.delete("/api/watches/{watch_id}")
def remove_watch(watch_id: int, user: dict = Depends(get_current_user)):
    if not db.delete_watch(watch_id, user["email"]):
        raise HTTPException(status_code=404, detail="This one is already removed")
    storage.upload_soon(BASE_DIR)
    return {"status": "success"}
