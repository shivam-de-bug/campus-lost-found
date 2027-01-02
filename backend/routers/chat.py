"""Chats with security and admins, and tips from somebody who found a lost item."""
import os
import time
import uuid
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

import claims
import photos
import places
from core import (
    BASE_DIR, CHAT_MEDIA_DIR, LOST_DIR, SECRET_KEY, STAFF_ROLES, db,
    get_current_user, last_active, notifier, privacy, save_photo, storage,
)

router = APIRouter()

ONLINE_SECONDS = 5 * 60


class ChatMessageRequest(BaseModel):
    body: str
    reply_to: Optional[int] = None


class SeenRequest(BaseModel):
    last_id: int


class HideMessagesRequest(BaseModel):
    ids: List[int] = Field(max_length=500)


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


@router.post("/api/lost-tips")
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
        save_photo(file, proof_path)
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


@router.get("/api/lost-tips")
def list_lost_tips(user: dict = Depends(get_current_user)):
    tips = db.get_lost_tips_for_user(user["email"])
    for tip in tips:
        for key in ("owner_email", "finder_email"):  # the other person's; they can talk in the chat
            if tip.get(key) != user["email"]:
                tip.pop(key, None)
        proof = tip.get("proof_filename")
        tip["photo_links"] = {proof: photos.signed_path(SECRET_KEY, proof)} if proof else {}
    return {"tips": tips}


@router.post("/api/lost-tips/{tip_id}/decide")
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


@router.get("/api/chat/threads")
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


@router.get("/api/chat/threads/{thread_id}")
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


@router.post("/api/chat/threads/{thread_id}/seen")
def mark_thread_seen(thread_id: str, req: SeenRequest, user: dict = Depends(get_current_user)):
    """This person has the chat open and has read up to this message."""
    if not _can_access_thread(thread_id, user):
        raise HTTPException(status_code=403, detail="Access denied for this chat thread")
    msg = db.get_chat_message(req.last_id)
    if not msg or msg["thread_id"] != thread_id:
        raise HTTPException(status_code=404, detail="Message not found")
    db.set_chat_seen(thread_id, user["email"], user["role"], req.last_id)
    return {"status": "success"}


@router.post("/api/chat/threads/{thread_id}")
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


@router.post("/api/chat/threads/{thread_id}/upload")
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
    save_photo(file, save_path)
    msg_id = db.add_chat_message(thread_id, user["email"], user["name"], user["role"], (body or "").strip(), image_filename=fname, reply_to=_reply_target(thread_id, reply_to))
    _alert_new_message(thread_id, user)
    storage.upload_soon(BASE_DIR)
    return {"status": "success", "id": msg_id, "image_filename": fname}


@router.post("/api/chat/messages/hide")
def hide_chat_messages(req: HideMessagesRequest, user: dict = Depends(get_current_user)):
    """Deletes messages for this person only. Everyone else in the chat still sees them."""
    for msg_id in req.ids:
        msg = db.get_chat_message(msg_id)
        if not msg or not _can_access_thread(msg["thread_id"], user):
            raise HTTPException(status_code=404, detail="Message not found")
    db.hide_chat_messages(user["email"], req.ids)
    storage.upload_soon(BASE_DIR)
    return {"status": "success"}


@router.patch("/api/chat/messages/{msg_id}")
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


@router.delete("/api/chat/messages/{msg_id}")
def delete_chat_message(msg_id: int, user: dict = Depends(get_current_user)):
    msg = db.get_chat_message(msg_id)
    if not msg:
        raise HTTPException(status_code=404, detail="Message not found")
    if msg["sender_email"] != user["email"] and user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Not authorized to delete this message")
    db.delete_chat_message(msg_id)
    storage.upload_soon(BASE_DIR)
    return {"status": "success"}
