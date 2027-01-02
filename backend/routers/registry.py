"""Registered belongings and their QR tags."""
import io
import os
import time
import uuid
from typing import Optional

import qrcode
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

import photos
from core import (
    BASE_DIR, PUBLIC_FRONTEND_URL, REGISTRY_DIR, SECRET_KEY, _allowed_frontend, _photo_name,
    db, get_current_user, notifier, privacy, save_photo, storage, vlm,
)

router = APIRouter()

class QRNotifyRequest(BaseModel):
    message: str = ""
    location: str = ""
    contact: str = ""


@router.post("/api/registry")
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
        save_photo(file, save_path)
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


@router.get("/api/registry")
def list_registry(user: dict = Depends(get_current_user)):
    items = db.get_registry_items(owner_email=None if user["role"] == "admin" else user["email"])
    for item in items:
        item["photo_links"] = qr_image_link(item["qr_token"])
    return {"items": items}


@router.delete("/api/registry/{qr_token}")
def remove_registry_item(qr_token: str, user: dict = Depends(get_current_user)):
    ok = db.delete_registry_item(qr_token, user["email"])
    if not ok:
        raise HTTPException(status_code=404, detail="Registered item not found")
    return {"status": "success"}


@router.get("/api/registry/{qr_token}/qr.png")
def get_qr_png(request: Request, qr_token: str, base_url: Optional[str] = None, expires: Optional[str] = None, sig: Optional[str] = None):
    if not photos.is_valid(SECRET_KEY, "qr", qr_token, expires, sig):
        raise HTTPException(status_code=401, detail="Sign in to see this QR code")
    reg = db.get_registry_by_token(qr_token)
    if not reg:
        raise HTTPException(status_code=404, detail="QR token not found")
    target_url = f"{_allowed_frontend(request, base_url)}/qr/{qr_token}"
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


@router.get("/api/qr/{qr_token}")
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


@router.post("/api/qr/{qr_token}/notify")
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


@router.get("/api/registry/{qr_token}/scans")
def get_registry_scans(qr_token: str, user: dict = Depends(get_current_user)):
    reg = db.get_registry_by_token(qr_token)
    if not reg:
        raise HTTPException(status_code=404, detail="QR token not found")
    if reg["owner_email"] != user["email"] and user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Not authorized to view scan logs for this item")
    return {"scans": db.get_qr_scans(qr_token)}
