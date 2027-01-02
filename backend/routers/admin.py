"""For staff: accounts, statistics, desk hours, deleted items."""
import os
import re
import time
import uuid
from typing import List

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

import history
import photos
import places
from core import (
    BASE_DIR, CHAT_MEDIA_DIR, DELETED_KEPT_SECONDS, FOUND_DIR, FOUND_RAW_DIR, LOST_DIR,
    REGISTRY_DIR, SECRET_KEY, STAFF_ROLES, _require_admin, db, erase_photos,
    get_current_user, hash_password, matcher, storage,
)
from analytics import compute_analytics, reports_by_place

router = APIRouter()

class StaffRequest(BaseModel):
    name: str
    email: str
    role: str


class DeskHoursRequest(BaseModel):
    places: List[str] = Field(min_length=1, max_length=60)
    days: str = Field(pattern=r"^0?1?2?3?4?5?6?$")
    opens: str = Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    closes: str = Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")


def _same_mailbox(email: str) -> str:
    """Gmail ignores dots and +tags, so j.doe@gmail.com and jdoe@gmail.com are one person."""
    name, _, domain = email.strip().lower().partition("@")
    if domain in ("gmail.com", "googlemail.com"):
        return name.split("+")[0].replace(".", "") + "@gmail.com"
    return f"{name}@{domain}"


def _find_staff(email: str) -> dict | None:
    key = _same_mailbox(email)
    return next((u for u in db.get_users() if u["role"] in STAFF_ROLES and _same_mailbox(u["email"]) == key), None)


def _staff_view(u: dict) -> dict:
    return {k: u.get(k) for k in ("id", "name", "email", "role", "created_at")}


@router.get("/api/staff")
def list_staff(user: dict = Depends(get_current_user)):
    _require_admin(user)
    return {"staff": [_staff_view(u) for u in db.get_users() if u["role"] in STAFF_ROLES]}


@router.post("/api/staff")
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


@router.delete("/api/staff/{user_id}")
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


@router.get("/api/users")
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


@router.get("/api/admin/deleted")
def list_deleted_items(user: dict = Depends(get_current_user)):
    _require_admin(user)
    return {"items": [
        {**{k: d["item"].get(k) for k in ("filename", "description", "category", "location", "status", "reported_by", "timestamp")},
         "deleted_by": d["deleted_by_name"] or d["deleted_by"], "deleted_at": d["deleted_at"],
         "gone_at": d["deleted_at"] + DELETED_KEPT_SECONDS, "photo_links": photos.links_for(SECRET_KEY, d["item"], user)}
        for d in db.get_deleted_items()
    ]}


@router.post("/api/admin/deleted/{filename}/restore")
def restore_item(filename: str, user: dict = Depends(get_current_user)):
    _require_admin(user)
    with matcher.lock:
        if not db.restore_item(filename):
            raise HTTPException(status_code=404, detail="This item is no longer among the deleted ones")
        matcher.metadata.append({k: v for k, v in db.get_item_by_filename(filename).items() if k != "pickup_code"})
        matcher.rebuild_index(BASE_DIR)  # reads only the photos of this item
        matcher.save(path=BASE_DIR)
    history.note(db, filename, "restored", "Brought back after it was deleted", user)
    storage.upload_data(BASE_DIR)
    return {"status": "success"}


@router.delete("/api/admin/deleted/{filename}")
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


@router.get("/api/analytics")
def get_analytics(user: dict = Depends(get_current_user)):
    if user["role"] not in ["admin", "guard"]:
        raise HTTPException(status_code=403, detail="Permission denied")
    return compute_analytics(db)


@router.get("/api/analytics/places")
def get_reports_by_place(days: int = Query(30, ge=1, le=366), user: dict = Depends(get_current_user)):
    """For the hotspots on the campus map."""
    if user["role"] not in STAFF_ROLES:
        raise HTTPException(status_code=403, detail="Permission denied")
    return reports_by_place(db, int(time.time()) - days * 86400)


@router.get("/api/collection-hours")
def get_collection_hours(user: dict = Depends(get_current_user)):
    return {"hours": db.get_desk_hours()}


@router.put("/api/collection-hours")
def set_collection_hours(req: DeskHoursRequest, user: dict = Depends(get_current_user)):
    _require_admin(user)
    if not all(places.PLACE_BY_ID.get(p, {}).get("collection") for p in req.places):
        raise HTTPException(status_code=400, detail="That place has no collection point")
    db.set_desk_hours(req.places, req.days, req.opens, req.closes)
    storage.upload_data(BASE_DIR)
    return {"hours": db.get_desk_hours()}


@router.get("/api/admin/archive")
def get_item_archive(user: dict = Depends(get_current_user)):
    """Text records of erased handed-over items, for the CSV reports."""
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Only administrators can read the archive")
    return {"items": db.get_item_archive()}


@router.post("/api/admin/reset-data")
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
