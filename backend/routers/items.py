"""Found and lost items: photos, reports, searches, and what staff do with them."""
import json
import os
import shutil
import time
from typing import List, Literal, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

import claims
import history
import limits
import photos
import places
from core import (
    BASE_DIR, CHAT_MEDIA_DIR, ERASE_AFTER_SECONDS, FOUND_DIR, FOUND_RAW_DIR, LOST_DIR,
    REGISTRY_DIR, RESTORED_KEPT_SECONDS, SECRET_KEY, STAFF_ROLES, UNDO_HANDOVER_SECONDS, _photo_name,
    _require_admin, db, erase_photos, get_current_user, matcher, notifier,
    privacy, save_photo, storage, vlm,
)

router = APIRouter()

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


@router.get("/found_items/{filename}")
def found_photo(filename: str, expires: Optional[str] = None, sig: Optional[str] = None, small: bool = False):
    return _serve_photo(FOUND_DIR, "found_items", filename, expires, sig, small)


@router.get("/lost_items/{filename}")
def lost_photo(filename: str, expires: Optional[str] = None, sig: Optional[str] = None, small: bool = False):
    return _serve_photo(LOST_DIR, "lost_items", filename, expires, sig, small)


@router.get("/registry_items/{filename}")
def registry_photo(filename: str, expires: Optional[str] = None, sig: Optional[str] = None):
    return _serve_photo(REGISTRY_DIR, "registry_items", filename, expires, sig)


@router.get("/chat_media/{filename}")
def chat_photo(filename: str, expires: Optional[str] = None, sig: Optional[str] = None):
    return _serve_photo(CHAT_MEDIA_DIR, "chat_media", filename, expires, sig)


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


class DisputeRequest(BaseModel):
    reason: Optional[str] = ""


class TranslateRequest(BaseModel):
    texts: List[str]
    target: Optional[str] = "hinglish"


class StillMissingRequest(BaseModel):
    still_missing: bool


class ThanksRequest(BaseModel):
    note: str = Field("", max_length=300)


def _close_lost_reports(email: str, item: dict | None) -> list:
    """Someone got this item back, so their lost reports of that kind are done. Others stay open.
    Returns those it closed."""
    closed = db.resolve_lost_requests(email, (item or {}).get("category"))
    for known in matcher.metadata:
        if known["filename"] in closed:
            known["status"] = "resolved"
    return closed


@router.post("/api/vlm/auto-tag")
def vlm_auto_tag(
    file: UploadFile = File(...),
    category: str = Form(""),
    user: dict = Depends(get_current_user),
):
    """Applies CPU privacy blur first, then extracts structured VLM tags (with cache & fallback)."""
    limits.AUTO_TAG.use(user["email"])
    os.makedirs(LOST_DIR, exist_ok=True)
    tmp_path = os.path.join(LOST_DIR, _photo_name("preview_", file))
    try:
        save_photo(file, tmp_path)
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


@router.post("/api/items/{filename}/status")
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


@router.post("/api/items/{filename}/undo-handover")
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


@router.post("/api/items/{filename}/received")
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


@router.get("/api/items/{filename}/history")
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


@router.post("/api/items/{filename}/thanks")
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


@router.post("/api/items/{filename}/still-missing")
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


@router.put("/api/items/{filename}/kept-at")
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


@router.post("/api/items/move")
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


@router.post("/api/items/{filename}/dispute")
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


@router.put("/api/items/{filename}")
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
            matcher.remove_vectors([filename])
            matcher.rebuild_index(BASE_DIR)  # makes the one that is missing now
            matcher.save(path=BASE_DIR)
    storage.upload_data(BASE_DIR)
    return {"status": "success"}


@router.delete("/api/items/{filename}")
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
        matcher.remove_items(filenames)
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


@router.post("/api/items/delete")
def delete_items(req: ItemsRequest, user: dict = Depends(get_current_user)):
    _require_admin(user)
    return {"deleted": _put_in_deleted(req.filenames, user)}


def _add_found(
    user: dict, file: UploadFile, location: str, contact: str, description: str, category: str, hidden_detail: str,
    kept_at: str, spot: str, ask_if_same: bool, vlm_tags: str, extra_files=(), not_these=(),
) -> dict:
    """Saves one found item, here only: the caller uploads the data. With `ask_if_same` an item that
    looks like a recent one, other than `not_these`, is not saved and the reply names that one."""
    reported_by = user["email"]

    os.makedirs(FOUND_DIR, exist_ok=True)
    os.makedirs(FOUND_RAW_DIR, exist_ok=True)
    timestamp = int(time.time())
    safe_filename = _photo_name("", file)
    raw_path = os.path.join(FOUND_RAW_DIR, safe_filename)
    save_path = os.path.join(FOUND_DIR, safe_filename)

    # Store unblurred original privately for backend AI claim verification
    save_photo(file, raw_path)
    extras = [(ef, _photo_name("", ef)) for ef in extra_files[:2] if ef and ef.filename]
    try:
        for ef, ef_name in extras:
            save_photo(ef, os.path.join(FOUND_RAW_DIR, ef_name))
    except HTTPException:
        for name in (safe_filename, *(n for _, n in extras)):
            if os.path.exists(os.path.join(FOUND_RAW_DIR, name)):
                os.remove(os.path.join(FOUND_RAW_DIR, name))
        raise
    shutil.copy2(raw_path, save_path)

    # Privacy Protection: blur faces & ID numbers on the public copy before storage/VLM auto-tag
    blur_info = privacy.blur_sensitive_regions(save_path, category=category)

    # Optional extra photos (2-3 photo pooling)
    extra_paths = []
    extra_names = []
    for _, ef_name in extras:
        ef_path = os.path.join(FOUND_DIR, ef_name)
        shutil.copy2(os.path.join(FOUND_RAW_DIR, ef_name), ef_path)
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
        if same and same["filename"] not in not_these:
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
    return {
        "status": "success",
        "filename": safe_filename,
        "vlm_tags": parsed_tags,
        "privacy": blur_info,
        "proactive_alerts": len(proactive_alerts),
    }


@router.post("/report-found")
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
        added = _add_found(user, file, location, contact, description, category, hidden_detail, kept_at, spot,
                           ask_if_same, vlm_tags, extra_files)
        if added["status"] == "success":
            storage.upload_data(BASE_DIR)
        return added
    except HTTPException:
        raise
    except Exception as e:
        print(f"CRITICAL ERROR in report_found: {str(e)}")
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


MOST_IN_BATCH = 10


class BatchItem(BaseModel):
    description: str = Field("", max_length=1000)
    category: str = Field("", max_length=40)
    vlm_tags: str = ""
    ask_if_same: bool = True


@router.post("/api/items/batch-found")
def report_found_batch(
    files: List[UploadFile] = File(...),
    details: str = Form(...),
    location: str = Form(..., min_length=1, max_length=200),
    contact: str = Form(..., min_length=1, max_length=200),
    kept_at: str = Form("", max_length=80),
    spot: str = Form("", max_length=40),
    user: dict = Depends(get_current_user),
):
    """Several items that a guard takes in together, one photo each. `details` is a list with one
    entry for each photo. One that fails does not hold up the others: each gets its own result."""
    if user["role"] not in STAFF_ROLES:
        raise HTTPException(status_code=403, detail="Only guards and admins can add several items at once")
    try:
        rows = TypeAdapter(List[BatchItem]).validate_json(details)
    except ValidationError:
        raise HTTPException(status_code=422, detail="The details of the items could not be read")
    if len(rows) != len(files) or len(rows) > MOST_IN_BATCH:
        raise HTTPException(status_code=422, detail=f"Send up to {MOST_IN_BATCH} photos, each with its details")

    results, added = [], set()
    for file, row in zip(files, rows):
        try:
            result = _add_found(user, file, location, contact, row.description, row.category, "", kept_at, spot,
                                row.ask_if_same, row.vlm_tags, not_these=added)  # two alike in one batch are two items
            if result["status"] == "success":
                added.add(result["filename"])
            results.append({k: result[k] for k in ("status", "filename", "proactive_alerts") if k in result})
        except HTTPException as e:
            results.append({"status": "error", "detail": e.detail})
        except Exception as e:
            print(f"Could not add an item of a batch: {e}")
            results.append({"status": "error", "detail": "This item could not be added. Please try again"})
    if added:
        storage.upload_data(BASE_DIR)
    return {"results": results}


@router.post("/report-lost")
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
            save_photo(file, save_path)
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
    except HTTPException:
        raise
    except Exception as e:
        print(f"CRITICAL ERROR in report_lost: {str(e)}")
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


@router.post("/search-lost")
def search_lost(
    file: UploadFile = File(None),
    text_query: str = Form(""),
    location: str = Form(""),
    category: str = Form(""),
    use_rerank: bool = Form(True),
    user_payload: dict = Depends(get_current_user),
):
    limits.SEARCH.use(user_payload["email"])
    save_path = None
    try:
        os.makedirs(LOST_DIR, exist_ok=True)

        if file and file.filename:
            save_path = os.path.join(LOST_DIR, _photo_name("q_", file))
            save_photo(file, save_path)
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
    except HTTPException:
        raise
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


@router.get("/all-found")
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


@router.post("/api/translate")
def translate_texts(req: TranslateRequest, user: dict = Depends(get_current_user)):
    clean_texts = [(t or "")[:1000] for t in (req.texts or [])[:40]]
    translated = vlm.translate_to_hinglish(clean_texts, target_lang=req.target or "hinglish")
    return {"translations": translated}
