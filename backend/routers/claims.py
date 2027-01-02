"""Claiming an item: the AI's questions, the photo check, and the decision of a guard."""
import json
import time
from typing import List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from pydantic import BaseModel

import claims
import limits
import photos
from core import BASE_DIR, SECRET_KEY, db, get_current_user, matcher, notifier, storage, vlm

router = APIRouter()

class ClaimStartRequest(BaseModel):
    item_filename: str


class ClaimSubmitRequest(BaseModel):
    answers: List[str]


class ClaimConfirmRequest(BaseModel):
    is_mine: bool


class ClaimDecisionRequest(BaseModel):
    decision: str  # "approved" | "rejected"


def _photo_check(item: dict, confirmed: bool, pickup: Optional[dict] = None) -> dict:
    """What the page needs to ask a student who passed whether the item is theirs."""
    return {
        "check_photo": True,
        "confirmed": confirmed,
        "pickup": pickup,
        "not_received": bool(item.get("not_received")),
        "photo_links": {name: photos.clean_path(SECRET_KEY, name) for name in photos.photo_names(item)[:1]},
    }


@router.post("/api/claims/start")
def start_claim_verification(req: ClaimStartRequest, user: dict = Depends(get_current_user)):
    limits.CLAIM_START.use(user["email"])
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


@router.post("/api/claims/{claim_id}/submit")
def submit_claim_answers(claim_id: int, req: ClaimSubmitRequest, background: BackgroundTasks, user: dict = Depends(get_current_user)):
    claim = db.get_claim_verification(claim_id)
    if not claim:
        raise HTTPException(status_code=404, detail="Claim session not found")
    if claim["claimant_email"] != user["email"] and user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Not authorized for this claim")

    item = db.get_item_by_filename(claim["item_filename"])
    if not item:
        raise HTTPException(status_code=404, detail="Item not found")

    with claims.checking(db, claim["item_filename"], claim["claimant_email"]) as may_go_on:
        if not may_go_on:
            raise HTTPException(status_code=409, detail=claims.BEING_CHECKED)
        # One attempt per item: answers cannot be changed until the AI accepts them
        if claims.already_tried(db, claim["item_filename"], claim["claimant_email"]):
            raise HTTPException(status_code=403, detail=claims.ALREADY_TRIED)
        eval_res = vlm.evaluate_claim(item, json.loads(claim["questions_json"]), req.answers)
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


@router.post("/api/claims/{claim_id}/confirm")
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


@router.get("/api/claims")
def list_claims(user: dict = Depends(get_current_user)):
    if user["role"] in ["admin", "guard"]:
        records = db.get_claim_verifications()
    else:
        records = [claims.without_answers(c) for c in db.get_claim_verifications(claimant_email=user["email"])]
    return {"claims": records}


@router.post("/api/claims/{claim_id}/decide")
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
