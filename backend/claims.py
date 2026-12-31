"""Who may claim an item. Shared by the website and the Telegram bot, so both follow the same rules."""
import json

from vlm_service import asks_where_or_when

ALREADY_TRIED = (
    "You have already attempted the AI interview for this item. Please claim it by meeting an "
    "Admin or Security Guard in person with your campus ID."
)


def _same(a, b) -> bool:
    return bool(a) and (a or "").strip().lower() == (b or "").strip().lower()


def item_name(item: dict | None) -> str:
    """For messages to people, who never see file names."""
    return (item or {}).get("description") or (item or {}).get("category") or "an item"


def without_answers(claim: dict) -> dict:
    """For the claimant: without the AI's notes, which give away the right answers."""
    return {k: v for k, v in claim.items() if k not in ("reasoning", "expected_answers", "expected_answers_json")}


def was_handed_to(item: dict, user: dict) -> bool:
    """claimed_by holds an email or a roll number, depending on how staff closed the item."""
    roll = user.get("roll_number")
    return _same(item.get("claimed_by"), user.get("email")) or (not _same(roll, "n/a") and _same(item.get("claimed_by"), roll))


def already_tried(db, filename: str, email: str) -> bool:
    return any(
        _same(c.get("claimant_email"), email) and c.get("recommendation") != "pending"
        for c in db.get_claim_verifications(item_filename=filename)
    )


def unanswered(db, filename: str, email: str) -> dict | None:
    """A claim this user opened but never answered. They get the same questions again, so opening
    a claim many times neither fills the staff list nor lets anyone shop for easier questions."""
    return next((
        c for c in db.get_claim_verifications(item_filename=filename)
        if _same(c.get("claimant_email"), email) and c.get("recommendation") == "pending" and c.get("admin_decision") == "pending"
    ), None)


def open_claim(db, vlm, item: dict, user: dict) -> tuple[int, list[str]]:
    """The claim to answer and its questions. Continues one that this user opened earlier, with new
    questions if the old ones asked where or when, which the item's card shows."""
    opened = unanswered(db, item["filename"], user["email"])
    if opened:
        questions = json.loads(opened["questions_json"])
        if any(asks_where_or_when(q) for q in questions):
            questions = vlm.generate_verification_questions(item)
            db.set_claim_questions(opened["id"], questions)
        return opened["id"], questions
    questions = vlm.generate_verification_questions(item)
    return db.create_claim_verification({
        "item_filename": item["filename"],
        "claimant_email": user["email"],
        "claimant_name": user.get("name") or user["email"],
        "questions": questions,
    }), questions


def block_reason(db, item: dict, user: dict) -> str | None:
    """Why this user may not start a claim, or None if they may."""
    if item.get("status") in ("lost", "resolved"):
        return "This item is a lost report, so it cannot be claimed"
    if _same(item.get("reported_by"), user["email"]):
        return "You cannot claim an item that you reported"
    if item.get("status") == "claimed" and was_handed_to(item, user):
        return "This item was already handed over to you"
    if already_tried(db, item["filename"], user["email"]):
        return ALREADY_TRIED
    return None


def is_contested(item: dict) -> bool:
    """Once an item has been handed over, only a person can decide who it really belongs to."""
    return item.get("status") == "claimed" or bool(item.get("claimed_at"))


def passed(item: dict, recommendation: str) -> bool:
    """The AI believes the claimant, so they may see the clear photo and say if the item is theirs."""
    return recommendation == "accept" and not is_contested(item)


def passed_claim(db, item: dict, email: str) -> dict | None:
    """This user's claim that passed and is still open, to continue where they left off."""
    return next((
        c for c in db.get_claim_verifications(item_filename=item["filename"])
        if _same(c.get("claimant_email"), email) and passed(item, c.get("recommendation"))
        and c.get("owner_confirmed") != 0 and c.get("admin_decision") in ("pending", "auto_approved")
    ), None)


def is_sure(eval_res: dict) -> bool:
    return eval_res["recommendation"] == "accept" and float(eval_res["confidence"]) >= 0.90


def settle(db, notifier, claim_id: int, item: dict, user: dict, eval_res: dict) -> bool:
    """After the AI check: approves the claim if the AI is sure, and says whether it did. Approval
    only means the claimant may come to the desk; staff still check their ID and hand the item over."""
    if is_contested(item):
        if eval_res["recommendation"] != "reject":
            alert_staff_of_reclaim(db, notifier, item, user)
        return False
    if not is_sure(eval_res):
        return False
    db.decide_claim(claim_id, "auto_approved", "ai_agent_90_gate")
    return True


CHECK_PHOTO_TITLE = "Is this your item?"


def check_photo_message(item: dict) -> str:
    return (f"Your answers for '{item_name(item)}' match. Open the item and tap Claim to see its "
            "photo and tell us if it is yours.")


APPROVED_TITLE = "Claim Approved (Ready for Handover)"


def approved_message(item: dict) -> str:
    return (f"Your ownership claim for '{item_name(item)}' has been approved! "
            "Please bring your student ID to the Security Desk for handover.")


def alert_staff_of_reclaim(db, notifier, item: dict, user: dict):
    for u in db.get_users():
        if u.get("role") in ("guard", "admin"):
            notifier.notify_user(
                user_email=u["email"],
                title="New claim on a handed-over item",
                message=f"{user.get('name') or user['email']} ({user['email']}) also claims '{item_name(item)}'. Please review the claim.",
                found_filename=item["filename"],
            )
