"""Who may claim an item. Shared by the website and the Telegram bot, so both follow the same rules."""
import json
import os
import secrets
from contextlib import contextmanager

import history
import places
from vlm_service import asks_where_or_when

ALREADY_TRIED = (
    "You have already attempted the AI interview for this item. Please claim it by meeting an "
    "Admin or Security Guard in person with your campus ID."
)

BEING_CHECKED = "Your answers for this item are being checked already. Please wait a moment."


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


@contextmanager
def checking(db, filename: str, email: str):
    """For the time that the AI checks an answer. Without it, answers sent twice at the same moment
    would both be checked, as neither is saved yet. Yields whether this one may go on."""
    mine = db.begin_claim_check(filename, email)
    try:
        yield mine
    finally:
        if mine:
            db.end_claim_check(filename, email)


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
    if item.get("status") == "ready":
        if was_handed_to(item, user):
            return "This item is waiting for you. Show the code from your Alerts to a guard to collect it"
        return ("Someone else has been approved to collect this item. If it is yours, raise a dispute "
                "or talk to a guard at the Student Centre security desk")
    if already_tried(db, item["filename"], user["email"]):
        return ALREADY_TRIED
    return None


def dispute_block_reason(item: dict, user: dict) -> str | None:
    """Why this user may not raise a dispute, or None if they may. A dispute says that an item went
    to the wrong person, so somebody else must have been given it or approved to collect it."""
    if item.get("status") in ("lost", "resolved"):
        return "Only a found item can be disputed"
    if item.get("status") == "disputed":
        return "A dispute is already open for this item"
    if user.get("role") in ("guard", "admin"):
        return None
    if was_handed_to(item, user):
        return "This item is already yours, so there is nothing to dispute"
    if item.get("status") not in ("claimed", "ready"):
        return "Nobody has been given this item yet. If it is yours, claim it"
    return None


def is_contested(item: dict) -> bool:
    """Once an item has been promised or handed to someone, only a person can decide who it
    really belongs to."""
    return item.get("status") in ("claimed", "ready") or bool(item.get("claimed_at"))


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


READY_TITLE = "Ready to collect"
WEBSITE = os.environ.get("PUBLIC_FRONTEND_URL", "https://campus-lost-found-rose-ten.vercel.app").strip().rstrip("/")


def pickup_place(item: dict | None) -> str:
    """Where to go. The rest of "Gate 1, shelf B" is only for staff."""
    return ((item or {}).get("kept_at") or "").split(",")[0].strip() or places.MAIN_DESK


def way_to(item: dict | None) -> str | None:
    """The link that shows the walk to an item that can be collected, if the campus map has its place."""
    if not item or item.get("status") != "ready" or item.get("not_received"):
        return None
    place = places.place_of(pickup_place(item))
    return f"{WEBSITE}/campus-map?to={place}" if place else None


def ready_message(item: dict) -> str:
    return (f"Your claim for '{item_name(item)}' is approved. Collect it from {pickup_place(item)}. "
            f"Show the guard this code: {item['pickup_code']}. Bring your college ID.")


def approved_news(item: dict) -> tuple[str, str]:
    """Title and message for the person whose claim was approved. Nobody is sent to the desk for an
    item that is not there yet."""
    if item.get("not_received"):
        return "Claim approved", (f"'{item_name(item)}' is yours, but its finder has not handed it in yet. "
                                  "Please wait: we tell you as soon as you can collect it.")
    return READY_TITLE, ready_message(item)


HAND_IN_TITLE = "Please hand in the item"


def ask_finder(db, notifier, item: dict, now: int):
    """Asks the student who still has the item to bring it to the desk."""
    if not item.get("not_received"):
        return
    db.set_item_times(item["filename"], handin_asked_at=now)
    start = f"The owner of '{item_name(item)}' is waiting for it." if item.get("status") == "ready" else f"'{item_name(item)}' is not at the desk yet."
    notifier.notify_user(
        user_email=item["reported_by"],
        title=HAND_IN_TITLE,
        message=f"{start} Please take it to the Student Centre security desk. If you already did, ask the guard to mark it as received.",
        found_filename=item["filename"],
    )


def pickup_for(item: dict, user: dict) -> dict | None:
    """The code and place, only for the person the item is kept for, and once it is at the desk."""
    if item.get("status") != "ready" or item.get("not_received") or not was_handed_to(item, user):
        return None
    return {"code": item["pickup_code"], "place": pickup_place(item)}


def finder_to_thank(db, item: dict) -> dict | None:
    """The student who handed the item in, unless its owner has thanked them already."""
    if item.get("status") != "claimed" or item.get("thanked_at"):
        return None
    finder = db.get_user_by_email(item.get("reported_by") or "")
    if not finder or finder.get("role") in ("guard", "admin") or was_handed_to(item, finder):
        return None
    return finder


def refresh(db, matcher, filename: str) -> dict | None:
    """Copies an item's saved state into the list that the pages are served from. The pickup code
    stays in the database, so it cannot slip out with an item."""
    item = db.get_item_by_filename(filename)
    if item:
        for known in matcher.metadata:
            if known["filename"] == filename:
                known.update({k: v for k, v in item.items() if k != "pickup_code"})
    return item


def keep_for(db, matcher, claim: dict, only_held: bool = False, by: dict | None = None) -> dict | None:
    """After an approval by this guard, or else by the AI check: the item waits for its owner, with
    a new code. Returns the item, or None if it could not be kept for them."""
    code = f"{secrets.randbelow(10000):04d}"
    if not db.make_ready(claim["item_filename"], claim["id"], claim["claimant_email"], claim["claimant_name"], code, only_held):
        return None
    history.note(db, claim["item_filename"], "approved", f"Claim by {claim['claimant_name']} approved", by, claim_id=claim["id"])
    return refresh(db, matcher, claim["item_filename"])


def alert_staff_of_reclaim(db, notifier, item: dict, user: dict):
    for u in db.get_users():
        if u.get("role") in ("guard", "admin"):
            notifier.notify_user(
                user_email=u["email"],
                title="New claim on an item someone else has",
                message=f"{user.get('name') or user['email']} ({user['email']}) also claims '{item_name(item)}'. Please review the claim.",
                found_filename=item["filename"],
            )
