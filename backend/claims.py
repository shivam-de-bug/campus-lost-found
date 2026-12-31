"""Who may claim an item. Shared by the website and the Telegram bot, so both follow the same rules."""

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


def alert_staff_of_reclaim(db, notifier, item: dict, user: dict):
    for u in db.get_users():
        if u.get("role") in ("guard", "admin"):
            notifier.notify_user(
                user_email=u["email"],
                title="New claim on a handed-over item",
                message=f"{user.get('name') or user['email']} ({user['email']}) also claims '{item_name(item)}'. Please review the claim.",
                found_filename=item["filename"],
            )
