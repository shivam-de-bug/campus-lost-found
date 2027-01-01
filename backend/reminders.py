"""Hourly nudges: hand in a found item, collect an approved one, items that are about to be erased, and lost reports
that may be out of date."""
import claims

DAY = 24 * 60 * 60
COLLECT_EVERY = 3 * DAY  # after the approval, then again
COLLECT_UNTIL = 12 * DAY  # after that staff can put the item back at the desk
LEAVING_AFTER = 27 * DAY  # unclaimed items are erased after 30 days
ASK_AFTER = 30 * DAY
CLOSE_AFTER = 7 * DAY  # without an answer

HAND_IN_AFTER = DAY  # the first time, then every three days
HAND_IN_EVERY = 3 * DAY
HAND_IN_UNTIL = 14 * DAY

COLLECT_TITLE = "Reminder: collect your item"
MISSING_TITLE = "Still missing?"


def run(db, matcher, notifier, now: int) -> bool:
    """Sends what is due and returns whether anything changed."""
    items = db.get_items()
    collected = _remind_to_collect(db, notifier, items, now)
    leaving = _warn_staff(db, notifier, items, now)
    asked = _ask_if_still_missing(db, matcher, notifier, items, now)
    hand_in = _remind_to_hand_in(db, notifier, items, now)
    return collected or leaving or asked or hand_in


def _remind_to_hand_in(db, notifier, items, now) -> bool:
    sent = False
    for item in items:
        if not item.get("not_received") or (item.get("status") or "held") not in ("held", "ready"):
            continue
        asked_at = item.get("handin_asked_at")
        due = asked_at + HAND_IN_EVERY if asked_at else item["timestamp"] + HAND_IN_AFTER
        if due <= now <= item["timestamp"] + HAND_IN_UNTIL:
            claims.ask_finder(db, notifier, item, now)
            sent = True
    return sent


def _remind_to_collect(db, notifier, items, now) -> bool:
    sent = False
    for item in items:
        ready_at = item.get("ready_at")
        if item.get("status") != "ready" or item.get("not_received") or not ready_at or now - ready_at > COLLECT_UNTIL:
            continue
        if now - max(ready_at, item.get("reminded_at") or 0) < COLLECT_EVERY:
            continue
        db.set_item_times(item["filename"], reminded_at=now)
        notifier.notify_user(
            user_email=item["claimed_by"],
            title=COLLECT_TITLE,
            message=(f"'{claims.item_name(item)}' is still waiting for you at {claims.pickup_place(item)}. "
                     f"Show the guard this code: {item['pickup_code']}. Bring your college ID."),
            found_filename=item["filename"],
            way=claims.way_to(item),
        )
        sent = True
    return sent


def _warn_staff(db, notifier, items, now) -> bool:
    def age(item):
        return now - (item.get("held_since") or item.get("timestamp") or now)

    held = [i for i in items if (i.get("status") or "held") == "held" and not i.get("reminded_at")]
    if not any(age(i) >= LEAVING_AFTER for i in held):
        return False
    # Those of the next day too, so that staff get one list a day and not an alert for every item
    due = [i for i in held if age(i) >= LEAVING_AFTER - DAY]
    names = [claims.item_name(i) for i in due]
    listed = ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")
    for item in due:
        db.set_item_times(item["filename"], reminded_at=now)
    for u in db.get_users():
        if u.get("role") in ("guard", "admin"):
            notifier.notify_user(
                user_email=u["email"],
                title="Unclaimed items leave soon",
                message=f"No one has claimed these in almost 30 days, so they are removed from the site within 4 days: {listed}.",
            )
    return True


def _ask_if_still_missing(db, matcher, notifier, items, now) -> bool:
    changed = False
    for item in items:
        if item.get("status") != "lost":
            continue
        name, filename, asked_at = claims.item_name(item), item["filename"], item.get("asked_at")
        if asked_at and now - asked_at >= CLOSE_AFTER:
            db.close_lost_report(filename, now)
            title, message = "Lost report closed", f"We did not hear back about '{name}', so we closed your report. If it is still missing, report it again."
        elif not asked_at and now - max(item.get("timestamp") or now, item.get("still_missing_at") or 0) >= ASK_AFTER:
            db.set_item_times(filename, asked_at=now)
            title, message = MISSING_TITLE, f"You reported '{name}' a month ago. Tell us in My Reports if it is still missing. Without an answer we close the report in 7 days."
        else:
            continue
        claims.refresh(db, matcher, filename)
        notifier.notify_user(user_email=item["reported_by"], title=title, message=message, lost_filename=filename)
        changed = True
    return changed
