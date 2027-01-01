"""What happened to an item, for guards and admins: what the log recorded, and for items from
before there was a log, what their saved state still tells."""
FIELDS = {"description": "Name", "location": "Location", "category": "Category", "time_window": "Time window", "contact": "Contact"}


def note(db, filename: str, action: str, text: str, user: dict | None = None, detail: str = "", claim_id: int | None = None):
    """Without a user it was the site itself."""
    db.add_log(filename, action, text, detail, (user or {}).get("email"), (user or {}).get("name"), (user or {}).get("role"), claim_id)


def note_edit(db, item: dict, changes: dict, user: dict):
    changed = [k for k in FIELDS if k in changes and (changes[k] or "") != (item.get(k) or "")]
    if not changed:
        return

    def short(value):
        value = value or "not set"
        return value if len(value) <= 60 else value[:59] + "…"

    # The contact is only named: an old phone number should not live on here
    lines = [f"{FIELDS[k]}: {short(item.get(k))} → {short(changes[k])}" for k in changed if k != "contact"]
    text = f"{FIELDS[changed[0]]} changed" if len(changed) == 1 else "Details changed"
    if "contact" in changed and len(changed) > 1:
        lines.append("Contact changed")
    note(db, item["filename"], "edited", text, user, "\n".join(lines))


def events(db, item: dict) -> list[dict]:
    """Newest first."""
    people = {u["email"].lower(): u for u in db.get_users()}

    def event(action, text, at, email=None, name=None, role=None, detail=""):
        known = people.get((email or "").lower(), {})
        return {"action": action, "text": text, "detail": detail or "", "at": at,
                "by": name or known.get("name") or email or None, "role": role or known.get("role")}

    log = db.get_log(item["filename"])
    found = [event(e["action"], e["text"], e["created_at"], e["actor_email"], e["actor_name"], e["actor_role"], e["detail"]) for e in log]
    noted = {e["claim_id"] for e in log if e["action"] == "approved"}
    for c in db.get_claim_verifications(item_filename=item["filename"]):
        who, decision, by = c["claimant_name"], c.get("admin_decision"), c.get("decided_by")
        if decision == "rejected" and by == c["claimant_email"]:
            found.append(event("rejected", "Claim closed", c["updated_at"], by, who, detail="Said the item in the photo is not theirs"))
        elif decision == "rejected":
            found.append(event("rejected", f"Claim by {who} not approved", c["updated_at"], by))
        elif c["id"] not in noted and (decision == "approved" or (decision == "auto_approved" and by == "ai_agent")):
            found.append(event("approved", f"Claim by {who} approved", c["updated_at"], None if by == "ai_agent" else by))
    if item.get("status") == "claimed" and item.get("claimed_at") and not any(e["action"] == "handed_over" for e in log):
        found.append(event("handed_over", handed_over_text(item), item["claimed_at"], item.get("handed_over_by")))
    found.sort(key=lambda e: e["at"], reverse=True)
    found.append(event("reported", "Reported as lost" if item.get("status") == "lost" else "Reported", item.get("timestamp"), item.get("reported_by")))
    return found


def handed_over_text(item: dict) -> str:
    return f"Handed over to {item['claimed_by_name']}" if item.get("claimed_by_name") else "Handed over"
