import os
import json
import time
import asyncio
import smtplib
from email.message import EmailMessage
import httpx


class NotificationService:
    """
    Handles in-app, Email (Resend or Gmail SMTP), and Telegram match alerts,
    plus proactive matching between found items, open lost reports, and registry items.
    """

    def __init__(self, db):
        self.db = db
        self.resend_key = os.environ.get("RESEND_API_KEY", "").strip()
        self.resend_from = os.environ.get("RESEND_FROM_EMAIL", "404 Found <onboarding@resend.dev>").strip()
        self.smtp_host = os.environ.get("SMTP_HOST", "smtp.gmail.com").strip()
        self.smtp_port = int(os.environ.get("SMTP_PORT", "587"))
        self.smtp_user = os.environ.get("SMTP_USER", "").strip()
        self.smtp_pass = os.environ.get("SMTP_PASS", "").strip()
        self.tg_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        self._subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]]] = {}

    def subscribe(self, user_email: str, loop: asyncio.AbstractEventLoop) -> asyncio.Queue:
        key = (user_email or "").strip().lower()
        q: asyncio.Queue = asyncio.Queue(maxsize=50)
        self._subscribers.setdefault(key, []).append((loop, q))
        return q

    def unsubscribe(self, user_email: str, q: asyncio.Queue):
        key = (user_email or "").strip().lower()
        subs = self._subscribers.get(key, [])
        self._subscribers[key] = [(lp, qq) for (lp, qq) in subs if qq is not q]

    def _publish_realtime(self, user_email: str, payload: dict):
        key = (user_email or "").strip().lower()
        for lp, q in list(self._subscribers.get(key, [])):
            try:
                lp.call_soon_threadsafe(q.put_nowait, payload)
            except Exception:
                pass

    def send_email(self, to_email: str, subject: str, body: str) -> bool:
        if not to_email or "@" not in to_email or to_email == "anonymous":
            return False

        # 1. Try Resend API
        if self.resend_key:
            try:
                with httpx.Client(timeout=10.0) as client:
                    resp = client.post(
                        "https://api.resend.com/emails",
                        headers={"Authorization": f"Bearer {self.resend_key}"},
                        json={
                            "from": self.resend_from,
                            "to": [to_email],
                            "subject": subject,
                            "text": body,
                        },
                    )
                    if 200 <= resp.status_code < 300:
                        return True
                    print(f"EMAIL_WARN (Resend): {resp.status_code} {resp.text[:150]}")
            except Exception as e:
                print(f"EMAIL_WARN (Resend): {e}")

        # 2. Fallback to Gmail SMTP
        if self.smtp_user and self.smtp_pass:
            try:
                msg = EmailMessage()
                msg["Subject"] = subject
                msg["From"] = self.smtp_user
                msg["To"] = to_email
                msg.set_content(body)
                with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=10) as server:
                    server.starttls()
                    server.login(self.smtp_user, self.smtp_pass)
                    server.send_message(msg)
                return True
            except Exception as e:
                print(f"EMAIL_WARN (SMTP): {e}")

        return False

    def send_telegram(self, chat_id: str, text: str) -> bool:
        if not self.tg_token or not chat_id:
            return False
        try:
            url = f"https://api.telegram.org/bot{self.tg_token}/sendMessage"
            transport = httpx.HTTPTransport(local_address="0.0.0.0", retries=1)
            with httpx.Client(timeout=20.0, transport=transport) as client:
                resp = client.post(url, json={"chat_id": str(chat_id), "text": text, "parse_mode": "HTML"})
                if resp.status_code != 200:
                    print(f"TG_SEND_ERR: {resp.status_code} {resp.text[:200]}")
                    return False
                return True
        except Exception as e:
            print(f"TG_WARN: {e}")
            return False

    def notify_user(self, user_email: str, title: str, message: str, found_filename=None, lost_filename=None, match_score=None, chat_id=None):
        """Sends in-app notification and dispatches Email / Telegram if configured."""
        if user_email and user_email != "anonymous":
            notif_id = self.db.add_notification(
                user_email=user_email,
                channel="in_app",
                title=title,
                message=message,
                found_filename=found_filename,
                lost_filename=lost_filename,
                match_score=match_score,
            )
            self._publish_realtime(user_email, {
                "id": notif_id,
                "user_email": user_email,
                "channel": "in_app",
                "title": title,
                "message": message,
                "found_filename": found_filename,
                "lost_filename": lost_filename,
                "match_score": match_score,
                "is_read": 0,
                "created_at": int(time.time()),
            })
            self.send_email(user_email, f"[404 Found] {title}", message)

        tg_chat = chat_id or (self.db.get_chat_id_by_email(user_email) if user_email else None)
        if tg_chat and self.send_telegram(tg_chat, f"<b>{title}</b>\n{message}"):
            if user_email:
                self.db.add_notification(
                    user_email=user_email,
                    channel="telegram",
                    title=title,
                    message=message,
                    found_filename=found_filename,
                    lost_filename=lost_filename,
                    match_score=match_score,
                )

    def check_found_against_lost_and_registry(self, found_item: dict, matcher, base_dir: str, threshold: float = 0.65) -> list:
        """
        Proactively compares a newly logged found item against:
          1) All open 'lost' reports
          2) All registered belongings in registry_items
        Notifies owners when hybrid score >= threshold.
        """
        alerts = []
        # 1. Open lost reports
        for item in matcher.metadata:
            if item.get("status") != "lost":
                continue
            score = matcher.score_pair(found_item, item, base_dir=base_dir)
            if score >= threshold:
                owner_email = item.get("reported_by")
                pct = int(round(score * 100))
                title = f"Possible Match Found ({pct}%)"
                msg = (
                    f"A newly found item near '{found_item.get('location')}' "
                    f"({found_item.get('description') or found_item.get('category')}) "
                    f"matched your lost report '{item.get('description') or item.get('filename')}' with {pct}% confidence."
                )
                self.notify_user(
                    user_email=owner_email,
                    title=title,
                    message=msg,
                    found_filename=found_item.get("filename"),
                    lost_filename=item.get("filename"),
                    match_score=score,
                    chat_id=item.get("telegram_chat_id"),
                )
                alerts.append({"type": "lost_report", "owner": owner_email, "score": score, "lost_filename": item.get("filename")})

        # 2. Registered belongings (preventive registry)
        for reg in self.db.get_registry_items():
            reg_as_item = {
                "filename": reg.get("filename") or "",
                "description": f"{reg.get('item_name', '')} {reg.get('notes', '')}".strip(),
                "category": reg.get("category", ""),
                "location": "",
                "timestamp": reg.get("created_at"),
                "vlm_tags": reg.get("vlm_tags"),
            }
            score = matcher.score_pair(found_item, reg_as_item, base_dir=base_dir)
            if score >= threshold:
                pct = int(round(score * 100))
                title = f"Registered Item Match ({pct}%)"
                msg = (
                    f"Your registered item '{reg.get('item_name')}' may have been found near "
                    f"'{found_item.get('location')}' ({pct}% match). Check the Lost & Found portal!"
                )
                self.notify_user(
                    user_email=reg.get("owner_email"),
                    title=title,
                    message=msg,
                    found_filename=found_item.get("filename"),
                    match_score=score,
                    chat_id=reg.get("telegram_chat_id"),
                )
                alerts.append({"type": "registry_item", "owner": reg.get("owner_email"), "score": score, "qr_token": reg.get("qr_token")})

        return alerts

    def check_lost_against_found(self, lost_item: dict, matcher, base_dir: str, threshold: float = 0.60) -> list:
        """
        Immediately checks a newly filed lost report against all active found items.
        """
        matches = []
        for item in matcher.metadata:
            if item.get("status", "held") in ("claimed", "lost", "resolved"):
                continue
            score = matcher.score_pair(lost_item, item, base_dir=base_dir)
            if score >= threshold:
                matches.append({
                    "filename": item.get("filename"),
                    "description": item.get("description"),
                    "location": item.get("location"),
                    "category": item.get("category"),
                    "similarity": score,
                })
        matches.sort(key=lambda x: x["similarity"], reverse=True)
        top_matches = matches[:3]

        if top_matches and lost_item.get("reported_by") and lost_item.get("reported_by") != "anonymous":
            best = top_matches[0]
            pct = int(round(best["similarity"] * 100))
            self.notify_user(
                user_email=lost_item.get("reported_by"),
                title=f"Immediate Match Found ({pct}%)",
                message=(
                    f"We checked existing found items for your lost '{lost_item.get('description') or lost_item.get('category')}' "
                    f"and found a {pct}% match at '{best.get('location')}'."
                ),
                found_filename=best.get("filename"),
                lost_filename=lost_item.get("filename"),
                match_score=best.get("similarity"),
                chat_id=lost_item.get("telegram_chat_id"),
            )
        return top_matches
