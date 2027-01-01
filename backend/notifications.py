import os
import html
import hashlib
import json
import time
import asyncio
import smtplib
from concurrent.futures import ThreadPoolExecutor
from email.message import EmailMessage
import re
import httpx

import places


SAME_ITEM_SCORE = 0.75  # of 1; on dataset/ this finds 2 of 3 photo pairs of one item, and under 1% of others
SAME_ITEM_DAYS = 7
EMAIL_RETRY_AFTER = (3, 15)  # seconds
SAME_KIND = ("", "others")  # categories that say nothing about an item
NOT_CONNECTED = (httpx.ConnectError, httpx.ConnectTimeout, ConnectionRefusedError, smtplib.SMTPConnectError)
MAYBE_SENT = (httpx.ReadTimeout, httpx.ReadError, httpx.RemoteProtocolError)


def fits_watch(watch: dict, item: dict) -> bool:
    """Whether a found item is what somebody asked to hear about. It goes by what every student can read
    about the item, never by the AI's notes: those are the answers to the ownership questions."""
    if watch["place_id"] and watch["place_id"] != places.place_of(item.get("location")):
        return False
    words = [_root(w) for w in _words(watch["what"])]
    said = [_root(w) for w in _words(f"{item.get('category') or ''} {item.get('description') or ''}")]
    return not words or any(said[i:i + len(words)] == words for i in range(len(said)))


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _root(word: str) -> str:
    """Bottles and bottle, keys and key are the same thing."""
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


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
        self.smtp_pass = "".join(os.environ.get("SMTP_PASS", "").split())  # Google shows it in groups of four
        # Hugging Face blocks the mail ports, so there Gmail is reached through our website
        website = os.environ.get("PUBLIC_FRONTEND_URL", "https://campus-lost-found-rose-ten.vercel.app").strip().rstrip("/")
        self.email_relay_url = os.environ.get("EMAIL_RELAY_URL", "").strip() or (f"{website}/api/email" if os.environ.get("SPACE_ID") else "")
        self._email_client = httpx.Client(timeout=httpx.Timeout(30.0, connect=8.0))
        self._said_no_email = False
        self.telegram = None  # the bot sets itself here
        self.push = None  # main.py sets it (push.py)
        # Email and Telegram can take many seconds, so nobody waits for them, nor one for the other
        self.run_later = ThreadPoolExecutor(4, thread_name_prefix="notify").submit
        self.email_later = ThreadPoolExecutor(3, thread_name_prefix="email").submit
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

    def email_setup(self) -> str:
        """For the log when the server starts: how emails go out, or what is missing. No secrets."""
        missing = " and ".join(name for name, value in (("SMTP_USER", self.smtp_user), ("SMTP_PASS", self.smtp_pass)) if not value)
        if not missing:
            return f"EMAIL: set up, sending with Gmail{' through the website' if self.email_relay_url else ''}"
        if self.resend_key:
            return f"EMAIL: {missing} not set, sending with Resend only"
        return f"EMAIL: {missing} not set, so no emails are sent"

    def send_email(self, to_email: str, subject: str, body: str) -> bool:
        """Tries each way that is set up, and tries a way again if it could not connect."""
        if not to_email or "@" not in to_email or to_email == "anonymous":
            return False
        ways = []
        if self.smtp_user and self.smtp_pass:
            ways.append(("Gmail through the website", self._email_by_relay) if self.email_relay_url else ("Gmail", self._email_by_smtp))
        if self.resend_key:
            # Resend's test address only reaches the owner of the Resend account, so Gmail goes first
            ways.insert(len(ways) if "@resend.dev" in self.resend_from else 0, ("Resend", self._email_by_resend))
        if not ways and not self._said_no_email:
            self._said_no_email = True
            print("EMAIL: not set up, so alerts are only sent in the app and on Telegram")
        for name, way in ways:
            for pause in (*EMAIL_RETRY_AFTER, None):
                started = time.monotonic()
                try:
                    problem, again = way(to_email, subject, body)
                except Exception as e:
                    problem, again = type(e).__name__, isinstance(e, NOT_CONNECTED)
                    if isinstance(e, MAYBE_SENT):
                        print(f"EMAIL: {name}: no answer ({problem}). It may have been sent, so it is not sent again")
                        return False
                took = f"{time.monotonic() - started:.1f}s"
                if not problem:
                    print(f"EMAIL: sent with {name} in {took}")
                    return True
                print(f"EMAIL: {name} failed after {took}: {problem}")
                if again is None:
                    return False
                if not again or pause is None:
                    break
                time.sleep(pause)
        return False

    # Each way returns (problem, again): no problem if it was sent, else whether trying again may
    # help, or None if it may have been sent already.
    def _email_by_resend(self, to_email, subject, body):
        resp = self._email_client.post(
            "https://api.resend.com/emails",
            headers={"Authorization": f"Bearer {self.resend_key}"},
            json={"from": self.resend_from, "to": [to_email], "subject": subject, "text": body},
        )
        ok = 200 <= resp.status_code < 300
        return ("" if ok else f"{resp.status_code} {resp.text[:150]}"), resp.status_code == 429

    def _email_by_relay(self, to_email, subject, body):
        """Through our website (frontend/api/email.js). The password is not sent, only a key made from it."""
        key = hashlib.sha256(f"email:{self.smtp_pass}".encode()).hexdigest()
        resp = self._email_client.post(self.email_relay_url, json={"to": to_email, "subject": subject, "text": body}, headers={"X-Relay-Key": key})
        if "x-email-relay" not in resp.headers:
            return f"no email sender found on the website (it answered {resp.status_code})", False
        again = {502: True, 424: None}.get(resp.status_code, False)
        return ("" if resp.status_code == 200 else resp.json()["detail"]), again

    def _email_by_smtp(self, to_email, subject, body):
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = f"404 Found <{self.smtp_user}>"
        msg["To"] = to_email
        msg.set_content(body)
        with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=10) as server:
            server.starttls()
            server.login(self.smtp_user, self.smtp_pass)
            server.send_message(msg)
        return "", False

    def send_telegram(self, chat_id: str, text: str) -> bool:
        if not self.telegram or not chat_id:
            return False
        return self.telegram._tg_api("sendMessage", {"chat_id": str(chat_id), "text": text, "parse_mode": "HTML"})

    def notify_user(self, user_email: str, title: str, message: str, found_filename=None, lost_filename=None, match_score=None, way=None):
        """Sends in-app notification and dispatches Email / Telegram if configured. `way` is a link to the walk there,
        for where the website's own button is not at hand."""
        self._notify_in_app(user_email, title, message, found_filename, lost_filename, match_score)
        if user_email and user_email != "anonymous":
            self.email_later(self._deliver_email, user_email, title, f"{message}\n\nThe way there: {way}" if way else message)
        self.run_later(self._deliver_telegram, user_email, title, message, found_filename, lost_filename, match_score, way)

    def notify_new_message(self, user_email: str, message: str):
        """In the app only, and not again while the last one like it is unread."""
        for n in self.db.get_notifications(user_email):
            if n["title"] == "New message" and n["message"] == message and not n["is_read"]:
                return
        self._notify_in_app(user_email, "New message", message)

    def _notify_in_app(self, user_email, title, message, found_filename=None, lost_filename=None, match_score=None):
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
            if self.push:
                self.run_later(self.push.send, user_email, title, message)

    def _deliver_email(self, user_email, title, message):
        try:
            self.send_email(user_email, f"[404 Found] {title}", message)
        except Exception as e:
            print(f"EMAIL: {type(e).__name__}")

    def _deliver_telegram(self, user_email, title, message, found_filename, lost_filename, match_score, way=None):
        # Only the chat this account has connected itself; it may have changed since the report
        tg_chat = self.db.get_chat_id_by_email(user_email) if user_email else None
        link = f'\n\n<a href="{html.escape(way)}">Show the way</a>' if way else ""
        if tg_chat and self.send_telegram(tg_chat, f"<b>{html.escape(title)}</b>\n{html.escape(message)}{link}"):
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

    def find_same_item(self, matcher, img_path: str, category: str, base_dir: str) -> dict | None:
        """An item handed in during the last week that looks like the one in this photo."""
        now = int(time.time())
        found = matcher.hybrid_search(img_path=img_path, category=category, top_k=20, candidate_k=60, base_dir=base_dir)
        alike = [
            i for i in found
            if i.get("raw_score", 0) >= SAME_ITEM_SCORE and now - (i.get("timestamp") or 0) <= SAME_ITEM_DAYS * 86400
        ]
        best = max(alike, key=lambda i: i["raw_score"], default=None)
        return best and next((i for i in matcher.metadata if i["filename"] == best["filename"]), None)

    def check_found_against_lost_and_registry(self, found_item: dict, matcher, base_dir: str, threshold: float = 0.65) -> list:
        """
        Proactively compares a newly logged found item against:
          1) All open 'lost' reports
          2) All registered belongings in registry_items
        Notifies owners when hybrid score >= threshold. Then tells those who only asked to hear about such items.
        """
        alerts = []
        place, finder = places.place_of(found_item.get("location")), (found_item.get("reported_by") or "").strip().lower()
        # 1. Open lost reports
        for item in matcher.metadata:
            if item.get("status") != "lost":
                continue
            was_there, owner_email = places.was_at(item, place), item.get("reported_by")
            # Every place the person went to counts as much as the first one
            score = matcher.score_pair(found_item, {**item, "location": found_item["location"], "spot": None} if was_there else item, base_dir=base_dir)
            kind = (item.get("category") or "").strip().lower()
            same_kind = kind not in SAME_KIND and kind == (found_item.get("category") or "").strip().lower()
            if score < threshold and was_there and same_kind and (owner_email or "").strip().lower() != finder:
                self.notify_user(
                    user_email=owner_email,
                    title="Possible match where you went",
                    message=f"'{found_item.get('description') or found_item.get('category')}' was found at {places.PLACE_BY_ID[place]['name']}, one of the places "
                            f"in your report '{item.get('description') or item.get('category')}'. Is it yours?",
                    found_filename=found_item.get("filename"),
                    lost_filename=item.get("filename"),
                    match_score=score,
                )
                alerts.append({"type": "lost_report", "owner": owner_email, "score": score, "lost_filename": item.get("filename")})
            if score >= threshold:
                title = "Possible Match Found"
                msg = (
                    f"A newly found item near '{found_item.get('location')}' "
                    f"({found_item.get('description') or found_item.get('category')}) "
                    f"looks like a potential match for your lost report '{item.get('description') or item.get('category') or 'an item'}'."
                )
                self.notify_user(
                    user_email=owner_email,
                    title=title,
                    message=msg,
                    found_filename=found_item.get("filename"),
                    lost_filename=item.get("filename"),
                    match_score=score,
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
                )
                alerts.append({"type": "registry_item", "owner": reg.get("owner_email"), "score": score, "qr_token": reg.get("qr_token")})

        told = {(a["owner"] or "").strip().lower() for a in alerts} | {finder}
        for watch in self.db.get_watches():
            email = watch["user_email"].strip().lower()
            if email in told or not fits_watch(watch, found_item):
                continue
            told.add(email)
            self.notify_user(
                user_email=watch["user_email"],
                title="Found: something you asked about",
                message=f"'{found_item.get('description') or found_item.get('category') or 'An item'}' was found at {found_item.get('location')}. If it is yours, you can claim it.",
                found_filename=found_item.get("filename"),
            )
        return alerts

    def check_lost_against_found(self, lost_item: dict, matcher, base_dir: str, threshold: float = 0.60) -> list:
        """
        Immediately checks a newly filed lost report against all active found items.
        """
        matches = []
        for item in matcher.metadata:
            if item.get("status", "held") in ("claimed", "lost", "resolved"):
                continue
            was_there = places.was_at(lost_item, places.place_of(item.get("location")))
            score = matcher.score_pair({**lost_item, "location": item["location"], "spot": None} if was_there else lost_item, item, base_dir=base_dir)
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
            )
        return top_matches
