import os
import asyncio
import html
import hashlib
import json
import time
import shutil
import threading
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import httpx

import claims
import places


# Telegram waits about a minute for our answer to a webhook call, so a reply that is ready by
# then goes back in that answer. Later ones need a connection of our own.
INLINE_REPLY_SECONDS = 45
SECURE_RETRY_SECONDS = 30

NOT_CONNECTED = (
    "<b>Connect your campus account first</b>\n\n"
    "1. Sign in to 404 Found on the website.\n"
    "2. Open <b>Profile</b> and tap <b>Connect Telegram</b>.\n"
    "3. Tap the link there, or send me <code>/link YOUR-CODE</code>."
)
PHOTO_FAILED = "I couldn't get that photo from Telegram. Please use the website for this one, or try again later."
NO_KEYBOARD = {"remove_keyboard": True}

MAIN_KEYBOARD = {
    "keyboard": [
        [{"text": "📷 Report Found"}, {"text": "❓ Report Lost"}],
        [{"text": "🔍 Search Item"}, {"text": "❌ Cancel"}],
    ],
    "resize_keyboard": True,
    "one_time_keyboard": False,
}

START_INLINE = {
    "inline_keyboard": [
        [
            {"text": "📷 Report Found", "callback_data": "cmd:found"},
            {"text": "❓ Report Lost", "callback_data": "cmd:lost"},
        ],
        [
            {"text": "🔍 Search Item", "callback_data": "cmd:search"},
        ],
    ]
}

CATEGORY_INLINE = {
    "inline_keyboard": [
        [
            {"text": "💻 Electronics", "callback_data": "val:Electronics"},
            {"text": "🧴 Bottles", "callback_data": "val:Bottles"},
            {"text": "🪪 ID Cards", "callback_data": "val:ID Cards"},
        ],
        [
            {"text": "🎒 Bags", "callback_data": "val:Bags"},
            {"text": "📚 Books", "callback_data": "val:Books"},
            {"text": "🕶 Accessories", "callback_data": "val:Accessories"},
        ],
        [
            {"text": "📦 Others", "callback_data": "val:Others"},
            {"text": "⏭ Skip", "callback_data": "val:skip"},
        ],
    ]
}

SKIP_INLINE = {
    "inline_keyboard": [[{"text": "⏭ Skip this step", "callback_data": "val:skip"}]]
}

# Common places, two in a row. Typing one works too, with a room or floor
PLACE_BUTTONS = [
    {"text": places.PLACE_BY_ID[p]["name"], "callback_data": f"val:{places.PLACE_BY_ID[p]['name']}"}
    for p in ("library", "lecture-hall-complex", "old-academic-block", "rd-block", "student-centre", "sports-block",
              "girls-hostel", "old-boys-hostel", "new-boys-hostel", "football-ground")
]
PLACE_ROWS = [PLACE_BUTTONS[i:i + 2] for i in range(0, len(PLACE_BUTTONS), 2)]
PLACE_INLINE = {"inline_keyboard": PLACE_ROWS}
PLACE_OR_SKIP_INLINE = {"inline_keyboard": PLACE_ROWS + SKIP_INLINE["inline_keyboard"]}

SAME_INLINE = {
    "inline_keyboard": [[
        {"text": "Yes, same item", "callback_data": "val:same"},
        {"text": "No, different", "callback_data": "val:different"},
    ]]
}


class TelegramBotHandler:
    """
    Interactive Telegram Bot webhook handler with clickable buttons:
      - Friendly reply keyboard + inline buttons for categories, skip, and claim verification
      - Full parity with website ReportForm & SearchBar
    """

    def __init__(self, db, matcher, vlm, privacy, notifier, base_dir, persist=None):
        self.db = db
        self.matcher = matcher
        self.vlm = vlm
        self.privacy = privacy
        self.notifier = notifier
        notifier.telegram = self
        self.base_dir = base_dir
        self._persist = persist or (lambda: None)
        self._bot_username = os.environ.get("TELEGRAM_BOT_USERNAME", "").strip().lstrip("@")
        self.token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        # Sent by Telegram with every webhook call, so nobody else can pose as Telegram
        self.webhook_secret = hashlib.sha256(f"webhook:{self.token}".encode()).hexdigest() if self.token else ""
        # Where to send requests if this host cannot reach Telegram: frontend/api/telegram.js
        self.relay_url = os.environ.get("TELEGRAM_RELAY_URL", "").strip()
        self._updates = OrderedDict()  # update_id -> the task that handles it
        self._sent_separately = set()
        self._workers = ThreadPoolExecutor(8, thread_name_prefix="tg")
        self._side_jobs = ThreadPoolExecutor(3, thread_name_prefix="tg-side")
        self._saver = ThreadPoolExecutor(1, thread_name_prefix="tg-save")
        self._http = None
        self.webhook_secured = False
        self.last_error = ""
        self._unsaved = threading.Event()

    def _clients(self) -> list:
        """Two kept-open clients: the normal one, and one that only uses IPv4, because connections
        from some hosts to Telegram hang on IPv6. The one that worked last is tried first."""
        if self._http is None:
            limits = httpx.Timeout(15.0, connect=5.0)
            self._http = [
                httpx.Client(timeout=limits),
                httpx.Client(timeout=limits, transport=httpx.HTTPTransport(local_address="0.0.0.0")),
            ]
        return self._http

    def _request(self, path: str, payload: dict = None, tries: int = 4):
        """Calls Telegram. Retries when it could not connect or Telegram is busy, but not after a
        lost answer, because the message may have been delivered. Returns None if it failed."""
        what = path.rsplit("/", 1)[-1]
        clients = self._clients()
        for n in range(tries):
            client = clients[n % 2]
            try:
                if self.relay_url:
                    resp = self._ask_relay(client, path, payload)
                    if "x-telegram-relay" not in resp.headers:
                        self.last_error = f"{what}: no relay found at TELEGRAM_RELAY_URL (it answered {resp.status_code})"
                        break
                else:
                    url = f"https://api.telegram.org/{path}"
                    resp = client.get(url) if payload is None else client.post(url, json=payload)
            except (httpx.ConnectError, httpx.ConnectTimeout) as e:
                self.last_error = f"{what}: {type(e).__name__}"
            except httpx.HTTPError as e:
                self.last_error = f"{what}: {type(e).__name__}"
                break
            else:
                if resp.status_code != 429 and resp.status_code < 500:
                    if n % 2:
                        self._http = clients[::-1]
                    return resp
                self.last_error = f"{what}: Telegram answered {resp.status_code}"
            if n + 1 < tries:
                time.sleep(min(n, 2))
        print(f"TELEGRAM: {self.last_error}")
        return None

    def _ask_relay(self, client, path: str, payload: dict = None):
        """The same request through our website. The token is not sent, only a key made from it."""
        api, files = f"bot{self.token}/", f"file/bot{self.token}/"
        body = {"file": path[len(files):]} if path.startswith(files) else {"method": path[len(api):], "payload": payload}
        key = hashlib.sha256(f"relay:{self.token}".encode()).hexdigest()
        return client.post(self.relay_url, json=body, headers={"X-Relay-Key": key})

    def _tg_api(self, method: str, payload: dict, tries: int = 4) -> bool:
        if not self.token:
            return False
        resp = self._request(f"bot{self.token}/{method}", payload, tries)
        if resp is not None and resp.status_code != 200:
            self.last_error = f"{method}: {resp.status_code} {resp.text[:150]}"
            print(f"TELEGRAM: {self.last_error}")
        return resp is not None and resp.status_code == 200

    def bot_username(self) -> str:
        """The bot's @name, for the t.me link. Asked from Telegram once unless TELEGRAM_BOT_USERNAME is set."""
        if not self._bot_username and self.token:
            try:
                resp = self._request(f"bot{self.token}/getMe", tries=2)
                self._bot_username = (resp.json().get("result") or {}).get("username") or "" if resp else ""
            except Exception as e:
                print(f"TELEGRAM: could not read the bot name: {type(e).__name__}")
        return self._bot_username

    def secure_webhook(self) -> bool:
        """Registers the current webhook address again, this time with our secret. The webhook
        refuses calls without it."""
        resp = self._request(f"bot{self.token}/getWebhookInfo")
        url = (resp.json().get("result") or {}).get("url") or "" if resp is not None and resp.status_code == 200 else ""
        if resp is not None and not url:
            self.last_error = "No webhook address is registered with Telegram, or the bot token is wrong"
        self.webhook_secured = bool(url) and self._tg_api("setWebhook", {"url": url, "secret_token": self.webhook_secret})
        return self.webhook_secured

    async def keep_securing_webhook(self):
        """Until this succeeds the bot has to refuse every message, so it keeps trying."""
        wait = SECURE_RETRY_SECONDS
        while self.token and not self.webhook_secured:
            try:
                if await asyncio.to_thread(self.secure_webhook):
                    print("TELEGRAM: webhook secured")
                    return
            except Exception as e:
                self.last_error = f"setWebhook: {type(e).__name__}"
            print(f"TELEGRAM: webhook NOT secured ({self.last_error}), so bot messages are refused. Trying again in {wait}s. "
                  "If this server cannot reach Telegram, run register_telegram_webhook.py once on another computer.")
            await asyncio.sleep(wait)
            wait = min(wait * 2, 600)

    async def answer_update(self, update: dict) -> dict:
        """Handles an update and returns the reply, for the webhook to give as its answer. That
        needs no connection from here to Telegram, which is slow or blocked on some hosts."""
        if not self.webhook_secured:
            # Only Telegram knows the secret, so it was registered, maybe from another computer
            self.webhook_secured = True
            print("TELEGRAM: webhook secured (Telegram sent the right secret)")
        uid = update.get("update_id")
        # Telegram repeats an update it got no answer to: wait for the same work, don't redo it
        task = self._updates.get(uid) if uid is not None else None
        if task is None:
            loop = asyncio.get_running_loop()
            task = asyncio.ensure_future(loop.run_in_executor(self._workers, self.process_update, update))
            if uid is not None:
                self._updates[uid] = task
                while len(self._updates) > 500:
                    self._sent_separately.discard(self._updates.popitem(last=False)[0])
        if uid in self._sent_separately:
            return {"ok": True}
        done, _ = await asyncio.wait({task}, timeout=INLINE_REPLY_SECONDS)
        if done:
            return task.result() or {"ok": True}
        if uid not in self._sent_separately:
            self._sent_separately.add(uid)
            task.add_done_callback(lambda t: self._workers.submit(self._send_reply, t.result()))
        return {"ok": True}

    def _send_reply(self, reply: dict | None):
        if not reply:
            return
        body = {k: v for k, v in reply.items() if k != "method"}
        if not self._tg_api("sendMessage", body) and "400" in self.last_error:
            # Malformed formatting: send it as plain text
            body.pop("parse_mode", None)
            self._tg_api("sendMessage", body)

    def process_update(self, update: dict) -> dict | None:
        """Does the work for one update and returns the sendMessage reply, if there is one."""
        callback = update.get("callback_query")
        message = (callback or {}).get("message") or update.get("message") or update.get("edited_message") or {}
        chat_id = str((message.get("chat") or {}).get("id") or "")

        # Cosmetic (typing dots, button spinner), so the reply never waits for these
        if callback and callback.get("id"):
            self._side_jobs.submit(self._tg_api, "answerCallbackQuery", {"callback_query_id": callback["id"]}, 1)
        elif chat_id:
            self._side_jobs.submit(self._tg_api, "sendChatAction", {"chat_id": chat_id, "action": "typing"}, 1)

        try:
            reply = self.handle_update(update)
        except Exception as e:
            print(f"TG_HANDLE_EXC: {e}")
            import traceback
            traceback.print_exc()
            reply = self._reply(
                chat_id, "Something went wrong while processing that. Please try again or tap ❌ Cancel."
            ) if chat_id else None
        if self._unsaved.is_set():
            self._unsaved.clear()
            self._saver.submit(self._persist)
        return reply if reply and reply.get("method") else None

    def _reply(self, chat_id: str, text: str, inline_markup: dict = None) -> dict:
        payload = {
            "method": "sendMessage",
            "chat_id": chat_id,
            "text": text,
            "parse_mode": "HTML",
            "reply_markup": inline_markup if inline_markup is not None else MAIN_KEYBOARD,
        }
        return payload

    def _download_telegram_file(self, file_id: str, dest_path: str) -> bool:
        if not self.token:
            return False
        try:
            os.makedirs(os.path.dirname(dest_path), exist_ok=True)
            resp = self._request(f"bot{self.token}/getFile", {"file_id": file_id})
            if resp is None or resp.status_code != 200:
                if resp is not None:
                    print(f"TELEGRAM: getFile: {resp.status_code} {resp.text[:150]}")
                return False
            image = self._request(f"file/bot{self.token}/{resp.json()['result']['file_path']}")
            if image is None or image.status_code != 200:
                return False
            with open(dest_path, "wb") as f:
                f.write(image.content)
            return True
        except Exception as e:
            print(f"TG_DOWNLOAD_ERR: {e}")
            return False

    def _connected_user(self, chat_id: str) -> dict | None:
        """The campus account this chat was connected to from the website, if it still exists."""
        link = self.db.get_telegram_user(chat_id)
        if not link or not link.get("verified_at"):
            return None
        return self.db.get_user_by_email(link["user_email"])

    def handle_update(self, update: dict) -> dict:
        # Handle inline button clicks (callback_query)
        callback = update.get("callback_query")
        if callback:
            chat = callback["message"]["chat"]
            cb_data = callback.get("data", "")
            if cb_data.startswith("cmd:"):
                text = "/" + cb_data.split(":", 1)[1]
            elif cb_data.startswith("val:"):
                text = cb_data.split(":", 1)[1]
            elif cb_data.startswith("verify:"):
                text = "/verify " + cb_data.split(":", 1)[1]
            else:
                text = cb_data
            photo_id = None
        else:
            message = update.get("message") or update.get("edited_message")
            if not message:
                return {"ok": True, "ignored": True}
            chat = message["chat"]
            text = (message.get("text") or message.get("caption") or "").strip()
            photo_id = message["photo"][-1]["file_id"] if message.get("photo") else None

        chat_id = str(chat["id"])

        # In a group everyone would act as, and read the alerts of, whoever connected it
        if chat.get("type") != "private":
            return self._reply(chat_id, "Please message me in a private chat.", inline_markup=NO_KEYBOARD)

        # Map friendly button labels to commands
        button_map = {
            "📷 Report Found": "/found",
            "❓ Report Lost": "/lost",
            "🔍 Search Item": "/search",
            "❌ Cancel": "/cancel",
        }
        if text in button_map:
            text = button_map[text]

        # /start CODE comes from the t.me link, /link CODE is typed by hand
        command, _, arg = text.partition(" ")
        if command in ("/start", "/link") and arg.strip():
            email = self.db.connect_telegram(chat_id, arg)
            if not email:
                return self._reply(
                    chat_id,
                    "That code is wrong, already used or expired. Get a new one from your Profile page on the website.",
                    inline_markup=NO_KEYBOARD,
                )
            self._unsaved.set()
            return self._reply(
                chat_id,
                f"Connected to <b>{html.escape(email)}</b>. Match alerts will arrive here.\n"
                "Not your account? Send /unlink.",
                inline_markup=START_INLINE,
            )

        user = self._connected_user(chat_id)
        if not user:
            return self._reply(chat_id, NOT_CONNECTED, inline_markup=NO_KEYBOARD)
        linked_email = user["email"]
        try:
            state = json.loads(self.db.get_telegram_user(chat_id)["state_json"] or "{}")
        except ValueError:
            state = {}

        if command == "/unlink":
            self.db.unlink_telegram_email(linked_email)
            self._unsaved.set()
            return self._reply(chat_id, "Disconnected. You won't get alerts here any more.", inline_markup=NO_KEYBOARD)

        if text.startswith("/cancel"):
            self.db.set_telegram_state(chat_id, {})
            return self._reply(chat_id, "Cancelled. Tap a button below anytime!", inline_markup=MAIN_KEYBOARD)

        if command in ("/start", "/link"):
            self.db.set_telegram_state(chat_id, {})
            return self._reply(
                chat_id,
                f"<b>Welcome to 404 Found Bot!</b>\n\nYou are connected as <b>{html.escape(linked_email)}</b>. "
                "Tap a button below to get started. Send /unlink to disconnect.",
                inline_markup=START_INLINE,
            )

        if text.startswith("/found"):
            self.db.set_telegram_state(chat_id, {"mode": "found", "step": "photo", "data": {}})
            return self._reply(
                chat_id,
                "<b>Report a Found Item (Step 1/5)</b>\n"
                "Please send a <b>photo</b> of the item.\n"
                "<i>(Faces &amp; ID numbers are blurred automatically before storage.)</i>",
            )

        if text.startswith("/lost"):
            arg = text[len("/lost"):].strip()
            if arg:
                self.db.set_telegram_state(chat_id, {
                    "mode": "lost", "step": "category",
                    "data": {"description": arg, "save_path": None}
                })
                return self._reply(
                    chat_id,
                    f"<b>Report a Lost Item (Step 3/5)</b>\nDescription: <i>{html.escape(arg)}</i>\n\nSelect a <b>Category</b>:",
                    inline_markup=CATEGORY_INLINE,
                )
            self.db.set_telegram_state(chat_id, {"mode": "lost", "step": "photo", "data": {}})
            return self._reply(
                chat_id,
                "<b>Report a Lost Item (Step 1/5)</b>\nSend a <b>photo</b> of your lost item (optional):",
                inline_markup=SKIP_INLINE,
            )

        if text.startswith("/search"):
            arg = text[len("/search"):].strip()
            if arg:
                self.db.set_telegram_state(chat_id, {
                    "mode": "search", "step": "location",
                    "data": {"text_query": arg, "img_path": None}
                })
                return self._reply(
                    chat_id,
                    f"<b>Search Found Items (Step 2/3)</b>\nQuery: <i>{html.escape(arg)}</i>\n\nTap or type the approximate <b>Location</b>:",
                    inline_markup=PLACE_OR_SKIP_INLINE,
                )
            self.db.set_telegram_state(chat_id, {"mode": "search", "step": "query", "data": {}})
            return self._reply(
                chat_id,
                "<b>Search Found Items (Step 1/3)</b>\n"
                "Send a <b>description</b> (e.g. <i>black leather wallet</i>) or a <b>photo</b> of the item:",
            )

        if text.startswith("/verify"):
            parts = text.split(maxsplit=1)
            if len(parts) < 2:
                return self._reply(chat_id, "Usage: <code>/verify &lt;item_filename&gt;</code>")
            fn = parts[1].strip()
            item = self.db.get_item_by_filename(fn)
            if not item:
                return self._reply(chat_id, "That item is no longer listed.", inline_markup=START_INLINE)
            blocked = claims.block_reason(self.db, item, user)
            if blocked:
                return self._reply(chat_id, f"{html.escape(blocked)}.".replace("..", "."), inline_markup=START_INLINE)
            claim_id, questions = claims.open_claim(self.db, self.vlm, item, user)
            self.db.set_telegram_state(chat_id, {
                "mode": "verifying",
                "claim_id": claim_id,
                "item_filename": fn,
                "questions": questions,
                "answers": [],
                "q_idx": 0,
            })
            return self._reply(chat_id, f"<b>Ownership Verification Started</b>\n\nQuestion 1/{len(questions)}:\n{html.escape(questions[0])}")

        mode = state.get("mode")
        if mode == "found":
            return self._handle_found_step(chat_id, linked_email, state, text, photo_id)
        if mode == "lost":
            return self._handle_lost_step(chat_id, linked_email, state, text, photo_id)
        if mode == "search":
            return self._handle_search_step(chat_id, state, text, photo_id)
        if mode == "verifying" and text:
            return self._handle_verification_answer(chat_id, user, state, text)

        if photo_id:
            if text.lower().startswith("search"):
                return self._handle_search_step(chat_id, {"mode": "search", "step": "query", "data": {}}, text[6:].strip(), photo_id)
            return self._handle_found_step(chat_id, linked_email, {"mode": "found", "step": "photo", "data": {}}, text, photo_id)

        return self._reply(chat_id, "Tap a button below to get started!", inline_markup=START_INLINE)

    # ------------------------------------------------------------------
    # Guided /found flow
    # ------------------------------------------------------------------
    def _handle_found_step(self, chat_id: str, linked_email: str, state: dict, text: str, photo_id: str):
        step = state.get("step", "photo")
        data = state.get("data", {})
        ts = int(time.time())

        if step == "photo":
            if not photo_id:
                return self._reply(chat_id, "Please send a <b>photo</b> of the found item (or tap ❌ Cancel).")
            fn = f"tg_{ts}_{uuid.uuid4().hex[:6]}.jpg"
            raw_dir = os.path.join(self.base_dir, "found_items_raw")
            found_dir = os.path.join(self.base_dir, "found_items")
            os.makedirs(raw_dir, exist_ok=True)
            os.makedirs(found_dir, exist_ok=True)
            raw_path = os.path.join(raw_dir, fn)
            save_path = os.path.join(found_dir, fn)
            if not self._download_telegram_file(photo_id, raw_path):
                return self._reply(
                    chat_id,
                    PHOTO_FAILED,
                )
            shutil.copy2(raw_path, save_path)
            blur_info = self.privacy.blur_sensitive_regions(save_path)
            tags = self.vlm.auto_tag_image(save_path)
            data["filename"] = fn
            data["save_path"] = save_path
            data["vlm_tags"] = tags
            data["privacy_blurred"] = 1 if blur_info.get("blurred") else 0
            data["timestamp"] = ts

            state.update({"step": "description", "data": data})
            self.db.set_telegram_state(chat_id, state)

            ai_summary = html.escape(str(tags.get("summary", "Found item")))
            brand = html.escape(str(tags.get("brand", "Unknown")))
            color = html.escape(str(tags.get("color", "Unknown")))
            return self._reply(
                chat_id,
                f"Photo received! AI Auto-Tag: <i>{ai_summary}</i> (Brand: {brand}, Color: {color})\n\n"
                "<b>Step 2/5:</b> Type a brief <b>Description</b>, or tap Skip to use the AI description:",
                inline_markup=SKIP_INLINE,
            )

        if step == "description":
            tags = data.get("vlm_tags", {})
            data["description"] = tags.get("summary", "Found item") if text.lower() == "skip" or not text else text
            state.update({"step": "category", "data": data})
            self.db.set_telegram_state(chat_id, state)
            sug = tags.get("suggested_category", "Others")
            return self._reply(
                chat_id,
                f"<b>Step 3/5:</b> Tap a <b>Category</b> (AI suggests: <b>{html.escape(str(sug))}</b>):",
                inline_markup=CATEGORY_INLINE,
            )

        if step == "category":
            tags = data.get("vlm_tags", {})
            data["category"] = tags.get("suggested_category", "Others") if text.lower() == "skip" or not text else text
            state.update({"step": "location", "data": data})
            self.db.set_telegram_state(chat_id, state)
            return self._reply(chat_id, "<b>Step 4/5:</b> Where did you find it? Tap a place, or type it with the room (e.g. <i>Library 2nd floor, LHC C101</i>):", inline_markup=PLACE_INLINE)

        if step in ("location", "contact"):  # "contact": a report begun when the bot still asked for it
            if step == "location":
                data["location"] = text or "Campus"
            data["contact"] = linked_email
            state.update({"step": "hidden_detail", "data": data})
            self.db.set_telegram_state(chat_id, state)
            return self._reply(
                chat_id,
                "<b>Step 5/5:</b> Enter a <b>Private Verification Detail</b> (e.g. sticker, scratch, lockscreen — never shown publicly):",
                inline_markup=SKIP_INLINE,
            )

        if step == "same_item":
            answer = text.strip().lower()
            if answer in ("same", "yes"):
                self.db.set_telegram_state(chat_id, {})
                return self._reply(
                    chat_id,
                    "Thanks! It is already on the list, so I did not add it again. If you have the item, please hand it in at the Student Centre security desk.",
                    inline_markup=START_INLINE,
                )
            if answer not in ("different", "no"):
                return self._reply(chat_id, "Is it the same item? Please tap a button:", inline_markup=SAME_INLINE)

        if step in ("hidden_detail", "same_item"):
            hidden = data["hidden"] if step == "same_item" else "" if text.lower() == "skip" else text
            save_path = data["save_path"]
            same = step == "hidden_detail" and self.notifier.find_same_item(self.matcher, save_path, data["category"], self.base_dir)
            if same:
                data["hidden"] = hidden
                state.update({"step": "same_item", "data": data})
                self.db.set_telegram_state(chat_id, state)
                when = time.strftime("%d %b", time.localtime(same.get("timestamp") or ts))
                return self._reply(
                    chat_id,
                    "<b>Is it this one?</b> Someone already reported something similar:\n"
                    f"• {html.escape(same.get('description') or same.get('category') or 'An item')}\n"
                    f"• {html.escape(same.get('location') or 'Campus')}, {when}",
                    inline_markup=SAME_INLINE,
                )
            blur_info = self.privacy.blur_sensitive_regions(save_path, category=data["category"])
            if blur_info.get("blurred"):
                data["privacy_blurred"] = 1

            with self.matcher.lock:
                self.matcher.add_found_item(save_path, data["location"], data["contact"], data["description"], data["category"])
                meta = self.matcher.metadata[-1]
                meta["status"] = "held"
                meta["timestamp"] = data["timestamp"]
                meta["reported_by"] = linked_email
                meta["vlm_tags"] = json.dumps(data.get("vlm_tags", {}))
                meta["hidden_detail"] = hidden
                meta["privacy_blurred"] = data.get("privacy_blurred", 0)
                by_staff = (self.db.get_user_by_email(linked_email) or {}).get("role") in ("guard", "admin")
                meta["not_received"] = 0 if by_staff else 1

                self.db.add_item(meta)
                self._unsaved.set()
                self.matcher.save(path=self.base_dir)
            alerts = self.notifier.check_found_against_lost_and_registry(meta, self.matcher, self.base_dir)
            self.db.set_telegram_state(chat_id, {})

            return self._reply(
                chat_id,
                "<b>Found Item Reported!</b>\n"
                f"• <b>Description:</b> {html.escape(data['description'])}\n"
                f"• <b>Category:</b> {html.escape(data['category'])}\n"
                f"• <b>Location:</b> {html.escape(data['location'])}\n"
                f"• <b>Proactive alerts sent:</b> {len(alerts)}"
                + ("" if by_staff else "\n\nPlease hand it in at the Student Centre security desk, so its owner can collect it."),
                inline_markup=START_INLINE,
            )

    # ------------------------------------------------------------------
    # Guided /lost flow
    # ------------------------------------------------------------------
    def _handle_lost_step(self, chat_id: str, linked_email: str, state: dict, text: str, photo_id: str):
        step = state.get("step", "photo")
        data = state.get("data", {})
        ts = int(time.time())

        if step == "photo":
            save_path, note = None, ""
            if photo_id:
                fn = f"tg_lost_{ts}_{uuid.uuid4().hex[:6]}.jpg"
                candidate_path = os.path.join(self.base_dir, "lost_items", fn)
                if self._download_telegram_file(photo_id, candidate_path):
                    self.privacy.blur_sensitive_regions(candidate_path)
                    save_path = candidate_path
                else:
                    note = "I couldn't get that photo from Telegram, so this report will have no photo.\n\n"
            elif text.lower() != "skip" and text:
                data["save_path"] = None
                data["description"] = text
                state.update({"step": "category", "data": data})
                self.db.set_telegram_state(chat_id, state)
                return self._reply(chat_id, "<b>Step 3/5:</b> Select a <b>Category</b>:", inline_markup=CATEGORY_INLINE)

            data["save_path"] = save_path
            state.update({"step": "description", "data": data})
            self.db.set_telegram_state(chat_id, state)
            return self._reply(chat_id, note + "<b>Step 2/5:</b> Describe what you lost (color, brand, distinct marks):")

        if step == "description":
            data["description"] = text or "Lost item"
            state.update({"step": "category", "data": data})
            self.db.set_telegram_state(chat_id, state)
            return self._reply(chat_id, "<b>Step 3/5:</b> Select a <b>Category</b>:", inline_markup=CATEGORY_INLINE)

        if step == "category":
            data["category"] = "Others" if text.lower() == "skip" or not text else text
            state.update({"step": "location", "data": data})
            self.db.set_telegram_state(chat_id, state)
            return self._reply(chat_id, "<b>Step 4/5:</b> Where did you approximately lose it? Tap a place, or type it (e.g. <i>LHC C101</i>):", inline_markup=PLACE_INLINE)

        if step == "location":
            data["location"] = text or "Campus"
            state.update({"step": "time_window", "data": data})
            self.db.set_telegram_state(chat_id, state)
            return self._reply(
                chat_id,
                "<b>Step 5/5:</b> Approximate <b>Time Window</b> (e.g. <i>Today 10am-12pm</i>):",
                inline_markup=SKIP_INLINE,
            )

        if step in ("time_window", "contact"):  # "contact": as in the found flow
            if step == "time_window":
                data["time_window"] = "" if text.lower() == "skip" else text
            save_path = data.get("save_path")
            with self.matcher.lock:
                self.matcher.add_found_item(save_path, data["location"], linked_email, data["description"], data["category"])
                meta = self.matcher.metadata[-1]
                if not save_path:
                    meta["filename"] = f"tg_lost_{ts}_{uuid.uuid4().hex[:6]}.png"
                meta["status"] = "lost"
                meta["timestamp"] = ts
                meta["reported_by"] = linked_email
                meta["time_window"] = data.get("time_window", "")

                self.db.add_item(meta)
                self._unsaved.set()
                self.matcher.save(path=self.base_dir)
            immediate = self.notifier.check_lost_against_found(meta, self.matcher, self.base_dir)
            self.db.set_telegram_state(chat_id, {})

            reply = (
                "<b>Lost Report Logged!</b>\n"
                f"• <b>Item:</b> {html.escape(data['description'])} ({html.escape(data['category'])})\n"
                f"• <b>Location:</b> {html.escape(data['location'])}\n"
            )
            markup = START_INLINE
            if immediate:
                best = immediate[0]
                reply += f"\n<b>Immediate Match Found ({int(best['similarity']*100)}%):</b>\n{html.escape(claims.item_name(best))} at {html.escape(best.get('location') or 'Campus')}"
                markup = {"inline_keyboard": [[{"text": "🛡 Claim & Verify Match", "callback_data": f"verify:{best['filename']}"}]]}
            else:
                reply += "\nWe'll alert you here as soon as a matching item is found."
            return self._reply(chat_id, reply, inline_markup=markup)

    # ------------------------------------------------------------------
    # Guided /search flow
    # ------------------------------------------------------------------
    def _handle_search_step(self, chat_id: str, state: dict, text: str, photo_id: str):
        step = state.get("step", "query")
        data = state.get("data", {})
        ts = int(time.time())

        if step == "query":
            img_path = None
            if photo_id:
                candidate = os.path.join(self.base_dir, "lost_items", f"tg_search_{ts}_{uuid.uuid4().hex[:6]}.jpg")
                if self._download_telegram_file(photo_id, candidate):
                    self.privacy.blur_sensitive_regions(candidate)
                    img_path = candidate
                elif not text:
                    return self._reply(chat_id, "I couldn't get that photo from Telegram. Please <b>describe</b> the item in words instead.")
            if not img_path and not text:
                return self._reply(chat_id, "Please send a <b>text description</b> or a <b>photo</b> to search.")
            data["img_path"] = img_path
            data["text_query"] = text
            state.update({"step": "location", "data": data})
            self.db.set_telegram_state(chat_id, state)
            return self._reply(
                chat_id,
                "<b>Step 2/3:</b> Tap or type the approximate <b>Location</b> where you lost it, or tap Skip:",
                inline_markup=PLACE_OR_SKIP_INLINE,
            )

        if step == "location":
            data["location"] = "" if text.lower() == "skip" else text
            state.update({"step": "category", "data": data})
            self.db.set_telegram_state(chat_id, state)
            return self._reply(chat_id, "<b>Step 3/3:</b> Select <b>Category</b> (or tap Skip):", inline_markup=CATEGORY_INLINE)

        if step == "category":
            data["category"] = "" if text.lower() == "skip" else text
            self.db.set_telegram_state(chat_id, {})

            candidates = self.matcher.hybrid_search(
                text_query=data.get("text_query", ""),
                img_path=data.get("img_path"),
                location=data.get("location", ""),
                category=data.get("category", ""),
                top_k=20,
                candidate_k=20,
                base_dir=self.base_dir,
            )
            found_dir = os.path.join(self.base_dir, "found_items")
            if candidates:
                candidates, _ = self.vlm.rerank_candidates(
                    query_text=data.get("text_query", ""),
                    query_img_path=data.get("img_path"),
                    candidates=candidates,
                    found_dir=found_dir,
                    top_n=5,
                )

            results = candidates[:3]
            if not results:
                return self._reply(
                    chat_id,
                    "No matching found items yet. Tap <b>Report Lost</b> below to get alerted automatically!",
                    inline_markup=START_INLINE,
                )

            lines = ["<b>Top Matches:</b>"]
            verify_buttons = []
            for r in results:
                pct = int(round(r["similarity"] * 100))
                title = claims.item_name(r)
                lines.append(f"{r['rank']}. <b>{html.escape(title)}</b> ({pct}% {r['confidence']})\n   Location: {html.escape(r.get('location') or 'Campus')}")
                verify_buttons.append([{"text": f"🛡 Claim #{r['rank']}: {title[:20]}", "callback_data": f"verify:{r['filename']}"}])

            return self._reply(chat_id, "\n".join(lines), inline_markup={"inline_keyboard": verify_buttons})

    # ------------------------------------------------------------------
    # Verification Q&A flow
    # ------------------------------------------------------------------
    def _handle_verification_answer(self, chat_id: str, user: dict, state: dict, answer_text: str):
        answers = state.get("answers", [])
        answers.append(answer_text)
        questions = state.get("questions", [])
        next_idx = len(answers)

        if next_idx < len(questions):
            state["answers"] = answers
            state["q_idx"] = next_idx
            self.db.set_telegram_state(chat_id, state)
            return self._reply(chat_id, f"Question {next_idx + 1}/{len(questions)}:\n{html.escape(questions[next_idx])}")

        self.db.set_telegram_state(chat_id, {})
        item = self.db.get_item_by_filename(state["item_filename"])
        if not item:
            return self._reply(chat_id, "That item is no longer listed.", inline_markup=START_INLINE)
        with claims.checking(self.db, item["filename"], user["email"]) as may_go_on:
            blocked = claims.block_reason(self.db, item, user) if may_go_on else claims.BEING_CHECKED
            if blocked:
                return self._reply(chat_id, f"{html.escape(blocked)}.".replace("..", "."), inline_markup=START_INLINE)
            eval_res = self.vlm.evaluate_claim(item, questions, answers)
            saved = self.db.update_claim_evaluation(
                state["claim_id"],
                answers,
                eval_res["recommendation"],
                eval_res["confidence"],
                eval_res["reasoning"],
                eval_res.get("expected_answers"),
            )
        if not saved:
            return self._reply(chat_id, "Your answers could not be saved. Please start the claim again.", inline_markup=START_INLINE)
        approved = claims.settle(self.db, self.notifier, state["claim_id"], item, user, eval_res)
        ready = claims.keep_for(self.db, self.matcher, self.db.get_claim_verification(state["claim_id"]), only_held=True) if approved else None
        if ready:  # on the website only: the reply below already says it here
            title, message = claims.approved_news(ready)
            self.db.add_notification(user["email"], "in_app", title, message, item["filename"])
            claims.ask_finder(self.db, self.notifier, ready, int(time.time()))
        self._unsaved.set()
        if ready:
            result = f"<b>AI check: Passed</b>\n{html.escape(message, quote=False)}"
            if way := claims.way_to(ready):
                result += f'\n\n<a href="{way}">Show the way</a>'
        elif approved:  # someone else was approved, or a dispute was raised, a moment ago
            result = "<b>AI check: Passed</b>\nA guard has to check who the item belongs to. Please visit the Student Centre security desk with your student ID."
        elif eval_res["recommendation"] == "reject":
            result = "<b>AI check: Not confirmed</b>\nPlease visit the Student Centre security desk with your student ID. A guard will check it with you in person."
        else:
            result = "<b>AI check: A guard will decide</b>\nA guard will review your answers. You'll get a message when it's decided."
        return self._reply(chat_id, f"<b>Answers submitted!</b>\n\n{result}", inline_markup=START_INLINE)
