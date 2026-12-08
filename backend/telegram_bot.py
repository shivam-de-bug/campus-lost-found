import os
import json
import time
import httpx


MAIN_KEYBOARD = {
    "keyboard": [
        [{"text": "/found"}, {"text": "/lost"}],
        [{"text": "/search"}, {"text": "/cancel"}],
    ],
    "resize_keyboard": True,
    "one_time_keyboard": False,
}

CATEGORIES_TEXT = "Electronics, Bottles, ID Cards, Bags, Books, Accessories, Others"


class TelegramBotHandler:
    """
    Interactive Telegram Bot webhook handler matching the website's full workflow:
      - /start : welcome + tap-button menu
      - /link <email> : link Telegram chat_id to campus email for proactive alerts
      - /found : guided step-by-step Found Item report (photo -> description -> category -> location -> contact -> hidden detail)
      - /lost  : guided step-by-step Lost Item report (optional photo -> description -> category -> location -> time window -> contact)
      - /search: guided Hybrid + VLM search (photo/text -> optional location -> optional category)
      - /verify <filename> : agentic claim verification Q&A
      - /cancel: cancel current multi-step flow
    """

    def __init__(self, db, matcher, vlm, privacy, notifier, base_dir):
        self.db = db
        self.matcher = matcher
        self.vlm = vlm
        self.privacy = privacy
        self.notifier = notifier
        self.base_dir = base_dir
        self.token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()

    def _reply(self, chat_id: str, text: str, with_keyboard: bool = True) -> dict:
        """
        Return a Telegram Webhook reply payload directly in the HTTP response body.
        """
        payload = {
            "method": "sendMessage",
            "chat_id": chat_id,
            "text": text,
            "parse_mode": "HTML",
        }
        if with_keyboard:
            payload["reply_markup"] = MAIN_KEYBOARD
        return payload

    def _download_telegram_file(self, file_id: str, dest_path: str) -> bool:
        if not self.token:
            return False
        try:
            transport = httpx.HTTPTransport(local_address="0.0.0.0", retries=1)
            with httpx.Client(timeout=20.0, transport=transport) as client:
                r = client.get(f"https://api.telegram.org/bot{self.token}/getFile", params={"file_id": file_id})
                if r.status_code != 200:
                    return False
                file_path = r.json()["result"]["file_path"]
                img_resp = client.get(f"https://api.telegram.org/file/bot{self.token}/{file_path}")
                if img_resp.status_code != 200:
                    return False
                with open(dest_path, "wb") as f:
                    f.write(img_resp.content)
                return True
        except Exception as e:
            print(f"TG_DOWNLOAD_ERR: {e}")
            return False

    def handle_update(self, update: dict) -> dict:
        message = update.get("message") or update.get("edited_message")
        if not message:
            return {"ok": True, "ignored": True}

        chat_id = str(message["chat"]["id"])
        text = (message.get("text") or message.get("caption") or "").strip()
        photo_id = message["photo"][-1]["file_id"] if message.get("photo") else None

        tg_user = self.db.get_telegram_user(chat_id)
        linked_email = tg_user["user_email"] if tg_user and tg_user.get("user_email") else "telegram_user"
        state = {}
        if tg_user and tg_user.get("state_json"):
            try:
                state = json.loads(tg_user["state_json"])
            except Exception:
                state = {}

        # Global commands override any active flow
        if text.startswith("/cancel"):
            self.db.upsert_telegram_user(chat_id, state_dict={})
            return self._reply(chat_id, "Cancelled. Tap /found, /lost, or /search anytime.")

        if text.startswith("/start"):
            self.db.upsert_telegram_user(chat_id, state_dict={})
            return self._reply(
                chat_id,
                "<b>Welcome to 404 Found Bot!</b>\n\n"
                "Choose an action below or type a command:\n"
                "• /found — Guided Found Item report (photo, description, category, location, contact, hidden detail)\n"
                "• /lost — Guided Lost Item report (optional photo, description, category, location, time, contact)\n"
                "• /search — Search found items by photo or text\n"
                "• <code>/link your@iiitd.ac.in</code> — Link account for match alerts\n"
                "• <code>/verify &lt;filename&gt;</code> — Start AI ownership verification\n"
                "• /cancel — Cancel current step",
            )

        if text.startswith("/link"):
            parts = text.split(maxsplit=1)
            if len(parts) < 2 or "@" not in parts[1]:
                return self._reply(chat_id, "Usage: <code>/link name@iiitd.ac.in</code>")
            email = parts[1].strip().lower()
            self.db.upsert_telegram_user(chat_id, user_email=email, state_dict={})
            return self._reply(chat_id, f"Linked this chat to <b>{email}</b>. You will now receive proactive match alerts here!")

        if text.startswith("/found"):
            self.db.upsert_telegram_user(chat_id, state_dict={"mode": "found", "step": "photo", "data": {}})
            return self._reply(
                chat_id,
                "<b>Report a Found Item (Step 1/6)</b>\n"
                "Please send a <b>photo</b> of the item.\n"
                "<i>(Faces &amp; ID numbers will be blurred automatically before storage.)</i>",
            )

        if text.startswith("/lost"):
            arg = text[len("/lost"):].strip()
            if arg:
                self.db.upsert_telegram_user(chat_id, state_dict={
                    "mode": "lost", "step": "category",
                    "data": {"description": arg, "filename": None}
                })
                return self._reply(
                    chat_id,
                    f"<b>Report a Lost Item (Step 3/6)</b>\nDescription: <i>{arg}</i>\n\n"
                    f"Enter <b>Category</b> ({CATEGORIES_TEXT}) or type <code>skip</code>:",
                )
            self.db.upsert_telegram_user(chat_id, state_dict={"mode": "lost", "step": "photo", "data": {}})
            return self._reply(
                chat_id,
                "<b>Report a Lost Item (Step 1/6)</b>\n"
                "Send a <b>photo</b> of your lost item (optional), or type <code>skip</code>:",
            )

        if text.startswith("/search"):
            arg = text[len("/search"):].strip()
            if arg:
                self.db.upsert_telegram_user(chat_id, state_dict={
                    "mode": "search", "step": "location",
                    "data": {"text_query": arg, "img_path": None}
                })
                return self._reply(
                    chat_id,
                    f"<b>Search Found Items (Step 2/3)</b>\nQuery: <i>{arg}</i>\n\n"
                    "Enter approximate <b>Location</b> (e.g. Library, LHC) or type <code>skip</code>:",
                )
            self.db.upsert_telegram_user(chat_id, state_dict={"mode": "search", "step": "query", "data": {}})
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
                return self._reply(chat_id, f"Item <code>{fn}</code> not found.")
            questions = self.vlm.generate_verification_questions(item)
            claim_id = self.db.create_claim_verification({
                "item_filename": fn,
                "claimant_email": linked_email,
                "claimant_name": linked_email,
                "questions": questions,
            })
            self.db.upsert_telegram_user(chat_id, state_dict={
                "mode": "verifying",
                "claim_id": claim_id,
                "item_filename": fn,
                "questions": questions,
                "answers": [],
                "q_idx": 0,
            })
            return self._reply(chat_id, f"<b>Ownership Verification Started</b>\n\nQuestion 1/{len(questions)}:\n{questions[0]}")

        # Continue active multi-step flows
        mode = state.get("mode")
        if mode == "found":
            return self._handle_found_step(chat_id, linked_email, state, text, photo_id)
        if mode == "lost":
            return self._handle_lost_step(chat_id, linked_email, state, text, photo_id)
        if mode == "search":
            return self._handle_search_step(chat_id, state, text, photo_id)
        if mode == "verifying" and text:
            return self._handle_verification_answer(chat_id, state, text)

        # Fallback if user sends a photo directly without starting /found or /search
        if photo_id:
            if text.lower().startswith("search"):
                return self._handle_search_step(chat_id, {"mode": "search", "step": "query", "data": {}}, text[6:].strip(), photo_id)
            return self._handle_found_step(chat_id, linked_email, {"mode": "found", "step": "photo", "data": {}}, text, photo_id)

        return self._reply(chat_id, "Tap /found, /lost, or /search below (or send /start for help).")

    # ------------------------------------------------------------------
    # Guided /found flow
    # ------------------------------------------------------------------
    def _handle_found_step(self, chat_id: str, linked_email: str, state: dict, text: str, photo_id: str):
        step = state.get("step", "photo")
        data = state.get("data", {})
        ts = int(time.time())

        if step == "photo":
            if not photo_id:
                return self._reply(chat_id, "Please send a <b>photo</b> of the found item (or /cancel).")
            fn = f"tg_{ts}.jpg"
            save_path = os.path.join(self.base_dir, "found_items", fn)
            if not self._download_telegram_file(photo_id, save_path):
                return self._reply(
                    chat_id,
                    "Could not download photo from Telegram right now (network timeout). Please try sending the photo again or use the website.",
                )
            blur_info = self.privacy.blur_sensitive_regions(save_path)
            tags = self.vlm.auto_tag_image(save_path)
            data["filename"] = fn
            data["save_path"] = save_path
            data["vlm_tags"] = tags
            data["privacy_blurred"] = 1 if blur_info.get("blurred") else 0
            data["timestamp"] = ts

            state.update({"step": "description", "data": data})
            self.db.upsert_telegram_user(chat_id, state_dict=state)

            ai_summary = tags.get("summary", "Found item")
            return self._reply(
                chat_id,
                f"Photo received! AI Auto-Tag: <i>{ai_summary}</i> (Brand: {tags.get('brand')}, Color: {tags.get('color')})\n\n"
                "<b>Step 2/6:</b> Enter a brief <b>Description</b>, or type <code>skip</code> to use the AI description:",
            )

        if step == "description":
            tags = data.get("vlm_tags", {})
            data["description"] = tags.get("summary", "Found item") if text.lower() == "skip" or not text else text
            state.update({"step": "category", "data": data})
            self.db.upsert_telegram_user(chat_id, state_dict=state)
            sug = tags.get("suggested_category", "Others")
            return self._reply(
                chat_id,
                f"<b>Step 3/6:</b> Enter <b>Category</b> ({CATEGORIES_TEXT})\n"
                f"or type <code>skip</code> to use AI suggestion (<b>{sug}</b>):",
            )

        if step == "category":
            tags = data.get("vlm_tags", {})
            data["category"] = tags.get("suggested_category", "Others") if text.lower() == "skip" or not text else text
            state.update({"step": "location", "data": data})
            self.db.upsert_telegram_user(chat_id, state_dict=state)
            return self._reply(chat_id, "<b>Step 4/6:</b> Where did you find it? (e.g. <i>Library 2nd floor, LHC C01</i>)")

        if step == "location":
            data["location"] = text or "Campus"
            state.update({"step": "contact", "data": data})
            self.db.upsert_telegram_user(chat_id, state_dict=state)
            return self._reply(chat_id, "<b>Step 5/6:</b> Enter your <b>Contact Details</b> (phone number or @iiitd.ac.in email):")

        if step == "contact":
            data["contact"] = text or linked_email
            state.update({"step": "hidden_detail", "data": data})
            self.db.upsert_telegram_user(chat_id, state_dict=state)
            return self._reply(
                chat_id,
                "<b>Step 6/6:</b> Enter a <b>Private Verification Detail</b> (e.g. sticker, scratch, lockscreen — never shown publicly) or type <code>skip</code>:",
            )

        if step == "hidden_detail":
            hidden = "" if text.lower() == "skip" else text
            save_path = data["save_path"]
            # Re-run ID/doc blur if user picked ID Cards / Wallets
            blur_info = self.privacy.blur_sensitive_regions(save_path, category=data["category"])
            if blur_info.get("blurred"):
                data["privacy_blurred"] = 1

            self.matcher.add_found_item(save_path, data["location"], data["contact"], data["description"], data["category"])
            meta = self.matcher.metadata[-1]
            meta["status"] = "held"
            meta["timestamp"] = data["timestamp"]
            meta["reported_by"] = linked_email
            meta["vlm_tags"] = json.dumps(data.get("vlm_tags", {}))
            meta["hidden_detail"] = hidden
            meta["telegram_chat_id"] = chat_id
            meta["privacy_blurred"] = data.get("privacy_blurred", 0)

            self.db.add_item(meta)
            self.matcher.save(path=self.base_dir)
            alerts = self.notifier.check_found_against_lost_and_registry(meta, self.matcher, self.base_dir)
            self.db.upsert_telegram_user(chat_id, state_dict={})

            return self._reply(
                chat_id,
                "<b>Found Item Reported!</b>\n"
                f"• <b>Description:</b> {data['description']}\n"
                f"• <b>Category:</b> {data['category']}\n"
                f"• <b>Location:</b> {data['location']}\n"
                f"• <b>Proactive alerts sent:</b> {len(alerts)}",
            )

    # ------------------------------------------------------------------
    # Guided /lost flow
    # ------------------------------------------------------------------
    def _handle_lost_step(self, chat_id: str, linked_email: str, state: dict, text: str, photo_id: str):
        step = state.get("step", "photo")
        data = state.get("data", {})
        ts = int(time.time())

        if step == "photo":
            save_path = None
            if photo_id:
                fn = f"tg_lost_{ts}.jpg"
                candidate_path = os.path.join(self.base_dir, "lost_items", fn)
                if self._download_telegram_file(photo_id, candidate_path):
                    self.privacy.blur_sensitive_regions(candidate_path)
                    save_path = candidate_path
            elif text.lower() != "skip" and text:
                # User typed description directly instead of skipping photo
                data["save_path"] = None
                data["description"] = text
                state.update({"step": "category", "data": data})
                self.db.upsert_telegram_user(chat_id, state_dict=state)
                return self._reply(chat_id, f"<b>Step 3/6:</b> Enter <b>Category</b> ({CATEGORIES_TEXT}) or type <code>skip</code>:")

            data["save_path"] = save_path
            state.update({"step": "description", "data": data})
            self.db.upsert_telegram_user(chat_id, state_dict=state)
            return self._reply(chat_id, "<b>Step 2/6:</b> Describe what you lost (color, brand, distinct marks):")

        if step == "description":
            data["description"] = text or "Lost item"
            state.update({"step": "category", "data": data})
            self.db.upsert_telegram_user(chat_id, state_dict=state)
            return self._reply(chat_id, f"<b>Step 3/6:</b> Enter <b>Category</b> ({CATEGORIES_TEXT}) or type <code>skip</code>:")

        if step == "category":
            data["category"] = "Others" if text.lower() == "skip" or not text else text
            state.update({"step": "location", "data": data})
            self.db.upsert_telegram_user(chat_id, state_dict=state)
            return self._reply(chat_id, "<b>Step 4/6:</b> Where did you approximately lose it? (e.g. <i>LHC, Library</i>)")

        if step == "location":
            data["location"] = text or "Campus"
            state.update({"step": "time_window", "data": data})
            self.db.upsert_telegram_user(chat_id, state_dict=state)
            return self._reply(chat_id, "<b>Step 5/6:</b> Approximate <b>Time Window</b> (e.g. <i>Today 10am-12pm</i>) or type <code>skip</code>:")

        if step == "time_window":
            data["time_window"] = "" if text.lower() == "skip" else text
            state.update({"step": "contact", "data": data})
            self.db.upsert_telegram_user(chat_id, state_dict=state)
            return self._reply(chat_id, "<b>Step 6/6:</b> Enter your <b>Contact Details</b> (phone or @iiitd.ac.in email):")

        if step == "contact":
            contact = text or linked_email
            save_path = data.get("save_path")
            self.matcher.add_found_item(save_path, data["location"], contact, data["description"], data["category"])
            meta = self.matcher.metadata[-1]
            if not save_path:
                meta["filename"] = f"tg_lost_{ts}.png"
            meta["status"] = "lost"
            meta["timestamp"] = ts
            meta["reported_by"] = linked_email
            meta["time_window"] = data.get("time_window", "")
            meta["telegram_chat_id"] = chat_id

            self.db.add_item(meta)
            self.matcher.save(path=self.base_dir)
            immediate = self.notifier.check_lost_against_found(meta, self.matcher, self.base_dir)
            self.db.upsert_telegram_user(chat_id, state_dict={})

            reply = (
                "<b>Lost Report Logged!</b>\n"
                f"• <b>Item:</b> {data['description']} ({data['category']})\n"
                f"• <b>Location:</b> {data['location']}\n"
            )
            if immediate:
                best = immediate[0]
                reply += f"\n<b>Immediate Match Found ({int(best['similarity']*100)}%):</b>\n{best.get('description') or best['filename']} at {best.get('location')}\nUse <code>/verify {best['filename']}</code> to claim it!"
            else:
                reply += "\nWe'll alert you here as soon as a matching item is found."
            return self._reply(chat_id, reply)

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
                candidate = os.path.join(self.base_dir, "lost_items", f"tg_search_{ts}.jpg")
                if self._download_telegram_file(photo_id, candidate):
                    self.privacy.blur_sensitive_regions(candidate)
                    img_path = candidate
            if not img_path and not text:
                return self._reply(chat_id, "Please send a <b>text description</b> or a <b>photo</b> to search.")
            data["img_path"] = img_path
            data["text_query"] = text
            state.update({"step": "location", "data": data})
            self.db.upsert_telegram_user(chat_id, state_dict=state)
            return self._reply(chat_id, "<b>Step 2/3:</b> Approximate <b>Location</b> lost (or type <code>skip</code>):")

        if step == "location":
            data["location"] = "" if text.lower() == "skip" else text
            state.update({"step": "category", "data": data})
            self.db.upsert_telegram_user(chat_id, state_dict=state)
            return self._reply(chat_id, f"<b>Step 3/3:</b> <b>Category</b> ({CATEGORIES_TEXT}) or type <code>skip</code>:")

        if step == "category":
            data["category"] = "" if text.lower() == "skip" else text
            self.db.upsert_telegram_user(chat_id, state_dict={})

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
                    "No matching found items yet. Tap /lost to file a lost report and get alerted automatically!",
                )

            lines = ["<b>Top Matches:</b>"]
            for r in results:
                pct = int(round(r["similarity"] * 100))
                lines.append(
                    f"{r['rank']}. <b>{r.get('description') or r['filename']}</b> ({pct}% {r['confidence']})\n"
                    f"   Location: {r.get('location')} | Claim: <code>/verify {r['filename']}</code>"
                )
            return self._reply(chat_id, "\n".join(lines))

    # ------------------------------------------------------------------
    # Verification Q&A flow
    # ------------------------------------------------------------------
    def _handle_verification_answer(self, chat_id: str, state: dict, answer_text: str):
        answers = state.get("answers", [])
        answers.append(answer_text)
        questions = state.get("questions", [])
        next_idx = len(answers)

        if next_idx < len(questions):
            state["answers"] = answers
            state["q_idx"] = next_idx
            self.db.upsert_telegram_user(chat_id, state_dict=state)
            return self._reply(chat_id, f"Question {next_idx + 1}/{len(questions)}:\n{questions[next_idx]}")

        item = self.db.get_item_by_filename(state["item_filename"])
        eval_res = self.vlm.evaluate_claim(item, questions, answers)
        self.db.update_claim_evaluation(
            state["claim_id"],
            answers,
            eval_res["recommendation"],
            eval_res["confidence"],
            eval_res["reasoning"],
        )
        self.db.upsert_telegram_user(chat_id, state_dict={})
        return self._reply(
            chat_id,
            "<b>Verification Submitted!</b>\n"
            f"AI Agent Recommendation: <b>{eval_res['recommendation'].upper()}</b> ({int(eval_res['confidence']*100)}% confidence)\n"
            "An admin will review and finalize your claim shortly.",
        )
