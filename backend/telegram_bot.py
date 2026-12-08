import os
import json
import time
import httpx


class TelegramBotHandler:
    """
    Telegram Bot webhook handler sharing the same FastAPI backend:
      - /start : instructions & menu
      - /link <email> : link Telegram chat_id to campus email for proactive alerts
      - /search <query> : hybrid search across found items
      - /lost <description> : file a lost report and check immediate matches
      - /verify <filename> : start agentic claim verification Q&A in chat
      - Photo message : auto-tags & logs found item (or searches if caption starts with 'search')
    """

    def __init__(self, db, matcher, vlm, privacy, notifier, base_dir):
        self.db = db
        self.matcher = matcher
        self.vlm = vlm
        self.privacy = privacy
        self.notifier = notifier
        self.base_dir = base_dir
        self.token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()

    def _reply(self, chat_id: str, text: str):
        return self.notifier.send_telegram(chat_id, text)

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
        tg_user = self.db.get_telegram_user(chat_id)
        linked_email = tg_user["user_email"] if tg_user and tg_user.get("user_email") else "telegram_user"
        state = {}
        if tg_user and tg_user.get("state_json"):
            try:
                state = json.loads(tg_user["state_json"])
            except Exception:
                state = {}

        # Handle active verification Q&A session
        if state.get("mode") == "verifying" and text and not text.startswith("/"):
            return self._handle_verification_answer(chat_id, linked_email, state, text)

        # Handle photo upload (report found or image search)
        if message.get("photo"):
            return self._handle_photo(chat_id, linked_email, message["photo"][-1]["file_id"], text)

        if text.startswith("/start"):
            self._reply(
                chat_id,
                "<b>Welcome to 404 Found Bot!</b>\n\n"
                "Commands:\n"
                "• <code>/link your@iiitd.ac.in</code> — Link account for match alerts\n"
                "• <code>/search blue bottle</code> — Search found items\n"
                "• <code>/lost black charger near library</code> — File lost report\n"
                "• <code>/verify &lt;filename&gt;</code> — Start claim verification\n"
                "• Send a <b>Photo</b> with caption <code>Location | Description</code> to report a found item!\n"
                "• Send a <b>Photo</b> with caption <code>search</code> to search by image.",
            )
            return {"ok": True}

        if text.startswith("/link"):
            parts = text.split(maxsplit=1)
            if len(parts) < 2 or "@" not in parts[1]:
                self._reply(chat_id, "Usage: <code>/link name@iiitd.ac.in</code>")
                return {"ok": True}
            email = parts[1].strip().lower()
            self.db.upsert_telegram_user(chat_id, user_email=email, state_dict={})
            self._reply(chat_id, f"Linked this chat to <b>{email}</b>. You will now receive proactive match alerts here!")
            return {"ok": True}

        if text.startswith("/search"):
            query = text[len("/search"):].strip()
            if not query:
                self._reply(chat_id, "Usage: <code>/search black leather wallet</code>")
                return {"ok": True}
            results = self.matcher.hybrid_search(text_query=query, top_k=3, base_dir=self.base_dir)
            if not results:
                self._reply(chat_id, "No matching found items yet. Try <code>/lost " + query + "</code> to get alerted automatically!")
                return {"ok": True}
            lines = ["<b>Top Matches:</b>"]
            for r in results:
                pct = int(round(r["similarity"] * 100))
                lines.append(f"{r['rank']}. <b>{r.get('description') or r['filename']}</b> ({pct}% {r['confidence']})\n   Location: {r.get('location')} | ID: <code>{r['filename']}</code>")
            self._reply(chat_id, "\n".join(lines))
            return {"ok": True}

        if text.startswith("/lost"):
            desc = text[len("/lost"):].strip()
            if not desc:
                self._reply(chat_id, "Usage: <code>/lost silver macbook charger near LHC</code>")
                return {"ok": True}
            ts = int(time.time())
            fn = f"tg_lost_{ts}.png"
            self.matcher.add_found_item(None, "Campus", linked_email, desc, "Others")
            self.matcher.metadata[-1]["filename"] = fn
            self.matcher.metadata[-1]["status"] = "lost"
            self.matcher.metadata[-1]["timestamp"] = ts
            self.matcher.metadata[-1]["reported_by"] = linked_email
            self.matcher.metadata[-1]["telegram_chat_id"] = chat_id
            self.db.add_item(self.matcher.metadata[-1])
            self.matcher.save(path=self.base_dir)

            immediate = self.notifier.check_lost_against_found(self.matcher.metadata[-1], self.matcher, self.base_dir)
            reply = f"Lost report logged for: <b>{desc}</b>."
            if immediate:
                best = immediate[0]
                reply += f"\n\nImmediate match ({int(best['similarity']*100)}%): <b>{best.get('description') or best['filename']}</b> at {best.get('location')}!"
            else:
                reply += "\nWe'll notify you here as soon as a matching item is found."
            self._reply(chat_id, reply)
            return {"ok": True}

        if text.startswith("/verify"):
            parts = text.split(maxsplit=1)
            if len(parts) < 2:
                self._reply(chat_id, "Usage: <code>/verify &lt;item_filename&gt;</code>")
                return {"ok": True}
            fn = parts[1].strip()
            item = self.db.get_item_by_filename(fn)
            if not item:
                self._reply(chat_id, f"Item <code>{fn}</code> not found.")
                return {"ok": True}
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
            self._reply(chat_id, f"<b>Ownership Verification Started</b>\n\nQuestion 1/{len(questions)}:\n{questions[0]}")
            return {"ok": True}

        self._reply(chat_id, "Send /start to see available commands.")
        return {"ok": True}

    def _handle_verification_answer(self, chat_id: str, linked_email: str, state: dict, answer_text: str):
        answers = state.get("answers", [])
        answers.append(answer_text)
        questions = state.get("questions", [])
        next_idx = len(answers)

        if next_idx < len(questions):
            state["answers"] = answers
            state["q_idx"] = next_idx
            self.db.upsert_telegram_user(chat_id, state_dict=state)
            self._reply(chat_id, f"Question {next_idx + 1}/{len(questions)}:\n{questions[next_idx]}")
            return {"ok": True}

        # All questions answered -> evaluate with agent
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
        self._reply(
            chat_id,
            "<b>Verification Submitted!</b>\n"
            f"AI Agent Recommendation: <b>{eval_res['recommendation'].upper()}</b> ({int(eval_res['confidence']*100)}% confidence)\n"
            "An admin will review and finalize your claim shortly.",
        )
        return {"ok": True}

    def _handle_photo(self, chat_id: str, linked_email: str, file_id: str, caption: str):
        ts = int(time.time())
        if caption.lower().startswith("search"):
            tmp_path = os.path.join(self.base_dir, "lost_items", f"tg_search_{ts}.jpg")
            if not self._download_telegram_file(file_id, tmp_path):
                self._reply(chat_id, "Could not download image from Telegram.")
                return {"ok": False}
            self.privacy.blur_sensitive_regions(tmp_path)
            results = self.matcher.hybrid_search(img_path=tmp_path, top_k=3, base_dir=self.base_dir)
            if not results:
                self._reply(chat_id, "No visual matches found yet.")
                return {"ok": True}
            lines = ["<b>Top Visual Matches:</b>"]
            for r in results:
                pct = int(round(r["similarity"] * 100))
                lines.append(f"{r['rank']}. <b>{r.get('description') or r['filename']}</b> ({pct}%)\n   Location: {r.get('location')} | ID: <code>{r['filename']}</code>")
            self._reply(chat_id, "\n".join(lines))
            return {"ok": True}

        # Otherwise log found item
        parts = [p.strip() for p in caption.split("|")] if caption else []
        location = parts[0] if len(parts) >= 1 and parts[0] else "Campus"
        description = parts[1] if len(parts) >= 2 else ""
        category = parts[2] if len(parts) >= 3 else ""

        fn = f"tg_{ts}.jpg"
        save_path = os.path.join(self.base_dir, "found_items", fn)
        if not self._download_telegram_file(file_id, save_path):
            self._reply(chat_id, "Could not download image from Telegram.")
            return {"ok": False}

        blur_info = self.privacy.blur_sensitive_regions(save_path, category=category)
        tags = self.vlm.auto_tag_image(save_path)
        if not description:
            description = tags.get("summary", "Found item")
        if not category:
            category = tags.get("suggested_category", "Others")

        self.matcher.add_found_item(save_path, location, linked_email, description, category)
        self.matcher.metadata[-1]["status"] = "held"
        self.matcher.metadata[-1]["timestamp"] = ts
        self.matcher.metadata[-1]["reported_by"] = linked_email
        self.matcher.metadata[-1]["vlm_tags"] = json.dumps(tags)
        self.matcher.metadata[-1]["telegram_chat_id"] = chat_id
        self.matcher.metadata[-1]["privacy_blurred"] = 1 if blur_info["blurred"] else 0

        self.db.add_item(self.matcher.metadata[-1])
        self.matcher.save(path=self.base_dir)

        alerts = self.notifier.check_found_against_lost_and_registry(self.matcher.metadata[-1], self.matcher, self.base_dir)
        self._reply(
            chat_id,
            f"Found item logged!\n<b>Description:</b> {description}\n<b>Category:</b> {category}\n<b>Location:</b> {location}\n"
            f"<b>Proactive alerts sent:</b> {len(alerts)}",
        )
        return {"ok": True}
