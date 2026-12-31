import os
import re
import json
import time
import base64
import hashlib
import httpx


# "Where did you lose it?" but not "Where is the scratch?" or "What date is printed on it?"
_WHERE_OR_WHEN = re.compile(
    r"\b(where|when|(what|which)\s+(\w+\s+)?(time|date|day|place|location|building|area|room))\b"
    r".*\b(lose|lost|misplaced?|leave|left\s+(it|the|this|your)|forget|forgot|drop|dropped|last\s+(see|saw|seen|have|had|use|used))\b",
    re.IGNORECASE | re.DOTALL,
)


def asks_where_or_when(question) -> bool:
    """The card shows where and when an item was found, so asking that proves nothing."""
    return bool(_WHERE_OR_WHEN.search(str(question)))


class VLMService:
    """
    Gemini Free API wrapper for:
      1. Auto-tagging uploaded photos (brand, colour, visible text, condition)
      2. Re-ranking top hybrid-retrieval candidates
      3. Agentic claim verification (question generation + answer evaluation)
    All responses are cached in SQLite (vlm_cache) and fall back gracefully if
    GEMINI_API_KEY is missing, rate-limited, or offline.
    """

    def __init__(self, db=None):
        self.db = db
        self.api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        self.model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        self.timeout = float(os.environ.get("VLM_TIMEOUT_SEC", "15"))
        # For all models together; after this callers use their own fallback
        self.total_timeout = float(os.environ.get("VLM_TOTAL_SEC", "25"))

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _hash_bytes(self, data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def _hash_str(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _encode_image(self, img_path: str):
        if not img_path or not os.path.exists(img_path):
            return None, None
        ext = os.path.splitext(img_path)[1].lower()
        mime = "image/png" if ext == ".png" else "image/jpeg"
        with open(img_path, "rb") as f:
            raw = f.read()
        return base64.b64encode(raw).decode("utf-8"), raw, mime

    def _discover_flash_model(self) -> str | None:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models?key={self.api_key}"
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.get(url)
                if resp.status_code != 200:
                    return None
                models = resp.json().get("models", [])
                flash_candidates = [
                    m["name"].replace("models/", "")
                    for m in models
                    if "generateContent" in (m.get("supportedGenerationMethods") or [])
                    and "flash" in m.get("name", "").lower()
                ]
                if flash_candidates:
                    return flash_candidates[0]
                any_candidates = [
                    m["name"].replace("models/", "")
                    for m in models
                    if "generateContent" in (m.get("supportedGenerationMethods") or [])
                ]
                return any_candidates[0] if any_candidates else None
        except Exception as e:
            print(f"VLM_WARN: ListModels failed: {e}")
            return None

    def _call_gemini(self, parts: list, temperature: float = 0.2) -> str | None:
        if not self.api_key:
            return None
        models_to_try = []
        for m in (self.model, "gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-2.5-flash", "gemini-2.0-flash"):
            if m and m not in models_to_try:
                models_to_try.append(m)

        payload = {
            "contents": [{"parts": parts}],
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json",
            },
        }
        give_up_at = time.monotonic() + self.total_timeout
        for attempt_phase in range(2):
            for model_name in models_to_try:
                left = give_up_at - time.monotonic()
                if left < 1:
                    print("VLM_WARN: Gemini took too long, continuing without it")
                    return None
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={self.api_key}"
                try:
                    with httpx.Client(timeout=min(self.timeout, left)) as client:
                        resp = client.post(url, json=payload)
                        if resp.status_code != 200:
                            print(f"VLM_WARN: Gemini ({model_name}) returned {resp.status_code}: {resp.text[:200]}")
                            continue
                        data = resp.json()
                        candidates = data.get("candidates", [])
                        if not candidates:
                            continue
                        self.model = model_name
                        return candidates[0]["content"]["parts"][0]["text"]
                except Exception as e:
                    print(f"VLM_WARN: Gemini ({model_name}) call failed: {e}")
            if attempt_phase == 0:
                discovered = self._discover_flash_model()
                if discovered and discovered not in models_to_try:
                    models_to_try = [discovered]
                else:
                    break
        return None

    def _parse_json(self, raw_text: str):
        if not raw_text:
            return None
        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()
        try:
            return json.loads(cleaned)
        except Exception:
            return None

    # ------------------------------------------------------------------
    # 1. Auto-Tagging at Upload
    # ------------------------------------------------------------------
    def auto_tag_image(self, img_path: str) -> dict:
        encoded = self._encode_image(img_path)
        if not encoded or encoded[0] is None:
            return self._fallback_tags(img_path)
        b64, raw, mime = encoded
        cache_key = f"auto_tag:{self._hash_bytes(raw)}"

        if self.db:
            cached = self.db.get_vlm_cache(cache_key)
            if cached:
                cached["cached"] = True
                return cached

        prompt = (
            "Analyze this lost-and-found item photo carefully, including any small attached or surface details. Return ONLY a JSON object with keys: "
            '"brand" (string or "Unknown"), '
            '"color" (primary colors, string), '
            '"visible_text" (any text/logos/labels visible, string or "None"), '
            '"unique_marks" (specific stickers, decals, keychains, engravings, scratches, dents, patches, or distinctive markings, string or "None"), '
            '"condition" (e.g. "Good", "Scratched", "Worn", "New"), '
            '"suggested_category" (one of: "Electronics", "Books", "Bags", "ID Cards", "Bottles", "Accessories", "Others"), '
            '"summary" (concise 5-10 word description).'
        )
        parts = [
            {"text": prompt},
            {"inline_data": {"mime_type": mime, "data": b64}},
        ]
        raw_resp = self._call_gemini(parts)
        parsed = self._parse_json(raw_resp)
        if isinstance(parsed, dict) and "summary" in parsed:
            parsed["source"] = "gemini"
            parsed["cached"] = False
            if self.db:
                self.db.set_vlm_cache(cache_key, "auto_tag", parsed)
            return parsed

        return self._fallback_tags(img_path)

    def _fallback_tags(self, img_path: str) -> dict:
        """Lightweight offline fallback when Gemini API is unavailable."""
        dominant_color = "Unknown"
        try:
            from PIL import Image
            import numpy as np

            if img_path and os.path.exists(img_path):
                img = Image.open(img_path).convert("RGB").resize((32, 32))
                arr = np.array(img).mean(axis=(0, 1))
                r, g, b = arr
                if max(r, g, b) < 65:
                    dominant_color = "Black"
                elif min(r, g, b) > 195:
                    dominant_color = "White"
                elif r > g + 35 and r > b + 35:
                    dominant_color = "Red"
                elif b > r + 30 and b > g + 20:
                    dominant_color = "Blue"
                elif g > r + 25 and g > b + 25:
                    dominant_color = "Green"
                else:
                    dominant_color = "Grey/Neutral"
        except Exception:
            pass
        return {
            "brand": "Unknown",
            "color": dominant_color,
            "visible_text": "None",
            "condition": "Unknown",
            "suggested_category": "Others",
            "summary": f"{dominant_color} item",
            "source": "fallback",
            "cached": False,
        }

    # ------------------------------------------------------------------
    # 2. VLM Re-Ranking of Top Hybrid Candidates
    # ------------------------------------------------------------------
    def rerank_candidates(self, query_text: str, query_img_path: str, candidates: list, found_dir: str, top_n: int = 5) -> tuple[list, bool]:
        """
        Reorders top_n candidates using Gemini VLM same-item judgement.
        Returns (reordered_candidates, was_reranked).
        """
        if not candidates or not self.api_key:
            return candidates, False

        head = candidates[:top_n]
        tail = candidates[top_n:]

        cand_keys = [c.get("filename", "") for c in head]
        q_img_hash = ""
        q_b64, q_mime = None, None
        if query_img_path and os.path.exists(query_img_path):
            q_b64, q_raw, q_mime = self._encode_image(query_img_path)
            q_img_hash = self._hash_bytes(q_raw)

        cache_key = f"rerank:{self._hash_str(f'{query_text}|{q_img_hash}|{cand_keys}')}"
        scores_map = None

        if self.db:
            cached = self.db.get_vlm_cache(cache_key)
            if isinstance(cached, dict):
                scores_map = cached

        if scores_map is None:
            parts = []
            prompt_lines = [
                "You are a campus lost-and-found matching judge.",
                f"Lost item query text: '{query_text or 'N/A'}'.",
                "Compare the query against each candidate below and estimate the probability (0.0 to 1.0) that each candidate is the SAME physical item.",
                'Return ONLY a JSON object mapping each candidate filename to a float score between 0.0 and 1.0, e.g. {"file1.jpg": 0.85}.',
                "\nCandidates:",
            ]
            for idx, c in enumerate(head, 1):
                prompt_lines.append(
                    f"{idx}. filename={c.get('filename')}, category={c.get('category')}, "
                    f"location={c.get('location')}, description={c.get('description')}, vlm_tags={c.get('vlm_tags')}"
                )
            parts.append({"text": "\n".join(prompt_lines)})

            if q_b64:
                parts.append({"text": "Query image:"})
                parts.append({"inline_data": {"mime_type": q_mime, "data": q_b64}})

            for c in head:
                c_path = os.path.join(found_dir, c.get("filename", ""))
                if os.path.exists(c_path):
                    cb64, _, cmime = self._encode_image(c_path)
                    if cb64:
                        parts.append({"text": f"Candidate {c.get('filename')}:"})
                        parts.append({"inline_data": {"mime_type": cmime, "data": cb64}})

            raw_resp = self._call_gemini(parts, temperature=0.1)
            parsed = self._parse_json(raw_resp)
            if isinstance(parsed, dict):
                scores_map = parsed
                if self.db:
                    self.db.set_vlm_cache(cache_key, "rerank", scores_map)

        if not isinstance(scores_map, dict):
            return candidates, False

        for c in head:
            fn = c.get("filename", "")
            vlm_score = float(scores_map.get(fn, c.get("similarity", 0.5)))
            vlm_score = max(0.0, min(1.0, vlm_score))
            c["vlm_rerank_score"] = round(vlm_score, 4)
            base_sim = float(c.get("similarity", 0.5))
            blended = 0.55 * base_sim + 0.45 * vlm_score
            c["similarity"] = round(min(0.99, blended), 4)
            if c["similarity"] >= 0.75:
                c["confidence"] = "High"
            elif c["similarity"] >= 0.48:
                c["confidence"] = "Medium"
            else:
                c["confidence"] = "Low"

        head.sort(key=lambda x: x.get("similarity", 0.0), reverse=True)
        combined = head + tail
        for i, item in enumerate(combined, 1):
            item["rank"] = i
        return combined, True

    # ------------------------------------------------------------------
    # 3. Agentic Claim Verification
    # ------------------------------------------------------------------
    def generate_verification_questions(self, item: dict) -> list[str]:
        """Generates 4 ownership questions without leaking hidden_detail, and never about what the
        item's card already shows: its description, category, place and date."""
        fn = item.get("filename", "")
        cache_key = f"verify_q2:{self._hash_str(fn + '|' + str(item.get('hidden_detail', '')))}"
        if self.db:
            cached = self.db.get_vlm_cache(cache_key)
            if isinstance(cached, list) and len(cached) >= 3:
                return cached

        if self.api_key:
            prompt = (
                "You are an ownership verification agent for a campus lost-and-found system.\n"
                f"Item description: {item.get('description', 'N/A')}\n"
                f"Category: {item.get('category', 'N/A')}\n"
                f"VLM tags (including unique_marks like stickers/keychains/scratches): {item.get('vlm_tags', 'N/A')}\n"
                f"Private hidden detail (DO NOT reveal or hint at this in the questions!): {item.get('hidden_detail', 'None recorded')}\n\n"
                "Inspect the attached photo carefully for any stickers, decals, keychains, engravings, wear, markings, or printed details (such as name, ID/roll number, department, or card/document text if it is an ID card or document). "
                "Generate 4 short, specific questions to test whether a claimant is the true owner "
                "(specifically probing printed text/ID details if visible, unique marks/stickers/attachments visible in the photo, or hidden detail without revealing them, plus brand/model details). "
                "Everyone can already see the item's description, category, and where and when it was found. "
                "NEVER ask where or when the item was lost, left or last seen, or anything the description or category answers. "
                "Return ONLY a JSON array of 4 question strings."
            )
            parts = [{"text": prompt}]
            base_dir = os.path.dirname(os.path.abspath(__file__))
            for folder in ("found_items_raw", "found_items", "lost_items"):
                img_path = os.path.join(base_dir, folder, fn)
                if fn and os.path.exists(img_path):
                    b64, _, mime = self._encode_image(img_path)
                    if b64:
                        parts.append({"inline_data": {"mime_type": mime, "data": b64}})
                        break

            raw = self._call_gemini(parts, temperature=0.3)
            parsed = self._parse_json(raw)
            if isinstance(parsed, dict) and isinstance(parsed.get("questions"), list):
                parsed = parsed["questions"]
            questions = [str(q) for q in parsed if not asks_where_or_when(q)][:5] if isinstance(parsed, list) else []
            if len(questions) >= 3:
                if self.db:
                    self.db.set_vlm_cache(cache_key, "verify_questions", questions)
                return questions

        # Fallback deterministic questions
        cat = item.get("category") or "item"
        return [
            f"Describe any unique marks, scratches, stickers or wear on this {cat}.",
            "What was inside it, attached to it or shown on it, such as contents, a keychain or a wallpaper?",
            "What is the exact brand, model, or colour shade of the item?",
            "Is there any other identifying detail only the true owner would know?",
        ]

    @staticmethod
    def _one_per_question(expected, questions: list[str]) -> list:
        """The AI's expected answers as text or None. Dropped if they do not line up with the
        questions, because an answer under the wrong question would mislead staff."""
        if not isinstance(expected, list) or len(expected) != len(questions):
            return []
        return [str(e).strip() or None if e is not None else None for e in expected]

    def evaluate_claim(self, item: dict, questions: list[str], answers: list[str]) -> dict:
        """
        Evaluates claimant answers against hidden_detail, VLM tags, and item metadata.
        Returns {recommendation: 'accept'|'reject'|'needs_more_review', confidence: float, reasoning: str},
        plus expected_answers (one per question, None if unknown) when the AI did the check. Staff only.
        """
        qa_pairs = [{"q": q, "a": a} for q, a in zip(questions, answers)]
        if self.api_key:
            prompt = (
                "You are an ownership verification agent advising a human campus admin.\n"
                f"Item metadata: description='{item.get('description')}', category='{item.get('category')}', "
                f"found_location='{item.get('location')}', vlm_tags={item.get('vlm_tags')}.\n"
                f"PRIVATE HIDDEN DETAIL recorded at intake: '{item.get('hidden_detail', 'None')}'\n"
                f"Claimant Q&A: {json.dumps(qa_pairs)}\n\n"
                "Compare the claimant's answers carefully against the attached photo (including any printed name, ID/roll number, or unique markings), hidden detail and VLM tags. "
                "Be strict against generic answers that only repeat the public listing.\n"
                "First work out the correct answer to each question yourself, only from the photo and the details above, never from the claimant's answers. "
                "Use null where those do not tell you.\n"
                "A question whose correct answer is null must not count against the claimant. "
                "Where and when the item was found is public, so an answer about where or when it was lost must count neither for nor against the claimant. "
                "Accept different wording, spelling mistakes, short answers and approximate places, dates and colours when the meaning matches. "
                "Recommend accept only if at least one answer matches a detail that is not in the public listing (description, category, location, date). "
                "Recommend reject only if answers contradict what you can see or know. Otherwise recommend needs_more_review.\n"
                'Return ONLY a JSON object: {"expected_answers": [<short correct answer or null, one per question, in order>], '
                '"recommendation": "accept" | "reject" | "needs_more_review", '
                '"confidence": <float 0.0-1.0>, "reasoning": "<2-3 sentence explanation for the admin>"}.'
            )
            parts = [{"text": prompt}]
            fn = item.get("filename", "")
            base_dir = os.path.dirname(os.path.abspath(__file__))
            for folder in ("found_items_raw", "found_items", "lost_items"):
                img_path = os.path.join(base_dir, folder, fn)
                if fn and os.path.exists(img_path):
                    b64, _, mime = self._encode_image(img_path)
                    if b64:
                        parts.append({"inline_data": {"mime_type": mime, "data": b64}})
                        break
            raw = self._call_gemini(parts, temperature=0.1)
            parsed = self._parse_json(raw)
            if isinstance(parsed, dict) and parsed.get("recommendation") in ["accept", "reject", "needs_more_review"]:
                try:
                    confidence = min(1.0, max(0.0, float(parsed.get("confidence"))))
                except (TypeError, ValueError):
                    confidence = 0.5
                return {
                    "recommendation": parsed["recommendation"],
                    "confidence": round(confidence, 2),
                    "reasoning": str(parsed.get("reasoning", "")),
                    "expected_answers": self._one_per_question(parsed.get("expected_answers"), questions),
                }

        # The AI is unavailable. Matching words can support a claim, but a mismatch proves nothing,
        # so this never rejects: people get only one attempt, and a guard can read the answers.
        hidden = (item.get("hidden_detail") or "").lower().strip()
        joined_answers = " ".join(answers).lower()
        answer_words = {w.strip(".,!?") for w in joined_answers.split() if len(w.strip(".,!?")) > 2}

        if not hidden:
            return {
                "recommendation": "needs_more_review",
                "confidence": 0.5,
                "reasoning": "The AI was unavailable and no hidden detail was recorded, so the answers were not checked. Please review them.",
            }

        hidden_words = {w.strip(".,!?") for w in hidden.split() if len(w.strip(".,!?")) > 2}
        overlap = len(hidden_words & answer_words) / max(1, len(hidden_words))
        if overlap >= 0.45:
            return {
                "recommendation": "accept",
                "confidence": round(min(0.95, 0.65 + overlap * 0.3), 2),
                "reasoning": f"Claimant answers match key elements of the private hidden detail ({int(overlap*100)}% keyword overlap).",
            }
        return {
            "recommendation": "needs_more_review",
            "confidence": 0.5,
            "reasoning": f"The AI was unavailable. Only {int(overlap*100)}% of the words in the hidden detail appear in the answers. Please review them.",
        }

    def translate_to_hinglish(self, texts: list[str], target_lang: str = "hinglish") -> list[str]:
        """Translate a batch of strings to natural Romanized Hinglish with SQLite caching."""
        if not texts:
            return []

        results = list(texts)
        missing_indices = []
        missing_texts = []

        for idx, txt in enumerate(texts):
            clean = (txt or "").strip()
            if not clean:
                continue
            cache_key = f"v2:{target_lang}:{self._hash_str(clean)}"
            if self.db:
                cached = self.db.get_translation(cache_key)
                if cached:
                    results[idx] = cached
                    continue
            missing_indices.append(idx)
            missing_texts.append(clean)

        if not missing_texts or not self.is_configured():
            return results

        prompt = (
            "Translate each string in the JSON array below into casual, everyday urban Hinglish "
            "(the way college students & staff in Delhi actually text — mostly simple English nouns/terms mixed with easy Hindi verbs/connectors in Latin script, NO Devanagari). "
            "IMPORTANT: Keep common English nouns, UI words, and object names in English "
            "(e.g., item, ID card, wallet, bottle, charger, laptop, claim, verify, approve, reject, location, photo, message, chat, search, status, student, guard, desk, date). "
            "NEVER use heavy/formal Hindi words like 'sandesh', 'vivad', 'malikana haq', 'darj', 'faisla', 'khojein', or 'samaan'. "
            "Keep filenames, emails, roll numbers, and timestamps unchanged. "
            "Example: 'Can I come now to receive item?' -> 'Kya main abhi item lene aa sakta hoon?' "
            "Example: 'Please bring your ID card to the desk.' -> 'Apna ID card desk par le aayein.' "
            "Return ONLY a JSON array of translated strings in the exact same order and length.\n\n"
            f"Input JSON array: {json.dumps(missing_texts, ensure_ascii=False)}"
        )
        raw = self._call_gemini([prompt], temperature=0.2)
        parsed = self._parse_json(raw) if raw else None
        if isinstance(parsed, list) and len(parsed) == len(missing_indices):
            for idx, orig, trans in zip(missing_indices, missing_texts, parsed):
                val = str(trans or orig).strip() or orig
                results[idx] = val
                if self.db:
                    cache_key = f"v2:{target_lang}:{self._hash_str(orig)}"
                    self.db.save_translation(cache_key, target_lang, orig, val)
        return results
