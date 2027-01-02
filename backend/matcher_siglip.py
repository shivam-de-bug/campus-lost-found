import functools
import hashlib
import math
import os
import json
import threading
import time
import uuid
import faiss
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import SiglipProcessor, SiglipModel

from places import floor_of, metres_apart, place_of, read_spot


DEFAULT_HYBRID_WEIGHTS = {
    "emb": 0.50,
    "text_meta": 0.15,
    "color": 0.15,
    "loc_time": 0.12,
    "cat": 0.08,
}

CAMPUS_ZONES = {
    "library": ["library", "lib", "reading room"],
    "lhc": ["lhc", "lecture hall", "auditorium", "c101", "c102", "c201", "c208", "c209", "c210", "c211", "c212", "c213", "c214", "c215", "c216"],
    "acad": ["academic", "acad", "r&d", "rnd", "old acad", "new acad", "lab", "c01", "c02", "c03", "c11", "c12", "c13", "c21", "c22", "c23", "c24"],
    "hostel": ["hostel", "h1", "h2", "boys hostel", "girls hostel", "old boys", "dorm", "health cent", "infirmary"],
    "mess": ["mess", "canteen", "cafeteria", "cdx", "tapri", "nescafe"],
    "sports": ["sports", "gym", "ground", "court", "swimming", "badminton"],
    "gate": ["gate", "main gate", "guard", "security"],
}


def vector_id(filename: str) -> int:
    """The number of an item's vector in the index, always the same for the same item."""
    return int.from_bytes(hashlib.blake2b(filename.encode(), digest_size=8).digest(), "big") >> 1


def new_index():
    return faiss.IndexIDMap2(faiss.IndexFlatIP(768))


def _locked(method):
    """The index and the list of items belong together, so nobody may read them while they change."""
    @functools.wraps(method)
    def run(self, *args, **kwargs):
        with self.lock:
            return method(self, *args, **kwargs)
    return run


class LostAndFoundMatcher:
    def __init__(self):
        self.lock = threading.RLock()  # requests run in several threads
        print("Loading SigLIP 2 model...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = SiglipProcessor.from_pretrained("google/siglip2-base-patch16-224")
        self.model = SiglipModel.from_pretrained("google/siglip2-base-patch16-224").to(self.device).eval()
        self.index = new_index()
        self.metadata = []
        self.color_hists = {}  # filename -> np.ndarray
        self.weights = dict(DEFAULT_HYBRID_WEIGHTS)
        print(f"Ready on {self.device}!")

    def set_weights(self, weights: dict):
        self.weights = {**DEFAULT_HYBRID_WEIGHTS, **weights}

    # ------------------------------------------------------------------
    # Embeddings & Color Histograms
    # ------------------------------------------------------------------
    def get_embedding(self, img_path):
        img = Image.open(img_path).convert("RGB")
        inputs = self.processor(images=img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.get_image_features(**inputs)
            emb = out.pooler_output if hasattr(out, "pooler_output") else out
            emb = F.normalize(emb, dim=-1)
        return emb.cpu().numpy().astype("float32")

    def get_multi_photo_embedding(self, img_paths: list[str]):
        embs = []
        for p in img_paths[:3]:
            if p and os.path.exists(p):
                embs.append(self.get_embedding(p))
        if not embs:
            return None
        stacked = np.mean(np.vstack(embs), axis=0, keepdims=True)
        norm = np.linalg.norm(stacked, axis=-1, keepdims=True)
        return (stacked / np.maximum(norm, 1e-8)).astype("float32")

    def get_text_embedding(self, text):
        inputs = self.processor(text=[text], padding="max_length", truncation=True, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.get_text_features(**inputs)
            emb = out.pooler_output if hasattr(out, "pooler_output") else out
            emb = F.normalize(emb, dim=-1)
        return emb.cpu().numpy().astype("float32")

    def get_text_embedding_multi(self, text: str):
        clean = (text or "").strip()
        if not clean:
            return self.get_text_embedding("unknown item")
        variants = [
            clean,
            f"a photo of {clean}",
            f"a lost or found {clean}",
            f"close-up photo of {clean}",
        ]
        inputs = self.processor(text=variants, padding="max_length", truncation=True, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.get_text_features(**inputs)
            emb = out.pooler_output if hasattr(out, "pooler_output") else out
            emb = F.normalize(emb, dim=-1)
            pooled = F.normalize(emb.mean(dim=0, keepdim=True), dim=-1)
        return pooled.cpu().numpy().astype("float32")

    def compute_color_histogram(self, img_path: str):
        if not img_path or not os.path.exists(img_path):
            return None
        try:
            img = Image.open(img_path).convert("HSV").resize((96, 96))
            arr = np.array(img)
            h_bins = (arr[:, :, 0].astype(np.int32) * 8) // 256
            s_bins = (arr[:, :, 1].astype(np.int32) * 4) // 256
            v_bins = (arr[:, :, 2].astype(np.int32) * 4) // 256
            flat = h_bins * 16 + s_bins * 4 + v_bins
            hist = np.bincount(flat.ravel(), minlength=128).astype(np.float32)
            total = hist.sum()
            if total > 0:
                hist /= total
            return hist
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Signal Comparators
    # ------------------------------------------------------------------
    @staticmethod
    def color_similarity(h1, h2) -> float:
        if h1 is None or h2 is None:
            return 0.5
        return float(np.minimum(h1, h2).sum())

    @staticmethod
    def _zone_for(loc: str):
        l = (loc or "").lower()
        for zone, kws in CAMPUS_ZONES.items():
            if any(k in l for k in kws):
                return zone
        return None

    @classmethod
    def location_similarity(cls, loc1: str, loc2: str, spot1: str = None, spot2: str = None) -> float:
        """How near two places are. The floors count where both name one, and the exact spots where both have one."""
        alike = cls._written_similarity(loc1, loc2)
        floors = (floor_of(loc1), floor_of(loc2))
        at1, at2 = read_spot(spot1), read_spot(spot2)
        if None not in floors and floors[0] != floors[1]:
            return alike
        if at1 and at2:
            apart = metres_apart(at1, at2)
            return max(alike, 0.97 if apart <= 25 else 0.85 if apart <= 60 else 0.0)
        return alike

    @classmethod
    def _written_similarity(cls, loc1: str, loc2: str) -> float:
        l1 = (loc1 or "").strip().lower()
        l2 = (loc2 or "").strip().lower()
        if not l1 or not l2:
            return 0.5
        if l1 == l2:
            return 1.0
        p1, p2 = place_of(l1), place_of(l2)
        if p1 and p1 == p2:
            f1, f2 = floor_of(l1), floor_of(l2)
            return 0.95 if f1 is None or f2 is None else 1.0 if f1 == f2 else 0.85
        z1, z2 = cls._zone_for(l1), cls._zone_for(l2)
        if z1 and z2 and z1 == z2:
            return 0.9
        t1 = {w for w in l1.split() if len(w) > 2}
        t2 = {w for w in l2.split() if len(w) > 2}
        if not t1 or not t2:
            return 0.3
        return len(t1 & t2) / len(t1 | t2)

    @staticmethod
    def time_similarity(ts1, ts2) -> float:
        if not ts1 or not ts2:
            return 0.5
        diff_sec = abs(float(ts1) - float(ts2))
        return float(math.exp(-diff_sec / (7.0 * 86400.0)))

    @staticmethod
    def category_similarity(cat1: str, cat2: str) -> float:
        c1 = (cat1 or "").strip().lower()
        c2 = (cat2 or "").strip().lower()
        if not c1 or not c2 or c1 == "others" or c2 == "others":
            return 0.5
        return 1.0 if c1 == c2 else 0.0

    @staticmethod
    def text_metadata_similarity(query_text: str, item: dict) -> float:
        q = (query_text or "").strip().lower()
        if not q:
            return 0.5
        vlm_raw = item.get("vlm_tags") or ""
        if isinstance(vlm_raw, dict):
            vlm_str = " ".join(str(v) for v in vlm_raw.values())
        else:
            vlm_str = str(vlm_raw)
        haystack = f"{item.get('description', '')} {item.get('category', '')} {item.get('location', '')} {vlm_str}".lower()
        q_tokens = {w.strip(".,!?") for w in q.split() if len(w.strip(".,!?")) > 2}
        if not q_tokens:
            return 0.5
        hits = sum(1 for t in q_tokens if t in haystack)
        return hits / len(q_tokens)

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------
    def classify_category(self, img_path: str) -> str:
        """Zero-shot SigLIP image classification into campus lost-and-found categories."""
        prompts = {
            "Electronics": "a photo of a smartphone, laptop, charger, power bank, headphones, earbuds, or electronic gadget",
            "Bottles": "a photo of a water bottle, thermos, flask, or tumbler",
            "ID Cards": "a photo of a student ID card, smart card, access badge, or identity card",
            "Bags": "a photo of a backpack, school bag, handbag, laptop sleeve, or pouch",
            "Books": "a photo of a book, notebook, textbook, diary, or study folder",
            "Accessories": "a photo of a wallet, keys, umbrella, wristwatch, glasses, or personal accessory",
        }
        try:
            img_emb = self.get_embedding(img_path)
            if img_emb is None:
                return "Others"
            if not hasattr(self, "_cat_embs"):
                self._cat_embs = {
                    cat: self.get_text_embedding(prompt)
                    for cat, prompt in prompts.items()
                }
            best_cat = "Others"
            best_score = 0.0
            for cat, txt_emb in self._cat_embs.items():
                if txt_emb is None:
                    continue
                score = float((img_emb @ txt_emb.T)[0, 0])
                if score > best_score:
                    best_score = score
                    best_cat = cat
            return best_cat if best_score >= 0.05 else "Others"
        except Exception as e:
            print(f"Category classify warning: {e}")
            return "Others"

    @_locked
    def add_found_item(self, img_path, location, contact, description="", category="", extra_img_paths=None):
        if img_path:
            all_paths = [img_path] + (extra_img_paths or [])
            emb = self.get_multi_photo_embedding(all_paths)
            if emb is None:
                emb = self.get_embedding(img_path)
            filename = os.path.basename(img_path)
            hist = self.compute_color_histogram(img_path)
            if hist is not None:
                self.color_hists[filename] = hist
        else:
            text_desc = f"{category} {description}".strip()
            emb = self.get_text_embedding_multi(text_desc if text_desc else "unknown item")
            filename = f"no_image_{int(time.time())}_{uuid.uuid4().hex[:8]}.png"

        self.index.add_with_ids(emb, np.array([vector_id(filename)], dtype="int64"))
        self.metadata.append({
            "filename": filename,
            "location": location,
            "contact": contact,
            "description": description,
            "category": category,
        })
        print(f"Added: {filename}")

    def _get_item_hist(self, filename: str, base_dir: str = None):
        if filename in self.color_hists:
            return self.color_hists[filename]
        if base_dir and filename:
            for sub in ("found_items", "lost_items", "registry_items"):
                p = os.path.join(base_dir, sub, filename)
                if os.path.exists(p):
                    h = self.compute_color_histogram(p)
                    if h is not None:
                        self.color_hists[filename] = h
                    return h
        return None

    # ------------------------------------------------------------------
    # Search (Legacy + Hybrid)
    # ------------------------------------------------------------------
    def find_matches_by_image(self, lost_img_path, top_k=5, location="", category="", timestamp=None, base_dir=None):
        return self.hybrid_search(
            text_query="",
            img_path=lost_img_path,
            location=location,
            category=category,
            timestamp=timestamp,
            top_k=top_k,
            base_dir=base_dir,
        )

    def find_matches_by_text(self, text_query, top_k=5, location="", category="", timestamp=None, base_dir=None):
        return self.hybrid_search(
            text_query=text_query,
            img_path=None,
            location=location,
            category=category,
            timestamp=timestamp,
            top_k=top_k,
            base_dir=base_dir,
        )

    @_locked
    def hybrid_search(
        self,
        text_query: str = "",
        img_path: str = None,
        location: str = "",
        category: str = "",
        timestamp: int = None,
        top_k: int = 5,
        candidate_k: int = 20,
        base_dir: str = None,
        weights: dict = None,
        status_exclude: tuple = ("claimed", "lost", "resolved"),
    ):
        if self.index.ntotal == 0 or not self.metadata:
            return []

        has_text = bool(text_query and text_query.strip())
        has_img = bool(img_path and os.path.exists(img_path))
        if not has_text and not has_img:
            return []

        if has_text and has_img:
            t_emb = self.get_text_embedding_multi(text_query)
            i_emb = self.get_embedding(img_path)
            query = 0.5 * t_emb + 0.5 * i_emb
            query = (query / np.maximum(np.linalg.norm(query, axis=-1, keepdims=True), 1e-8)).astype("float32")
            is_text = False
        elif has_text:
            query = self.get_text_embedding_multi(text_query)
            is_text = True
        else:
            query = self.get_embedding(img_path)
            is_text = False

        q_hist = self.compute_color_histogram(img_path) if has_img else None
        q_ts = timestamp or int(time.time())
        w = weights or self.weights

        k = min(max(candidate_k, top_k), self.index.ntotal)
        scores, indices = self.index.search(query, k=k)

        by_id = {vector_id(i["filename"]): i for i in self.metadata}
        raw_threshold = 0.04 if is_text else 0.14
        scored_results = []

        for score, idx in zip(scores[0], indices[0]):
            item = by_id.get(int(idx))
            if not item:
                continue
            if status_exclude and item.get("status", "held") in status_exclude:
                continue

            raw_score = float(score)
            if raw_score < raw_threshold:
                continue

            # Normalize embedding score to [0, 1]
            if is_text:
                emb_norm = min(1.0, max(0.0, (raw_score * 4.0) + 0.10))
            else:
                emb_norm = min(1.0, max(0.0, (raw_score - 0.55) / 0.30))

            text_meta_sim = self.text_metadata_similarity(text_query, item)
            item_hist = self._get_item_hist(item.get("filename", ""), base_dir)
            color_sim = self.color_similarity(q_hist, item_hist)
            loc_sim = self.location_similarity(location, item.get("location", ""))
            time_sim = self.time_similarity(q_ts, item.get("timestamp"))
            loc_time_sim = 0.6 * loc_sim + 0.4 * time_sim
            cat_sim = self.category_similarity(category, item.get("category", ""))

            hybrid_score = (
                w["emb"] * emb_norm
                + w["text_meta"] * text_meta_sim
                + w["color"] * color_sim
                + w["loc_time"] * loc_time_sim
                + w["cat"] * cat_sim
            )
            display_score = min(0.99, max(0.10, hybrid_score))

            if display_score >= 0.72:
                confidence = "High"
            elif display_score >= 0.48:
                confidence = "Medium"
            else:
                confidence = "Low"

            res_item = {
                "rank": 0,
                "similarity": round(display_score, 4),
                "raw_score": round(raw_score, 4),
                "confidence": confidence,
                "signals": {
                    "embedding": round(emb_norm, 3),
                    "text_meta": round(text_meta_sim, 3),
                    "color": round(color_sim, 3),
                    "loc_time": round(loc_time_sim, 3),
                    "category": round(cat_sim, 3),
                },
            }
            for key, val in item.items():
                if key != "hidden_detail":  # Never leak private intake detail in search results
                    res_item[key] = val
            scored_results.append(res_item)

        scored_results.sort(key=lambda x: x["similarity"], reverse=True)
        top_results = scored_results[:top_k]
        for i, r in enumerate(top_results, 1):
            r["rank"] = i
        return top_results

    def score_pair(self, query_item: dict, target_item: dict, base_dir: str = None) -> float:
        """Direct pairwise hybrid similarity between two items (used for proactive matching)."""
        q_fn = query_item.get("filename", "")
        t_fn = target_item.get("filename", "")
        q_path = self._find_image_path(q_fn, base_dir)
        t_path = self._find_image_path(t_fn, base_dir)

        if q_path:
            q_emb = self.get_embedding(q_path)
            is_text = False
        else:
            q_text = f"{query_item.get('category', '')} {query_item.get('description', '')}".strip()
            q_emb = self.get_text_embedding_multi(q_text)
            is_text = True

        if t_path:
            t_emb = self.get_embedding(t_path)
        else:
            t_text = f"{target_item.get('category', '')} {target_item.get('description', '')}".strip()
            t_emb = self.get_text_embedding_multi(t_text)

        raw_score = float(np.dot(q_emb[0], t_emb[0]))
        if is_text:
            emb_norm = min(1.0, max(0.0, (raw_score * 4.0) + 0.10))
        else:
            emb_norm = min(1.0, max(0.0, (raw_score - 0.55) / 0.30))

        q_desc = query_item.get("description", "")
        text_meta_sim = self.text_metadata_similarity(q_desc, target_item)
        color_sim = self.color_similarity(self._get_item_hist(q_fn, base_dir), self._get_item_hist(t_fn, base_dir))
        loc_sim = self.location_similarity(query_item.get("location", ""), target_item.get("location", ""), query_item.get("spot"), target_item.get("spot"))
        time_sim = self.time_similarity(query_item.get("timestamp"), target_item.get("timestamp"))
        cat_sim = self.category_similarity(query_item.get("category", ""), target_item.get("category", ""))

        w = self.weights
        score = (
            w["emb"] * emb_norm
            + w["text_meta"] * text_meta_sim
            + w["color"] * color_sim
            + w["loc_time"] * (0.6 * loc_sim + 0.4 * time_sim)
            + w["cat"] * cat_sim
        )
        return round(min(0.99, max(0.0, score)), 4)

    @staticmethod
    def _find_image_path(filename: str, base_dir: str):
        if not filename or not base_dir:
            return None
        for sub in ("found_items", "lost_items", "registry_items"):
            p = os.path.join(base_dir, sub, filename)
            if os.path.exists(p):
                return p
        return None

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    @_locked
    def save(self, path="./"):
        faiss.write_index(self.index, os.path.join(path, "found_items.index"))
        print("Saved index!")

    def load(self, path="./"):
        file = os.path.join(path, "found_items.index")
        if not os.path.exists(file):
            return
        saved = faiss.read_index(file)
        if not isinstance(saved, faiss.IndexIDMap2):
            # From before vectors carried the id of their item. The start-up then makes them anew, once
            print("The saved index has no item ids, so it is made again")
            return
        self.index = saved
        print(f"Loaded index with {self.index.ntotal} items")

    # ------------------------------------------------------------------
    # Keeping the index and the list of items alike
    # ------------------------------------------------------------------
    def _ids_in_index(self) -> set:
        return set(faiss.vector_to_array(self.index.id_map).tolist())

    def matches_items(self) -> bool:
        """Whether every item has its vector, and no vector is left from an item that is gone."""
        return self.index.ntotal == len(self.metadata) and self._ids_in_index() == {vector_id(i["filename"]) for i in self.metadata}

    @_locked
    def remove_vectors(self, filenames):
        """Takes these items out of the index. No photo is read."""
        ids = np.array([vector_id(f) for f in filenames], dtype="int64")
        if len(ids):
            self.index.remove_ids(ids)
        for filename in filenames:
            self.color_hists.pop(filename, None)

    @_locked
    def remove_items(self, filenames):
        """Takes these items out of the list and the index."""
        gone = set(filenames)
        self.metadata = [i for i in self.metadata if i["filename"] not in gone]
        self.remove_vectors(gone)

    @_locked
    def rebuild_index(self, base_dir):
        """Makes the index match the list of items. Only photos that are not in it yet are read."""
        wanted = {vector_id(i["filename"]): i for i in self.metadata}
        if self.index.ntotal != len(self._ids_in_index()):
            self.index = new_index()  # one item twice: it cannot be told which vector is right
        stale = self._ids_in_index() - wanted.keys()
        if stale:
            self.index.remove_ids(np.array(list(stale), dtype="int64"))
        missing = wanted.keys() - self._ids_in_index()
        for number, item in wanted.items():
            if number in missing:
                self.index.add_with_ids(self._embedding_of(item, base_dir), np.array([number], dtype="int64"))
        print(f"Index matches the {len(self.metadata)} items: {len(stale)} taken out, {len(missing)} added")

    def _embedding_of(self, item, base_dir):
        filename = item.get("filename", "")
        found_path = os.path.join(base_dir, "found_items", filename)
        lost_path = os.path.join(base_dir, "lost_items", filename)
        if os.path.exists(found_path):
            extra_paths = []
            extra_raw = item.get("extra_photos")
            if isinstance(extra_raw, str) and extra_raw.strip():
                try:
                    extra_paths = [os.path.join(base_dir, "found_items", n) for n in json.loads(extra_raw)]
                except Exception:
                    pass
            return self.get_multi_photo_embedding([found_path] + extra_paths)
        if os.path.exists(lost_path):
            return self.get_embedding(lost_path)
        return self.get_text_embedding_multi(f"{item.get('category', '')} {item.get('description', '')}".strip() or "unknown item")
