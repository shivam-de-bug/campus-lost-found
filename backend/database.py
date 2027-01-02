import sqlite3
import os
import hashlib
import json
import secrets
import time

CLAIM_CHECK_SECONDS = 180  # longer than the AI may take for one check


class DatabaseManager:
    def __init__(self, db_path):
        self.db_path = db_path
        self._init_db()

    def get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_columns(self, cursor, table_name, columns_spec):
        """Safely add missing columns to an existing SQLite table."""
        cursor.execute(f"PRAGMA table_info({table_name})")
        existing = {row[1] for row in cursor.fetchall()}
        for col_name, col_def in columns_spec.items():
            if col_name not in existing:
                cursor.execute(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_def}")

    def _init_db(self):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            # Users table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    email TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    salt TEXT NOT NULL,
                    role TEXT NOT NULL,
                    roll_number TEXT,
                    picture TEXT,
                    created_at INTEGER NOT NULL
                )
            """)
            self._ensure_columns(cursor, "users", {"picture": "TEXT"})
            # Items table (found & lost reports)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT UNIQUE NOT NULL,
                    location TEXT NOT NULL,
                    contact TEXT NOT NULL,
                    description TEXT,
                    category TEXT,
                    status TEXT NOT NULL,
                    timestamp INTEGER NOT NULL,
                    reported_by TEXT NOT NULL,
                    claimed_by TEXT,
                    claimed_by_name TEXT,
                    handed_over_by TEXT
                )
            """)
            self._ensure_columns(cursor, "items", {
                "vlm_tags": "TEXT",
                "hidden_detail": "TEXT",
                "extra_photos": "TEXT",
                "time_window": "TEXT",
                "claimed_at": "INTEGER",
                "telegram_chat_id": "TEXT",
                "privacy_blurred": "INTEGER DEFAULT 0",
                "kept_at": "TEXT",  # where staff keep it, e.g. "Gate 1, shelf B"
                # Only while the status is "ready": the claim is approved, the item not yet given
                "pickup_code": "TEXT",
                "ready_at": "INTEGER",
                "ready_claim_id": "INTEGER",
                "held_since": "INTEGER",  # when it last went back to the desk
                "reminded_at": "INTEGER",  # last reminder about it in its present state
                "asked_at": "INTEGER",  # lost reports: "Still missing?" was asked and not answered yet
                "still_missing_at": "INTEGER",  # ... and answered with yes
                "closed_at": "INTEGER",
                "thanked_at": "INTEGER",  # the owner has thanked the finder
                "not_received": "INTEGER",  # 1 while a student still has it: no guard has confirmed it is at the desk
                "handin_asked_at": "INTEGER",  # when that student was last asked to hand it in
                "spot": "TEXT",  # exactly where, if the reporter marked it on the map: "latitude,longitude"
                "visited": "TEXT",  # lost reports: the other places the person went to, as ids "library,canteen"
                "restored_at": "INTEGER",  # when an admin last brought it back from the deleted ones
            })

            # When the collection points are open, as an admin set it. days: "0" is Monday. Open all day if both times are the same
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS desk_hours (
                    place_id TEXT PRIMARY KEY,
                    days TEXT NOT NULL,
                    opens TEXT NOT NULL,
                    closes TEXT NOT NULL
                )
            """)

            # Text-only record of handed-over items, kept for the admin CSV after the item is erased
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS item_archive (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT UNIQUE NOT NULL,
                    description TEXT,
                    category TEXT,
                    location TEXT,
                    contact TEXT,
                    reported_by TEXT,
                    timestamp INTEGER,
                    claimed_by TEXT,
                    claimed_by_name TEXT,
                    handed_over_by TEXT,
                    claimed_at INTEGER,
                    erased_at INTEGER NOT NULL
                )
            """)

            # "claimed" for items handed over, "unclaimed" for items nobody collected
            self._ensure_columns(cursor, "item_archive", {"status": "TEXT DEFAULT 'claimed'"})

            # Items an admin deleted. They can come back for a week, then they are erased
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS deleted_items (
                    filename TEXT PRIMARY KEY,
                    item_json TEXT NOT NULL,
                    deleted_by TEXT NOT NULL,
                    deleted_by_name TEXT,
                    deleted_at INTEGER NOT NULL
                )
            """)

            # What happened to an item, for staff (history.py)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS item_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    action TEXT NOT NULL,
                    text TEXT NOT NULL,
                    detail TEXT,
                    actor_email TEXT,
                    actor_name TEXT,
                    actor_role TEXT,
                    claim_id INTEGER,
                    created_at INTEGER NOT NULL
                )
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_item_log ON item_log (filename)")

            # How an item was just before it was handed over, while that can still be undone.
            # Not in items, because it holds the pickup code
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS handovers (
                    filename TEXT PRIMARY KEY,
                    before_json TEXT NOT NULL,
                    closed_reports_json TEXT NOT NULL,
                    claimed_at INTEGER NOT NULL
                )
            """)

            # VLM response cache
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS vlm_cache (
                    cache_key TEXT PRIMARY KEY,
                    task TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at INTEGER NOT NULL
                )
            """)

            # Belongings Registry with QR Tags
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS registry_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    qr_token TEXT UNIQUE NOT NULL,
                    owner_email TEXT NOT NULL,
                    owner_name TEXT NOT NULL,
                    item_name TEXT NOT NULL,
                    category TEXT,
                    notes TEXT,
                    filename TEXT,
                    vlm_tags TEXT,
                    telegram_chat_id TEXT,
                    scan_count INTEGER DEFAULT 0,
                    created_at INTEGER NOT NULL
                )
            """)

            # Anonymous QR scans / contact relay
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS qr_scans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    qr_token TEXT NOT NULL,
                    finder_message TEXT,
                    finder_location TEXT,
                    finder_contact TEXT,
                    notified INTEGER DEFAULT 0,
                    created_at INTEGER NOT NULL
                )
            """)
            self._ensure_columns(cursor, "qr_scans", {
                "scanner_email": "TEXT",
                "scanner_name": "TEXT",
                "scanner_roll": "TEXT",
            })

            # Agentic Claim Verification sessions
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS claim_verifications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    item_filename TEXT NOT NULL,
                    claimant_email TEXT NOT NULL,
                    claimant_name TEXT NOT NULL,
                    questions_json TEXT NOT NULL,
                    answers_json TEXT,
                    recommendation TEXT DEFAULT 'pending',
                    confidence REAL DEFAULT 0.0,
                    reasoning TEXT,
                    admin_decision TEXT DEFAULT 'pending',
                    decided_by TEXT,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                )
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS claim_checks (
                    item_filename TEXT NOT NULL,
                    claimant_email TEXT NOT NULL,
                    started_at INTEGER NOT NULL,
                    PRIMARY KEY (item_filename, claimant_email)
                )
            """)
            self._ensure_columns(cursor, "claim_verifications", {
                "expected_answers_json": "TEXT",
                "owner_confirmed": "INTEGER",  # after seeing the photo: 1 it is theirs, 0 it is not
            })

            # Proactive notifications & audit log
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS notifications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_email TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    title TEXT NOT NULL,
                    message TEXT NOT NULL,
                    found_filename TEXT,
                    lost_filename TEXT,
                    match_score REAL,
                    is_read INTEGER DEFAULT 0,
                    created_at INTEGER NOT NULL
                )
            """)

            # Telegram chat state & user linking
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS user_telegram (
                    chat_id TEXT PRIMARY KEY,
                    user_email TEXT,
                    state_json TEXT,
                    updated_at INTEGER NOT NULL
                )
            """)

            # Set only when a signed-in user connected the chat with a one-time code. Links made
            # before that existed were never checked, so they count as not connected.
            self._ensure_columns(cursor, "user_telegram", {"verified_at": "INTEGER"})
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS telegram_codes (
                    code_hash TEXT PRIMARY KEY,
                    user_email TEXT NOT NULL,
                    expires_at INTEGER NOT NULL
                )
            """)

            # Campus Chat Messages
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    sender_email TEXT NOT NULL,
                    sender_name TEXT NOT NULL,
                    sender_role TEXT NOT NULL,
                    body TEXT NOT NULL,
                    image_filename TEXT,
                    edited_at INTEGER,
                    is_deleted INTEGER DEFAULT 0,
                    reply_to INTEGER,
                    created_at INTEGER NOT NULL
                )
            """)
            self._ensure_columns(cursor, "chat_messages", {
                "reply_to": "INTEGER",
                "image_filename": "TEXT",
                "edited_at": "INTEGER",
                "is_deleted": "INTEGER DEFAULT 0",
            })
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_chat_thread ON chat_messages (thread_id)")

            # How far each person has read a chat
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS chat_seen (
                    thread_id TEXT NOT NULL,
                    user_email TEXT NOT NULL,
                    role TEXT NOT NULL,
                    last_id INTEGER NOT NULL,
                    PRIMARY KEY (thread_id, user_email)
                )
            """)

            # Browsers that asked for notifications
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS push_subscriptions (
                    endpoint TEXT PRIMARY KEY,
                    user_email TEXT NOT NULL,
                    p256dh TEXT NOT NULL,
                    auth TEXT NOT NULL,
                    created_at INTEGER NOT NULL
                )
            """)

            # "Tell me when a wallet, or anything from the Library, is found". An empty text means any
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS watches (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_email TEXT NOT NULL,
                    what TEXT NOT NULL,
                    place_id TEXT NOT NULL,
                    created_at INTEGER NOT NULL
                )
            """)

            # Notes of deleted messages that somebody removed from their own view
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS chat_hidden (
                    user_email TEXT NOT NULL,
                    msg_id INTEGER NOT NULL,
                    PRIMARY KEY (user_email, msg_id)
                )
            """)

            # On-Demand Translation Cache (e.g. English -> Hinglish)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS translation_cache (
                    cache_key TEXT PRIMARY KEY,
                    target_lang TEXT NOT NULL,
                    source_text TEXT NOT NULL,
                    translated_text TEXT NOT NULL,
                    created_at INTEGER NOT NULL
                )
            """)

            # Lost Item Finder Tips (Anti-abuse owner-gated connect flow)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS lost_tips (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    lost_filename TEXT NOT NULL,
                    finder_email TEXT NOT NULL,
                    finder_name TEXT NOT NULL,
                    owner_email TEXT NOT NULL,
                    handoff_type TEXT NOT NULL,
                    note TEXT NOT NULL,
                    proof_filename TEXT,
                    status TEXT NOT NULL DEFAULT 'pending',
                    chat_thread_id TEXT,
                    created_at INTEGER NOT NULL
                )
            """)

            conn.commit()

    def migrate_from_json(self, users_file, metadata_file):
        """Migrate existing data from JSON if the DB is empty."""
        with self.get_connection() as conn:
            cursor = conn.cursor()

            cursor.execute("SELECT COUNT(*) FROM users")
            if cursor.fetchone()[0] == 0 and os.path.exists(users_file):
                print("Migrating users from JSON to SQLite...")
                with open(users_file, "r") as f:
                    try:
                        users = json.load(f)
                        for u in users:
                            cursor.execute("""
                                INSERT INTO users (name, email, password_hash, salt, role, roll_number, created_at)
                                VALUES (?, ?, ?, ?, ?, ?, ?)
                            """, (u["name"], u["email"], u["password_hash"], u["salt"], u["role"], u.get("roll_number", "N/A"), u["created_at"]))
                    except Exception as e:
                        print(f"Error migrating users: {e}")

            cursor.execute("SELECT COUNT(*) FROM items")
            if cursor.fetchone()[0] == 0 and os.path.exists(metadata_file):
                print("Migrating items from JSON to SQLite...")
                with open(metadata_file, "r") as f:
                    try:
                        items = json.load(f)
                        cursor.execute("SELECT filename FROM item_archive UNION SELECT filename FROM deleted_items")
                        erased = {row[0] for row in cursor.fetchall()}
                        for i in items:
                            if i["filename"] in erased:
                                continue
                            cursor.execute("""
                                INSERT INTO items (filename, location, contact, description, category, status, timestamp, reported_by, claimed_by, claimed_by_name, handed_over_by)
                                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """, (
                                i["filename"], i["location"], i["contact"], i.get("description", ""), i.get("category", ""),
                                i.get("status", "held"), i.get("timestamp", int(time.time())), i.get("reported_by", "anonymous"),
                                i.get("claimed_by"), i.get("claimed_by_name"), i.get("handed_over_by")
                            ))
                    except Exception as e:
                        print(f"Error migrating items: {e}")

            conn.commit()

    # --- User operations ---
    def get_users(self):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM users")
            return [dict(row) for row in cursor.fetchall()]

    def get_user_by_email(self, email):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM users WHERE email = ?", (email,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def add_user(self, user_dict):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO users (name, email, password_hash, salt, role, roll_number, picture, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                user_dict["name"],
                user_dict["email"],
                user_dict["password_hash"],
                user_dict["salt"],
                user_dict["role"],
                user_dict["roll_number"],
                user_dict.get("picture", ""),
                user_dict["created_at"],
            ))
            conn.commit()

    def update_user_picture(self, email: str, picture: str):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("UPDATE users SET picture = ? WHERE email = ?", (picture, email))
            conn.commit()

    # --- Staff (guards and admins) ---
    def make_staff(self, email, role, password_hash, salt):
        """Turns an existing account into staff. Its old password is replaced: anyone could once
        register any address, so only the owner's Google sign-in may be trusted from here on."""
        with self.get_connection() as conn:
            conn.execute(
                "UPDATE users SET role = ?, password_hash = ?, salt = ? WHERE email = ?",
                (role, password_hash, salt, email),
            )
            conn.commit()

    def remove_staff(self, user_id):
        """Deletes a guard or admin account. Returns False if there is none, or it is the last admin."""
        with self.get_connection() as conn:
            cursor = conn.execute("""
                DELETE FROM users WHERE id = ? AND role IN ('guard', 'admin')
                AND (role != 'admin' OR (SELECT COUNT(*) FROM users WHERE role = 'admin') > 1)
            """, (user_id,))
            conn.commit()
            return cursor.rowcount > 0

    # --- Item operations ---
    def get_items(self):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM items ORDER BY id ASC")
            return [dict(row) for row in cursor.fetchall()]

    def get_item_by_filename(self, filename):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM items WHERE filename = ?", (filename,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def add_item(self, item_dict):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            vlm_tags = item_dict.get("vlm_tags")
            if isinstance(vlm_tags, dict):
                vlm_tags = json.dumps(vlm_tags)
            extra_photos = item_dict.get("extra_photos")
            if isinstance(extra_photos, list):
                extra_photos = json.dumps(extra_photos)

            cursor.execute("""
                INSERT INTO items (
                    filename, location, contact, description, category, status,
                    timestamp, reported_by, claimed_by, claimed_by_name, handed_over_by,
                    vlm_tags, hidden_detail, extra_photos, time_window, claimed_at,
                    telegram_chat_id, privacy_blurred, kept_at, not_received, spot, visited
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                item_dict["filename"], item_dict["location"], item_dict["contact"],
                item_dict.get("description", ""), item_dict.get("category", ""),
                item_dict.get("status", "held"), item_dict.get("timestamp", int(time.time())),
                item_dict.get("reported_by", "anonymous"), item_dict.get("claimed_by"),
                item_dict.get("claimed_by_name"), item_dict.get("handed_over_by"),
                vlm_tags, item_dict.get("hidden_detail"), extra_photos,
                item_dict.get("time_window"), item_dict.get("claimed_at"),
                item_dict.get("telegram_chat_id"), int(item_dict.get("privacy_blurred", 0)),
                item_dict.get("kept_at"), int(item_dict.get("not_received") or 0), item_dict.get("spot"), item_dict.get("visited")
            ))
            conn.commit()

    def update_item_status(self, filename, status, claimed_by, claimed_by_name, handed_over_by):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            now = int(time.time())
            cursor.execute("""
                UPDATE items
                SET status = ?, claimed_by = ?, claimed_by_name = ?, handed_over_by = ?,
                    claimed_at = COALESCE(?, claimed_at), held_since = COALESCE(?, held_since),
                    pickup_code = NULL, ready_at = NULL, ready_claim_id = NULL, reminded_at = NULL
                WHERE filename = ?
            """, (status, claimed_by, claimed_by_name, handed_over_by,
                  now if status == "claimed" else None, now if status == "held" else None, filename))
            conn.commit()
            return cursor.rowcount > 0

    def make_ready(self, filename, claim_id, email, name, code, only_held):
        """Keeps the item for this person until staff give it to them. Returns False if it is lost,
        already kept for someone, or (only_held) not simply at the desk any more."""
        allowed = "COALESCE(status, 'held') IN ('held', '')" if only_held else "status NOT IN ('lost', 'resolved', 'ready')"
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(f"""
                UPDATE items
                SET status = 'ready', claimed_by = ?, claimed_by_name = ?, handed_over_by = NULL,
                    pickup_code = ?, ready_at = ?, ready_claim_id = ?, reminded_at = NULL
                WHERE filename = ? AND {allowed}
            """, (email, name, code, int(time.time()), claim_id, filename))
            conn.commit()
            return cursor.rowcount > 0

    def set_item_times(self, filename, **times):
        """Sets reminded_at, asked_at, still_missing_at, thanked_at or handin_asked_at."""
        if not times.keys() <= {"reminded_at", "asked_at", "still_missing_at", "thanked_at", "handin_asked_at"}:
            raise ValueError("Unknown column")
        with self.get_connection() as conn:
            conn.execute(f"UPDATE items SET {', '.join(f'{k} = ?' for k in times)} WHERE filename = ?", (*times.values(), filename))

    def mark_received(self, filename):
        """A guard has the item now. Its waiting times count from here. False if they had it already."""
        now = int(time.time())
        with self.get_connection() as conn:
            changed = conn.execute("""
                UPDATE items SET not_received = 0, held_since = ?, reminded_at = NULL,
                    ready_at = CASE WHEN status = 'ready' THEN ? ELSE ready_at END
                WHERE filename = ? AND not_received = 1
            """, (now, now, filename)).rowcount > 0
            if changed:  # alerts that are no longer true
                conn.execute("DELETE FROM notifications WHERE found_filename = ? AND title IN ('Please hand in the item', 'Claim approved')", (filename,))
            return changed

    def close_lost_report(self, filename, now):
        with self.get_connection() as conn:
            return conn.execute(
                "UPDATE items SET status = 'resolved', asked_at = NULL, closed_at = ? WHERE filename = ? AND status = 'lost'", (now, filename)
            ).rowcount > 0

    def set_kept_at(self, filename, kept_at):
        with self.get_connection() as conn:
            conn.execute("UPDATE items SET kept_at = ? WHERE filename = ?", (kept_at, filename))
            conn.commit()

    def update_item_details(self, filename, changes):
        """Saves the reporter's corrections."""
        with self.get_connection() as conn:
            conn.execute(
                "UPDATE items SET description = ?, location = ?, contact = ?, category = ?, time_window = ?, spot = ? WHERE filename = ?",
                (changes["description"], changes["location"], changes["contact"], changes["category"], changes["time_window"], changes["spot"], filename),
            )

    def get_desk_hours(self):
        with self.get_connection() as conn:
            return {r["place_id"]: {k: r[k] for k in ("days", "opens", "closes")} for r in conn.execute("SELECT * FROM desk_hours")}

    def set_desk_hours(self, place_ids, days, opens, closes):
        """Without days the hours are not known any more."""
        with self.get_connection() as conn:
            for place_id in place_ids:
                conn.execute("DELETE FROM desk_hours WHERE place_id = ?", (place_id,))
                if days:
                    conn.execute("INSERT INTO desk_hours (place_id, days, opens, closes) VALUES (?, ?, ?, ?)", (place_id, days, opens, closes))

    def resolve_lost_requests(self, student_email, category):
        """Closes the student's lost reports in this category and returns their filenames."""
        with self.get_connection() as conn:
            rows = conn.execute("""
                SELECT filename FROM items
                WHERE reported_by = ? AND status = 'lost'
                  AND LOWER(COALESCE(NULLIF(category, ''), 'Others')) = LOWER(COALESCE(NULLIF(?, ''), 'Others'))
            """, (student_email, category)).fetchall()
            names = [row[0] for row in rows]
            conn.executemany("UPDATE items SET status = 'resolved', asked_at = NULL, closed_at = ? WHERE filename = ?", [(int(time.time()), n) for n in names])
            conn.commit()
            return names

    def delete_item(self, filename):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM item_log WHERE filename = ?", (filename,))
            cursor.execute("DELETE FROM items WHERE filename = ?", (filename,))
            conn.commit()
            return cursor.rowcount > 0

    # --- Deleted items that can still come back ---
    def put_in_deleted(self, filename, user):
        """Moves an item out of every list. Returns False if it is not there."""
        with self.get_connection() as conn:
            row = conn.execute("SELECT * FROM items WHERE filename = ?", (filename,)).fetchone()
            if not row:
                return False
            conn.execute("INSERT OR REPLACE INTO deleted_items VALUES (?, ?, ?, ?, ?)",
                         (filename, json.dumps(dict(row)), user["email"], user.get("name"), int(time.time())))
            conn.execute("DELETE FROM items WHERE filename = ?", (filename,))
            return True

    def get_deleted_items(self):
        with self.get_connection() as conn:
            rows = conn.execute("SELECT * FROM deleted_items ORDER BY deleted_at DESC").fetchall()
            return [{**dict(r), "item": json.loads(r["item_json"])} for r in rows]

    def restore_item(self, filename):
        """Returns False if it is not among the deleted ones (any more)."""
        with self.get_connection() as conn:
            row = conn.execute("SELECT item_json FROM deleted_items WHERE filename = ?", (filename,)).fetchone()
            if not row:
                return False
            # A new id: the search index has it last too, and both must be in the same order
            item = {**json.loads(row[0]), "restored_at": int(time.time())}
            item.pop("id", None)
            conn.execute(f"INSERT INTO items ({', '.join(item)}) VALUES ({', '.join('?' * len(item))})", tuple(item.values()))
            conn.execute("DELETE FROM deleted_items WHERE filename = ?", (filename,))
            return True

    def forget_deleted_item(self, filename):
        with self.get_connection() as conn:
            conn.execute("DELETE FROM deleted_items WHERE filename = ?", (filename,))
            conn.execute("DELETE FROM item_log WHERE filename = ?", (filename,))

    # --- What happened to an item ---
    def add_log(self, filename, action, text, detail, email, name, role, claim_id):
        with self.get_connection() as conn:
            conn.execute("""
                INSERT INTO item_log (filename, action, text, detail, actor_email, actor_name, actor_role, claim_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (filename, action, text, detail, email, name, role, claim_id, int(time.time())))

    def get_log(self, filename):
        with self.get_connection() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM item_log WHERE filename = ? ORDER BY id DESC", (filename,))]

    # --- Undoing a handover ---
    BEFORE_HANDOVER = ("status", "claimed_by", "claimed_by_name", "handed_over_by", "claimed_at", "held_since",
                       "pickup_code", "ready_at", "ready_claim_id", "reminded_at", "thanked_at")

    def remember_handover(self, before, closed_reports):
        """After a handover: what the item was like, to go back to."""
        with self.get_connection() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO handovers (filename, before_json, closed_reports_json, claimed_at)
                SELECT filename, ?, ?, claimed_at FROM items WHERE filename = ? AND status = 'claimed'
            """, (json.dumps({k: before.get(k) for k in self.BEFORE_HANDOVER}), json.dumps(closed_reports), before["filename"]))

    def get_handover_times(self, since):
        with self.get_connection() as conn:
            return {r[0]: r[1] for r in conn.execute("SELECT filename, claimed_at FROM handovers WHERE claimed_at > ?", (since,))}

    def undo_handover(self, filename, since):
        """Puts the item back as it was. Returns the lost reports that are open again, or None if
        it was handed over before `since` or has changed in the meantime."""
        with self.get_connection() as conn:
            row = conn.execute("SELECT * FROM handovers WHERE filename = ? AND claimed_at > ?", (filename, since)).fetchone()
            if not row:
                return None
            before = json.loads(row["before_json"])
            changed = conn.execute(
                f"UPDATE items SET {', '.join(f'{k} = ?' for k in before)} WHERE filename = ? AND status = 'claimed' AND claimed_at = ?",
                (*before.values(), filename, row["claimed_at"]),
            ).rowcount
            if not changed:
                return None
            conn.execute("DELETE FROM handovers WHERE filename = ?", (filename,))
            reports = json.loads(row["closed_reports_json"])
            conn.executemany("UPDATE items SET status = 'lost', closed_at = NULL WHERE filename = ? AND status = 'resolved'", [(r,) for r in reports])
            return reports

    def forget_handovers(self, before):
        with self.get_connection() as conn:
            conn.execute("DELETE FROM handovers WHERE claimed_at <= ?", (before,))

    def start_erase_timer(self, filename, claimed_at):
        """For handed-over items that predate claimed_at: count the two weeks from now."""
        with self.get_connection() as conn:
            conn.execute("UPDATE items SET claimed_at = ? WHERE filename = ? AND claimed_at IS NULL", (claimed_at, filename))
            conn.commit()

    def has_open_reclaim(self, filename, claimed_at):
        """True if someone claimed the item after its handover and staff have not decided yet."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT 1 FROM claim_verifications
                WHERE item_filename = ? AND updated_at > ? AND admin_decision = 'pending'
                  AND recommendation NOT IN ('pending', 'reject')
                LIMIT 1
            """, (filename, claimed_at))
            return cursor.fetchone() is not None

    def has_live_claim(self, filename, approved_since):
        """True if a claim on an unclaimed item waits for staff, or the AI approved one after
        approved_since and the owner may still be on the way to collect it."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT 1 FROM claim_verifications
                WHERE item_filename = ? AND (
                    (admin_decision = 'pending' AND recommendation NOT IN ('pending', 'reject'))
                    OR (admin_decision = 'auto_approved' AND updated_at > ?)
                )
                LIMIT 1
            """, (filename, approved_since))
            return cursor.fetchone() is not None

    def archive_and_erase_item(self, filename, claimed_at, erased_at):
        """Moves an item to the text archive and erases the rest, in one transaction. claimed_at is
        None for an item nobody collected. Returns False if the item changed (claimed, disputed,
        handed over again) in the meantime."""
        unchanged = "status = 'claimed' AND claimed_at = ?" if claimed_at else "COALESCE(status, 'held') IN ('held', '') AND ? IS NULL"
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(f"""
                INSERT OR REPLACE INTO item_archive (
                    filename, description, category, location, contact, reported_by, timestamp,
                    claimed_by, claimed_by_name, handed_over_by, claimed_at, erased_at, status
                )
                SELECT filename, description, category, location, contact, reported_by, timestamp,
                       claimed_by, claimed_by_name, handed_over_by, claimed_at, ?, ?
                FROM items WHERE filename = ? AND {unchanged}
            """, (erased_at, "claimed" if claimed_at else "unclaimed", filename, claimed_at))
            if cursor.rowcount != 1:
                conn.rollback()
                return False
            cursor.execute("DELETE FROM items WHERE filename = ?", (filename,))
            cursor.execute("DELETE FROM claim_verifications WHERE item_filename = ?", (filename,))
            cursor.execute("DELETE FROM notifications WHERE found_filename = ?", (filename,))
            cursor.execute("DELETE FROM item_log WHERE filename = ?", (filename,))
            conn.commit()
            return True

    def get_item_archive(self):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM item_archive ORDER BY COALESCE(claimed_at, erased_at) DESC")
            return [dict(row) for row in cursor.fetchall()]

    def delete_items_by_filenames(self, filenames):
        if not filenames:
            return
        with self.get_connection() as conn:
            cursor = conn.cursor()
            placeholders = ','.join('?' for _ in filenames)
            cursor.execute(f"DELETE FROM items WHERE filename IN ({placeholders})", tuple(filenames))
            conn.commit()

    # --- VLM Cache ---
    def get_vlm_cache(self, cache_key):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT response_json FROM vlm_cache WHERE cache_key = ?", (cache_key,))
            row = cursor.fetchone()
            return json.loads(row[0]) if row else None

    def set_vlm_cache(self, cache_key, task, response_data):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO vlm_cache (cache_key, task, response_json, created_at)
                VALUES (?, ?, ?, ?)
            """, (cache_key, task, json.dumps(response_data), int(time.time())))
            conn.commit()

    # --- Belongings Registry & QR ---
    def add_registry_item(self, item_dict):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            vlm_tags = item_dict.get("vlm_tags")
            if isinstance(vlm_tags, dict):
                vlm_tags = json.dumps(vlm_tags)
            cursor.execute("""
                INSERT INTO registry_items (
                    qr_token, owner_email, owner_name, item_name, category,
                    notes, filename, vlm_tags, telegram_chat_id, scan_count, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
            """, (
                item_dict["qr_token"], item_dict["owner_email"], item_dict["owner_name"],
                item_dict["item_name"], item_dict.get("category", ""),
                item_dict.get("notes", ""), item_dict.get("filename"),
                vlm_tags, item_dict.get("telegram_chat_id"),
                item_dict.get("created_at", int(time.time()))
            ))
            conn.commit()

    def get_registry_items(self, owner_email=None):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            if owner_email:
                cursor.execute("SELECT * FROM registry_items WHERE owner_email = ? ORDER BY created_at DESC", (owner_email,))
            else:
                cursor.execute("SELECT * FROM registry_items ORDER BY created_at DESC")
            return [dict(row) for row in cursor.fetchall()]

    def get_registry_by_token(self, qr_token):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM registry_items WHERE qr_token = ?", (qr_token,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def delete_registry_item(self, qr_token, owner_email):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM registry_items WHERE qr_token = ? AND owner_email = ?", (qr_token, owner_email))
            conn.commit()
            return cursor.rowcount > 0

    def record_qr_scan(self, qr_token, finder_message, finder_location, finder_contact, notified=0, scanner_email=None, scanner_name=None, scanner_roll=None):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("UPDATE registry_items SET scan_count = scan_count + 1 WHERE qr_token = ?", (qr_token,))
            cursor.execute("""
                INSERT INTO qr_scans (qr_token, finder_message, finder_location, finder_contact, notified, created_at, scanner_email, scanner_name, scanner_roll)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (qr_token, finder_message, finder_location, finder_contact, notified, int(time.time()), scanner_email, scanner_name, scanner_roll))
            conn.commit()

    def add_message_to_scan(self, qr_token, scanner_email, since, message, location, contact):
        """The scanner wrote to the owner: that belongs to their scan from a moment ago, so that one
        visit is one line. Returns False if there is no such scan."""
        with self.get_connection() as conn:
            return conn.execute("""
                UPDATE qr_scans SET finder_message = ?, finder_location = ?, finder_contact = ?, notified = 1
                WHERE id = (SELECT MAX(id) FROM qr_scans WHERE qr_token = ? AND scanner_email = ? AND notified = 0 AND created_at > ?)
            """, (message, location, contact, qr_token, scanner_email, since)).rowcount > 0

    def get_qr_scans(self, qr_token=None):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            if qr_token:
                cursor.execute("SELECT * FROM qr_scans WHERE qr_token = ? ORDER BY created_at DESC", (qr_token,))
            else:
                cursor.execute("SELECT * FROM qr_scans ORDER BY created_at DESC")
            return [dict(row) for row in cursor.fetchall()]

    # --- Agentic Claim Verification ---
    def begin_claim_check(self, item_filename, claimant_email):
        """Takes the one place for checking this person's answers about this item, in a single
        statement, so two requests at the same moment cannot both have it. False if it is taken.
        One left behind by a crash is free again after CLAIM_CHECK_SECONDS."""
        now = int(time.time())
        with self.get_connection() as conn:
            return conn.execute("""
                INSERT INTO claim_checks (item_filename, claimant_email, started_at) VALUES (?, ?, ?)
                ON CONFLICT(item_filename, claimant_email) DO UPDATE SET started_at = excluded.started_at
                WHERE claim_checks.started_at <= ?
            """, (item_filename, claimant_email.strip().lower(), now, now - CLAIM_CHECK_SECONDS)).rowcount > 0

    def end_claim_check(self, item_filename, claimant_email):
        with self.get_connection() as conn:
            conn.execute("DELETE FROM claim_checks WHERE item_filename = ? AND claimant_email = ?",
                         (item_filename, claimant_email.strip().lower()))

    def create_claim_verification(self, data):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            now = int(time.time())
            cursor.execute("""
                INSERT INTO claim_verifications (
                    item_filename, claimant_email, claimant_name, questions_json,
                    recommendation, confidence, reasoning, admin_decision, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, 'pending', 0.0, '', 'pending', ?, ?)
            """, (
                data["item_filename"], data["claimant_email"], data["claimant_name"],
                json.dumps(data["questions"]), now, now
            ))
            conn.commit()
            return cursor.lastrowid

    def update_claim_evaluation(self, claim_id, answers, recommendation, confidence, reasoning, expected_answers=None):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE claim_verifications
                SET answers_json = ?, recommendation = ?, confidence = ?, reasoning = ?, expected_answers_json = ?, updated_at = ?
                WHERE id = ?
            """, (json.dumps(answers), recommendation, confidence, reasoning, json.dumps(expected_answers or []), int(time.time()), claim_id))
            conn.commit()
            return cursor.rowcount > 0

    def set_claim_questions(self, claim_id, questions):
        with self.get_connection() as conn:
            conn.execute("UPDATE claim_verifications SET questions_json = ?, updated_at = ? WHERE id = ?",
                         (json.dumps(questions), int(time.time()), claim_id))

    def decide_claim(self, claim_id, decision, admin_email):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE claim_verifications
                SET admin_decision = ?, decided_by = ?, updated_at = ?
                WHERE id = ?
            """, (decision, admin_email, int(time.time()), claim_id))
            conn.commit()
            return cursor.rowcount > 0

    def confirm_claim(self, claim_id, is_mine, claimant_email):
        """Saves whether the claimant recognised the item in its photo. "No" also closes the claim.
        Returns False if that was answered already or staff have decided in the meantime."""
        close = "" if is_mine else ", admin_decision = 'rejected', decided_by = ?"
        now = int(time.time())
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(f"""
                UPDATE claim_verifications SET owner_confirmed = ?, updated_at = ?{close}
                WHERE id = ? AND owner_confirmed IS NULL AND admin_decision IN ('pending', 'auto_approved')
            """, (int(is_mine), now, *(() if is_mine else (claimant_email,)), claim_id))
            conn.commit()
            return cursor.rowcount > 0

    def get_claim_verification(self, claim_id):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM claim_verifications WHERE id = ?", (claim_id,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def get_claim_verifications(self, item_filename=None, claimant_email=None):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            if item_filename:
                cursor.execute("SELECT * FROM claim_verifications WHERE item_filename = ? ORDER BY created_at DESC", (item_filename,))
            elif claimant_email:
                cursor.execute("SELECT * FROM claim_verifications WHERE claimant_email = ? ORDER BY created_at DESC", (claimant_email,))
            else:
                cursor.execute("SELECT * FROM claim_verifications ORDER BY created_at DESC")
            return [dict(row) for row in cursor.fetchall()]

    # --- Notifications ---
    def add_notification(self, user_email, channel, title, message, found_filename=None, lost_filename=None, match_score=None):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO notifications (user_email, channel, title, message, found_filename, lost_filename, match_score, is_read, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
            """, (user_email, channel, title, message, found_filename, lost_filename, match_score, int(time.time())))
            conn.commit()
            return cursor.lastrowid

    def get_notifications(self, user_email):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM notifications WHERE LOWER(user_email) = LOWER(?) AND channel = 'in_app' ORDER BY created_at DESC, id DESC LIMIT 50", (user_email,))
            return [dict(row) for row in cursor.fetchall()]

    def mark_notification_read(self, notif_id, user_email):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("UPDATE notifications SET is_read = 1 WHERE id = ? AND LOWER(user_email) = LOWER(?)", (notif_id, user_email))
            conn.commit()
            return cursor.rowcount > 0

    def delete_notification(self, notif_id, user_email):
        with self.get_connection() as conn:
            return conn.execute(
                "DELETE FROM notifications WHERE id = ? AND LOWER(user_email) = LOWER(?)", (notif_id, user_email)
            ).rowcount > 0

    def delete_code_alerts(self, filename):
        """Alerts with a pickup code, once that code no longer works."""
        with self.get_connection() as conn:
            conn.execute("DELETE FROM notifications WHERE found_filename = ? AND title IN ('Ready to collect', 'Reminder: collect your item')", (filename,))

    def delete_collected_alerts(self, filename):
        """After a handover was undone: nobody has collected the item after all."""
        with self.get_connection() as conn:
            conn.execute("DELETE FROM notifications WHERE found_filename = ? AND title IN ('Your find is back with its owner', 'Item collected')", (filename,))

    def delete_all_notifications(self, user_email):
        with self.get_connection() as conn:
            conn.execute("DELETE FROM notifications WHERE LOWER(user_email) = LOWER(?) AND channel = 'in_app'", (user_email,))

    # --- Telegram State ---
    def get_telegram_user(self, chat_id):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM user_telegram WHERE chat_id = ?", (str(chat_id),))
            row = cursor.fetchone()
            return dict(row) if row else None

    def get_chat_id_by_email(self, email):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT chat_id FROM user_telegram WHERE LOWER(user_email) = LOWER(?) AND verified_at IS NOT NULL",
                (email,),
            )
            row = cursor.fetchone()
            return row[0] if row else None

    def set_telegram_state(self, chat_id, state_dict):
        """Saves where a connected chat is in a conversation."""
        with self.get_connection() as conn:
            conn.execute(
                "UPDATE user_telegram SET state_json = ?, updated_at = ? WHERE chat_id = ?",
                (json.dumps(state_dict), int(time.time()), str(chat_id)),
            )
            conn.commit()

    @staticmethod
    def _telegram_code_hash(code):
        return hashlib.sha256((code or "").strip().upper().encode()).hexdigest()

    def create_telegram_code(self, user_email, valid_seconds):
        """New one-time code; replaces any earlier one for this account. Only its hash is stored."""
        code = "".join(secrets.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(12))
        now = int(time.time())
        with self.get_connection() as conn:
            conn.execute("DELETE FROM telegram_codes WHERE LOWER(user_email) = LOWER(?) OR expires_at < ?", (user_email, now))
            conn.execute(
                "INSERT INTO telegram_codes (code_hash, user_email, expires_at) VALUES (?, ?, ?)",
                (self._telegram_code_hash(code), user_email, now + valid_seconds),
            )
            conn.commit()
        return code

    def connect_telegram(self, chat_id, code):
        """Uses up a code and connects the chat. Returns the account's email, or None if the code is
        wrong, used or expired. An account has one chat at a time."""
        now = int(time.time())
        with self.get_connection() as conn:
            cursor = conn.cursor()
            code_hash = self._telegram_code_hash(code)
            cursor.execute("SELECT user_email FROM telegram_codes WHERE code_hash = ? AND expires_at >= ?", (code_hash, now))
            row = cursor.fetchone()
            cursor.execute("DELETE FROM telegram_codes WHERE code_hash = ?", (code_hash,))
            if not row or cursor.rowcount != 1:
                conn.commit()
                return None
            email = row["user_email"]
            cursor.execute("DELETE FROM user_telegram WHERE chat_id = ? OR LOWER(user_email) = LOWER(?)", (str(chat_id), email))
            cursor.execute(
                "INSERT INTO user_telegram (chat_id, user_email, state_json, updated_at, verified_at) VALUES (?, ?, '{}', ?, ?)",
                (str(chat_id), email, now, now),
            )
            conn.commit()
            return email

    def unlink_telegram_email(self, user_email):
        with self.get_connection() as conn:
            conn.execute("DELETE FROM user_telegram WHERE LOWER(user_email) = LOWER(?)", (user_email,))
            conn.execute("DELETE FROM telegram_codes WHERE LOWER(user_email) = LOWER(?)", (user_email,))
            conn.commit()

    # --- Chat Messages ---
    def add_chat_message(self, thread_id, sender_email, sender_name, sender_role, body, image_filename=None, reply_to=None):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            now = int(time.time())
            cursor.execute("""
                INSERT INTO chat_messages (thread_id, sender_email, sender_name, sender_role, body, image_filename, edited_at, is_deleted, reply_to, created_at)
                VALUES (?, ?, ?, ?, ?, ?, NULL, 0, ?, ?)
            """, (thread_id, sender_email, sender_name, sender_role, body, image_filename, reply_to, now))
            conn.commit()
            return cursor.lastrowid

    def get_chat_message(self, msg_id):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM chat_messages WHERE id = ?", (msg_id,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def update_chat_message(self, msg_id, new_body):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE chat_messages SET body = ?, edited_at = ? WHERE id = ? AND COALESCE(is_deleted, 0) = 0",
                (new_body, int(time.time()), msg_id),
            )
            conn.commit()
            return cursor.rowcount > 0

    def delete_chat_message(self, msg_id):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE chat_messages SET is_deleted = 1, body = '', image_filename = NULL WHERE id = ?",
                (msg_id,),
            )
            conn.commit()
            return cursor.rowcount > 0

    def set_chat_seen(self, thread_id, user_email, role, last_id):
        with self.get_connection() as conn:
            conn.execute("""
                INSERT INTO chat_seen (thread_id, user_email, role, last_id) VALUES (?, ?, ?, ?)
                ON CONFLICT (thread_id, user_email) DO UPDATE SET role = excluded.role, last_id = MAX(last_id, excluded.last_id)
            """, (thread_id, user_email, role, last_id))
            conn.commit()

    def get_chat_seen(self, thread_id):
        with self.get_connection() as conn:
            return [dict(r) for r in conn.execute("SELECT user_email, role, last_id FROM chat_seen WHERE thread_id = ?", (thread_id,))]

    def save_push_subscription(self, endpoint, user_email, p256dh, auth):
        """A browser belongs to whoever signed in on it last."""
        with self.get_connection() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO push_subscriptions (endpoint, user_email, p256dh, auth, created_at) VALUES (?, ?, ?, ?, ?)",
                (endpoint, user_email, p256dh, auth, int(time.time())),
            )
            conn.commit()

    def get_push_subscriptions(self, user_email):
        with self.get_connection() as conn:
            rows = conn.execute("SELECT * FROM push_subscriptions WHERE LOWER(user_email) = LOWER(?)", (user_email,))
            return [dict(r) for r in rows]

    def delete_push_subscription(self, endpoint, user_email=None):
        with self.get_connection() as conn:
            conn.execute(
                "DELETE FROM push_subscriptions WHERE endpoint = ? AND (? IS NULL OR LOWER(user_email) = LOWER(?))",
                (endpoint, user_email, user_email),
            )
            conn.commit()

    def add_watch(self, user_email, what, place_id, most):
        """Returns its id, the id of the same one if there is one already, or None if the person has `most`."""
        with self.get_connection() as conn:
            own = conn.execute("SELECT * FROM watches WHERE LOWER(user_email) = LOWER(?)", (user_email,)).fetchall()
            same = next((w["id"] for w in own if w["what"].lower() == what.lower() and w["place_id"] == place_id), None)
            if same or len(own) >= most:
                return same
            return conn.execute(
                "INSERT INTO watches (user_email, what, place_id, created_at) VALUES (?, ?, ?, ?)", (user_email, what, place_id, int(time.time()))
            ).lastrowid

    def get_watches(self, user_email=None):
        with self.get_connection() as conn:
            return [dict(r) for r in conn.execute(
                "SELECT * FROM watches WHERE ? IS NULL OR LOWER(user_email) = LOWER(?) ORDER BY id", (user_email, user_email))]

    def delete_watch(self, watch_id, user_email):
        with self.get_connection() as conn:
            return conn.execute("DELETE FROM watches WHERE id = ? AND LOWER(user_email) = LOWER(?)", (watch_id, user_email)).rowcount > 0

    def hide_chat_messages(self, user_email, msg_ids):
        with self.get_connection() as conn:
            conn.executemany(
                "INSERT OR IGNORE INTO chat_hidden (user_email, msg_id) VALUES (?, ?)",
                [(user_email, msg_id) for msg_id in msg_ids],
            )
            conn.commit()

    def get_hidden_chat_ids(self, user_email):
        with self.get_connection() as conn:
            rows = conn.execute("SELECT msg_id FROM chat_hidden WHERE user_email = ?", (user_email,))
            return {row["msg_id"] for row in rows}

    def get_translation(self, cache_key):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT translated_text FROM translation_cache WHERE cache_key = ?", (cache_key,))
            row = cursor.fetchone()
            return row["translated_text"] if row else None

    def save_translation(self, cache_key, target_lang, source_text, translated_text):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT OR REPLACE INTO translation_cache (cache_key, target_lang, source_text, translated_text, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (cache_key, target_lang, source_text, translated_text, int(time.time())),
            )
            conn.commit()

    def clear_all_data(self):
        """Remove all operational site data while preserving user accounts."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            for table in (
                "items",
                "item_archive",
                "item_log",
                "deleted_items",
                "handovers",
                "vlm_cache",
                "registry_items",
                "qr_scans",
                "claim_verifications",
                "claim_checks",
                "notifications",
                "chat_messages",
                "chat_hidden",
                "chat_seen",
                "watches",
            ):
                cursor.execute(f"DELETE FROM {table}")
            conn.commit()

    def get_chat_messages(self, thread_id):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM chat_messages WHERE thread_id = ? ORDER BY created_at ASC, id ASC", (thread_id,))
            return [dict(row) for row in cursor.fetchall()]

    def get_chat_threads(self, user_email, role):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            if role == "guard":
                cursor.execute("""
                    SELECT thread_id, MAX(created_at) as last_ts
                    FROM chat_messages
                    WHERE thread_id = 'gate_desk' OR thread_id LIKE 'guard_%'
                    GROUP BY thread_id
                    ORDER BY last_ts DESC
                """)
                threads = [r["thread_id"] for r in cursor.fetchall()]
                if "gate_desk" not in threads:
                    threads.append("gate_desk")
                return threads
            elif role == "admin":
                cursor.execute("""
                    SELECT thread_id, MAX(created_at) as last_ts
                    FROM chat_messages
                    WHERE thread_id = 'admin_desk' OR thread_id LIKE 'admin_%' OR thread_id LIKE 'support_%'
                    GROUP BY thread_id
                    ORDER BY last_ts DESC
                """)
                threads = [r["thread_id"] for r in cursor.fetchall()]
                if "admin_desk" not in threads:
                    threads.append("admin_desk")
                return threads
            else:
                guard_thread = f"guard_{user_email}"
                admin_thread = f"admin_{user_email}"
                legacy_support = f"support_{user_email}"
                cursor.execute("""
                    SELECT DISTINCT thread_id FROM chat_messages
                    WHERE thread_id IN (?, ?, ?)
                """, (guard_thread, admin_thread, legacy_support))
                found = [r["thread_id"] for r in cursor.fetchall()]
                ordered = [guard_thread, admin_thread]
                if legacy_support in found and legacy_support not in ordered:
                    ordered.append(legacy_support)
                # Include owner-accepted lost_tip_* threads for this student
                cursor.execute("""
                    SELECT chat_thread_id FROM lost_tips
                    WHERE status = 'accepted' AND chat_thread_id IS NOT NULL
                      AND (owner_email = ? OR finder_email = ?)
                    ORDER BY created_at DESC
                """, (user_email, user_email))
                for r in cursor.fetchall():
                    tid = r["chat_thread_id"]
                    if tid and tid not in ordered:
                        ordered.append(tid)
                return ordered

    # --- Lost Item Finder Tips ---
    def create_lost_tip(self, tip: dict) -> int:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO lost_tips (
                    lost_filename, finder_email, finder_name, owner_email,
                    handoff_type, note, proof_filename, status, chat_thread_id, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                tip["lost_filename"],
                tip["finder_email"],
                tip["finder_name"],
                tip["owner_email"],
                tip["handoff_type"],
                tip["note"],
                tip.get("proof_filename"),
                tip.get("status", "pending"),
                tip.get("chat_thread_id"),
                int(time.time()),
            ))
            conn.commit()
            return cursor.lastrowid

    def get_lost_tip(self, tip_id: int):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM lost_tips WHERE id = ?", (tip_id,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def has_existing_lost_tip(self, lost_filename: str, finder_email: str) -> bool:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT 1 FROM lost_tips WHERE lost_filename = ? AND finder_email = ? LIMIT 1",
                (lost_filename, finder_email),
            )
            return cursor.fetchone() is not None

    def count_recent_lost_tips(self, finder_email: str, since_ts: int) -> int:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT COUNT(*) FROM lost_tips WHERE finder_email = ? AND created_at >= ?",
                (finder_email, since_ts),
            )
            return int(cursor.fetchone()[0])

    def get_lost_tips_for_user(self, email: str) -> list:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM lost_tips
                WHERE owner_email = ? OR finder_email = ?
                ORDER BY created_at DESC
            """, (email, email))
            return [dict(r) for r in cursor.fetchall()]

    def update_lost_tip_status(self, tip_id: int, status: str, chat_thread_id: str = None):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE lost_tips SET status = ?, chat_thread_id = COALESCE(?, chat_thread_id) WHERE id = ?",
                (status, chat_thread_id, tip_id),
            )
            conn.commit()
