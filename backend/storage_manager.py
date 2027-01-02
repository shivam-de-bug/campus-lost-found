import os
import sqlite3
import threading
import time
from huggingface_hub import CommitOperationDelete, HfApi, snapshot_download

PERSIST_PATTERNS = [
    "found_items/*",
    "found_items_raw/*",
    "lost_items/*",
    "registry_items/*",
    "chat_media/*",
    "database.db",
    "found_items.index",
]


class StorageManager:
    """
    Handles persistent storage by syncing local files with a Hugging Face Dataset.
    Uses HF_TOKEN (secret) and DATASET_ID (or auto-derives <SPACE_ID>-data on HF Spaces).
    """

    def __init__(self, repo_id=None, token=None):
        space_id = os.environ.get("SPACE_ID", "").strip()
        default_ds = f"{space_id}-data" if space_id else None
        self.repo_id = (repo_id or os.environ.get("DATASET_ID") or default_ds or "").strip() or None
        self.token = (token or os.environ.get("HF_TOKEN") or "").strip() or None
        self.api = HfApi(token=self.token) if self.token else None
        self._repo_ensured = False
        self._sync_lock = threading.RLock()  # one change to the dataset at a time
        self._upload_waiting = threading.Event()

    def _ensure_repo(self):
        if self._repo_ensured or not self.api or not self.repo_id:
            return
        try:
            self.api.create_repo(
                repo_id=self.repo_id,
                repo_type="dataset",
                private=True,
                exist_ok=True,
            )
            self._repo_ensured = True
        except Exception as e:
            print(f"STORAGE_DEBUG: Could not ensure dataset repo {self.repo_id}: {e}")

    def download_data(self, local_dir):
        """Downloads latest files from the dataset to local storage BEFORE opening SQLite."""
        if not self.repo_id:
            print("STORAGE_DEBUG: No DATASET_ID/SPACE_ID provided, skipping sync-down.")
            return
        if not self.token:
            print("STORAGE_DEBUG: WARNING - HF_TOKEN is not set! Data will NOT persist across restarts.")
            return
        try:
            self._ensure_repo()
            print(f"STORAGE_DEBUG: Downloading data from dataset {self.repo_id}...")
            snapshot_download(
                repo_id=self.repo_id,
                repo_type="dataset",
                local_dir=local_dir,
                token=self.token,
                allow_patterns=PERSIST_PATTERNS,
                force_download=True,
            )
            print("STORAGE_DEBUG: Initial sync-down complete.")
        except Exception as e:
            print(f"STORAGE_DEBUG: Sync-down failed or dataset empty: {e}")

    def delete_files(self, rel_paths):
        """Removes files from the dataset. upload_data never deletes, so without this an erased
        photo would come back on the next restart. Returns False if they could not be removed."""
        if not self.repo_id or not self.token:
            return True
        try:
            with self._sync_lock:
                existing = set(self.api.list_repo_files(self.repo_id, repo_type="dataset"))
                ops = [CommitOperationDelete(path_in_repo=p) for p in rel_paths if p in existing]
                if ops:
                    self.api.create_commit(
                        repo_id=self.repo_id,
                        repo_type="dataset",
                        operations=ops,
                        commit_message="Erase item photos",
                    )
            return True
        except Exception as e:
            print(f"STORAGE_DEBUG: Could not delete files from dataset: {e}")
            return False

    def upload_soon(self, local_dir, wait=0):
        """Like upload_data, but in the background, so the request does not wait for it. `wait`
        seconds first gathers small changes that come one after another.
        Changes made while an upload runs are covered by a single next one."""
        if not self.repo_id or not self.token or self._upload_waiting.is_set():
            return
        self._upload_waiting.set()

        def run():
            time.sleep(wait)
            with self._sync_lock:
                self._upload_waiting.clear()
                self.upload_data(local_dir)

        threading.Thread(target=run, name="storage-upload").start()

    def upload_data(self, local_dir):
        """Flushes SQLite WAL and uploads local files to the dataset. One at a time, from the flush on:
        requests that wait for their upload must not overlap with the ones in the background."""
        if not self.repo_id or not self.token:
            print("STORAGE_DEBUG: DATASET_ID or HF_TOKEN missing, skipping sync-up.")
            return
        with self._sync_lock:
            try:
                db_path = os.path.join(local_dir, "database.db")
                if os.path.exists(db_path):
                    try:
                        with sqlite3.connect(db_path) as conn:
                            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                    except Exception as wal_err:
                        print(f"STORAGE_DEBUG: WAL checkpoint note: {wal_err}")
                self._ensure_repo()
                print(f"STORAGE_DEBUG: Syncing data to dataset {self.repo_id}...")
                self.api.upload_folder(
                    folder_path=local_dir,
                    repo_id=self.repo_id,
                    repo_type="dataset",
                    path_in_repo=".",
                    allow_patterns=PERSIST_PATTERNS,
                )
                print("STORAGE_DEBUG: Sync-up complete.")
            except Exception as e:
                print(f"STORAGE_DEBUG: Sync-up failed: {e}")
