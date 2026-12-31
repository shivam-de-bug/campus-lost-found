"""Background saving: the caller does not wait, and quick changes share an upload.
Run: python -m pytest test_storage_sync.py"""
import threading
import time

from storage_manager import StorageManager


class SlowApi:
    def __init__(self):
        self.started, self.release, self.uploads = threading.Event(), threading.Event(), 0

    def create_repo(self, **_):
        pass

    def upload_folder(self, **_):
        self.uploads += 1
        self.started.set()
        self.release.wait(5)


def test_uploads_run_behind_the_request_and_are_shared(tmp_path):
    storage = StorageManager("someone/data", "test-token")
    storage.api = api = SlowApi()
    begin = time.time()
    storage.upload_soon(str(tmp_path))
    assert api.started.wait(5)
    for _ in range(5):  # all of these come after the first upload began
        storage.upload_soon(str(tmp_path))
    assert time.time() - begin < 1
    api.release.set()
    for thread in threading.enumerate():
        if thread.name == "storage-upload":
            thread.join(5)
    assert api.uploads == 2


def test_nothing_happens_without_a_dataset(tmp_path):
    storage = StorageManager()
    storage.repo_id = None
    storage.upload_soon(str(tmp_path))
    assert not storage._upload_waiting.is_set()
