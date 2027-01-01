"""Sends the backend to the Hugging Face Space and waits until the server runs again.
Only adds and changes code there; the items, accounts and photos live in a dataset of their own."""
import os
import sys
import time

from huggingface_hub import HfApi

SPACE = "Mishut-17/lost-found"
WAIT_MINUTES = 30

api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_folder(
    folder_path=".",
    repo_id=SPACE,
    repo_type="space",
    commit_message=f"Update from GitHub {os.environ.get('GITHUB_SHA', '')[:7]}".strip(),
    allow_patterns=["backend/**", "Dockerfile"],
    ignore_patterns=["backend/dataset/**", "backend/database.db*", "*.index", "backend/found_items/**", "backend/found_items_raw/**",
                     "backend/lost_items/**", "backend/registry_items/**", "backend/chat_media/**", "**/__pycache__/**", "*.pyc", "**/.env*"],
    delete_patterns=["backend/database.db"],  # one in the code would replace the real data
)
newest = api.space_info(SPACE).sha
print("Sent, now", newest)

until = time.time() + WAIT_MINUTES * 60
seen = None
while time.time() < until:
    runtime = api.get_space_runtime(SPACE)
    state = (runtime.stage, runtime.raw.get("sha"))
    if state != seen:
        print(*state, flush=True)
        seen = state
    if state == ("RUNNING", newest):
        sys.exit(print("The server runs the new version."))
    if "ERROR" in runtime.stage and runtime.raw.get("sha") in (newest, None):
        sys.exit(f"The server did not start: {runtime.raw.get('errorMessage') or runtime.stage}")
    time.sleep(15)
sys.exit(f"The server was not ready after {WAIT_MINUTES} minutes. Look at its log on Hugging Face.")
