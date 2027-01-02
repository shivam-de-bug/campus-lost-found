"""The server itself: starting up, what every request passes through, and the hourly clean-up.
The endpoints are in routers/, and what they share is in core.py."""
import asyncio
import os
import re
import sys
import time
from typing import Optional

import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

import reminders
from core import (
    MAX_PHOTO_BYTES, TOO_LARGE, BASE_DIR, DELETED_KEPT_SECONDS, DIST_ASSETS_DIR, ERASE_AFTER_SECONDS, FRONTEND_DIR, STATIC_DIR,
    UNCLAIMED_AFTER_SECONDS, UNDO_HANDOVER_SECONDS, db, erase_photos, hash_password, just_restored,
    matcher, notifier, our_websites, signed_in_user, storage, tg_handler, vlm,
)
from live_map import LiveMap
from routers.admin import router as admin_router
from routers.auth import router as auth_router
from routers.chat import router as chat_router
from routers.claims import router as claims_router
from routers.items import router as items_router
from routers.notifications import router as notifications_router
from routers.registry import router as registry_router

# Show each log line at once; Python holds them back when the log is not a terminal
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

# No public API docs: they would list every endpoint to visitors who are not signed in
app = FastAPI(title="404 Found - Smart Campus Lost & Found API", docs_url=None, redoc_url=None, openapi_url=None)


class SmallerAnswers(GZipMiddleware):
    """Lists are sent packed, about a tenth of the size. Photos are packed already, and live connections must not wait."""
    async def __call__(self, scope, receive, send):
        photo = re.match(r"/(found_items|lost_items|registry_items|chat_media)/", scope.get("path", ""))
        await (self.app if photo or scope.get("path", "").endswith("/stream") else super().__call__)(scope, receive, send)


class LimitedBody:
    """Turns away a request that is larger than any form here before all of it is stored: three
    photos, and some room for the text. Each photo is checked again when it is saved."""
    most = 3 * MAX_PHOTO_BYTES + 1024 * 1024

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        size = 0

        async def counted():
            nonlocal size
            message = await receive()
            size += len(message.get("body", b""))
            if size > self.most:
                raise HTTPException(status_code=413, detail=TOO_LARGE)
            return message

        said = dict(scope["headers"]).get(b"content-length", b"0")
        if said.isdigit() and int(said) > self.most:
            return await JSONResponse(status_code=413, content={"detail": TOO_LARGE})(scope, receive, send)
        await self.app(scope, counted, send)


app.add_middleware(SmallerAnswers, minimum_size=1000, compresslevel=6)

app.add_middleware(LimitedBody)

# Only our own pages may use the API from a browser
app.add_middleware(
    CORSMiddleware,
    allow_origins=[*our_websites(), "http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    max_age=7200,  # browsers ask for permission before each kind of request; let them remember the answer
)
USERS_FILE = os.path.join(BASE_DIR, "users.json")

# Mount Static Directories
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
# User uploads are served by routes further down, not mounts: they need a signed link.
app.mount("/assets", StaticFiles(directory=DIST_ASSETS_DIR), name="assets")


def wants_demo_users() -> bool:
    """Their passwords are known to everyone, so they are only made where that is asked for."""
    return os.environ.get("SEED_DEMO_USERS") == "true"


def ensure_default_users():
    if not wants_demo_users():
        return
    users = db.get_users()
    if not users:
        roles = ["student", "guard", "admin"]
        for role in roles:
            pw_hash, salt = hash_password(f"{role}123")
            db.add_user({
                "name": f"Demo {role.capitalize()}",
                "email": f"{role}@iiitd.ac.in",
                "password_hash": pw_hash,
                "salt": salt,
                "role": role,
                "roll_number": "2023504" if role == "student" else "N/A",
                "created_at": int(time.time()),
            })


# Players of the explore game on the campus map. Asks for the sign-in itself, as its first message.
live_map = LiveMap(signed_in_user)


@app.websocket("/ws/map")
async def live_map_socket(ws: WebSocket):
    await live_map.serve(ws)


ERASE_CHECK_SECONDS = 60 * 60


def erase_handed_over_items(now: Optional[int] = None) -> list:
    """Two weeks after handover an item is erased; only its text record stays, for the admin CSV.
    Disputed items, and items someone else is claiming, wait until staff have decided."""
    now = now or int(time.time())
    erased = []
    for item in db.get_items():
        if item.get("status") != "claimed":
            continue
        filename, claimed_at = item["filename"], item.get("claimed_at")
        if not claimed_at:
            db.start_erase_timer(filename, now)
            for m_item in matcher.metadata:
                if m_item["filename"] == filename:
                    m_item["claimed_at"] = now
            continue
        if now - claimed_at < ERASE_AFTER_SECONDS or just_restored(item, now) or db.has_open_reclaim(filename, claimed_at):
            continue
        if erase_photos(item) and db.archive_and_erase_item(filename, claimed_at, now):
            erased.append(filename)
    return erased


def erase_unclaimed_items(now: Optional[int] = None) -> list:
    """After 30 days an item nobody collected is erased; only its text record stays, for the admin
    CSV. Items with a claim in progress wait."""
    now = now or int(time.time())
    erased = []
    for item in db.get_items():
        filename = item["filename"]
        waiting_since = item.get("held_since") or item.get("timestamp") or now
        if (item.get("status") or "held") != "held" or now - waiting_since <= UNCLAIMED_AFTER_SECONDS:
            continue
        if just_restored(item, now) or db.has_live_claim(filename, now - ERASE_AFTER_SECONDS):
            continue
        if erase_photos(item) and db.archive_and_erase_item(filename, None, now):
            erased.append(filename)
    return erased


def erase_deleted_items(now: Optional[int] = None) -> bool:
    """Items deleted a week ago are gone for good, with their photos."""
    due = [d for d in db.get_deleted_items() if (now or int(time.time())) - d["deleted_at"] >= DELETED_KEPT_SECONDS]
    gone = [d for d in due if erase_photos(d["item"])]
    for d in gone:
        db.forget_deleted_item(d["filename"])
    return bool(gone)


def run_erase_job():
    db.forget_handovers(int(time.time()) - UNDO_HANDOVER_SECONDS)
    if erase_deleted_items():
        storage.upload_soon(BASE_DIR)
    if reminders.run(db, matcher, notifier, int(time.time())):
        storage.upload_soon(BASE_DIR)
    erased = set(erase_handed_over_items() + erase_unclaimed_items())
    if erased:
        print(f"Erased {len(erased)} old item(s), keeping their text records")
        with matcher.lock:
            matcher.remove_items(erased)
            matcher.save(path=BASE_DIR)
        storage.upload_data(BASE_DIR)


async def erase_loop():
    await asyncio.sleep(60)  # after the start-up work
    while True:
        try:
            await asyncio.to_thread(run_erase_job)
        except Exception as e:
            print(f"Erase job failed, will retry: {e}")
        await asyncio.sleep(ERASE_CHECK_SECONDS)


@app.on_event("startup")
async def startup_event():
    print("=" * 50)
    print("404 FOUND BACKEND STARTING (Semester 3)")
    print(f"BASE_DIR: {BASE_DIR}")
    print(f"VLM Gemini Configured: {vlm.is_configured()}")

    db.migrate_from_json(USERS_FILE if wants_demo_users() else "", os.path.join(BASE_DIR, "metadata.json"))
    ensure_default_users()

    print(f"Registered Users count: {len(db.get_users())}")

    # Items handed over two weeks ago or unclaimed for 30 days; checked again every hour while running
    pruned = bool(erase_handed_over_items() + erase_unclaimed_items())
    app.state.erase_task = asyncio.create_task(erase_loop())
    app.state.webhook_task = asyncio.create_task(tg_handler.keep_securing_webhook())

    # Reports closed 30 days ago are removed. Open lost reports stay; reminders.py asks about old ones
    now = int(time.time())
    items = db.get_items()
    valid_items = []

    for item in items:
        closed_at = item.get("closed_at") or item.get("timestamp") or now
        is_old = item.get("status") == "resolved" and now - closed_at > UNCLAIMED_AFTER_SECONDS and not just_restored(item, now)

        if is_old:
            print(f"Pruning expired item {item['filename']} (closed 30 days ago)")
            erase_photos(item)
            db.delete_item(item["filename"])
            pruned = True
        else:
            valid_items.append(item)

    matcher.metadata = [{k: v for k, v in i.items() if k != "pickup_code"} for i in valid_items]

    if not matcher.matches_items():
        pruned = True
    if pruned:
        print("Updating the photo index...")
        matcher.rebuild_index(BASE_DIR)
        matcher.save(path=BASE_DIR)
        storage.upload_data(BASE_DIR)

    print(f"Items currently in database: {len(matcher.metadata)}")
    print("=" * 50)


for router in (auth_router, admin_router, items_router, claims_router, registry_router, notifications_router, chat_router):
    app.include_router(router)


# Last, as it matches every address. Serve single page React app for all other routes (SPA routing support)
@app.get("/{catchall:path}", response_class=HTMLResponse)
def serve_spa(catchall: str):
    if catchall.startswith("api/") or catchall.startswith("found_items/") or catchall.startswith("lost_items/") or catchall.startswith("registry_items/") or catchall.startswith("chat_media/") or catchall.startswith("static/") or catchall.startswith("assets/"):
        return JSONResponse(status_code=404, content={"detail": "Not found"})

    dist_index = os.path.join(FRONTEND_DIR, "dist", "index.html")
    if os.path.exists(dist_index):
        with open(dist_index, encoding="utf-8") as f:
            return f.read()

    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_path):
        with open(index_path, encoding="utf-8") as f:
            return f.read()

    return HTMLResponse(
        """
        <html>
            <head><title>404 Found - Backend API</title></head>
            <body style="font-family:sans-serif;text-align:center;padding:50px;">
                <h1>404 Found API is Online</h1>
                <p>Semester 3 Backend Services Running.</p>
            </body>
        </html>
        """,
        status_code=200,
    )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860, ws_max_size=16384)
