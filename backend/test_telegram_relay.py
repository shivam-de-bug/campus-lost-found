"""Bot photos through the website's relay (frontend/api/telegram.js), for hosts that cannot reach
Telegram. Runs the real relay file in Node with a stand-in for Telegram.
Run: python -m pytest test_telegram_relay.py"""
import hashlib
import json
import os
import shutil
import subprocess

import httpx
import pytest

from app_for_tests import load_app

RELAY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend", "api", "telegram.js"))
TOKEN = "1:abc"
PHOTO = bytes(range(256)) * 4000  # about 1 MB; must arrive unchanged

SERVER = """
import http from "node:http";
import { pathToFileURL } from "node:url";
const { POST } = await import(pathToFileURL(process.argv[1]));
const photo = Buffer.concat(Array(4000).fill(Buffer.from([...Array(256).keys()])));
globalThis.fetch = async (url, init) => {
  if (url === "https://api.telegram.org/file/bot1:abc/photos/file_1.jpg") return new Response(photo, { headers: { "content-type": "image/jpeg" } });
  if (url.endsWith("/getMe")) throw new TypeError("fetch failed");
  if (url.endsWith("/getWebhookInfo")) throw new DOMException("slow", "TimeoutError");
  if (url.endsWith("/getFile")) return Response.json({ ok: true, result: { file_path: "photos/file_1.jpg" } });
  return Response.json({ ok: true, result: { url, sent: init && JSON.parse(init.body) } });
};
const server = http.createServer(async (req, res) => {
  const parts = []; for await (const p of req) parts.push(p);
  const answer = await POST(new Request("http://x/", { method: "POST", headers: req.headers, body: Buffer.concat(parts) }));
  res.writeHead(answer.status, Object.fromEntries(answer.headers)); res.end(Buffer.from(await answer.arrayBuffer()));
});
server.listen(0, "127.0.0.1", () => console.log(server.address().port));
"""


@pytest.fixture(scope="module")
def relay():
    if not shutil.which("node"):
        pytest.skip("Node is not installed")
    proc = subprocess.Popen(["node", "--input-type=module", "-e", SERVER, RELAY], stdout=subprocess.PIPE, text=True,
                            env={**os.environ, "TELEGRAM_BOT_TOKEN": TOKEN})
    yield f"http://127.0.0.1:{int(proc.stdout.readline())}/"
    proc.kill()


@pytest.fixture()
def bot(tmp_path, monkeypatch, relay):
    handler = load_app(tmp_path).tg_handler
    monkeypatch.setattr(handler, "token", TOKEN)
    monkeypatch.setattr(handler, "relay_url", relay)
    monkeypatch.setattr("time.sleep", lambda _s: None)
    return handler


def ask(relay, body, token=TOKEN):
    key = hashlib.sha256(f"relay:{token}".encode()).hexdigest()
    return httpx.post(relay, json=body, headers={"X-Relay-Key": key})


def test_photo_from_a_user_arrives_unchanged(bot, tmp_path):
    path = tmp_path / "photos" / "got.jpg"
    assert bot._download_telegram_file("file-id", str(path))
    assert path.read_bytes() == PHOTO


def test_messages_and_alerts_are_delivered(bot):
    resp = bot._request(f"bot{TOKEN}/sendMessage", {"chat_id": 5, "text": "नमस्ते"})
    assert resp.json()["result"] == {"url": f"https://api.telegram.org/bot{TOKEN}/sendMessage", "sent": {"chat_id": 5, "text": "नमस्ते"}}


def test_only_our_server_can_use_it_and_only_for_the_bot(relay):
    assert httpx.post(relay, json={"method": "sendMessage"}).status_code == 403
    assert ask(relay, {"method": "sendMessage"}, token="2:other").status_code == 403
    for body in ({"method": "deleteWebhook"}, {"method": "../x"}, {"file": "../bot1:abc/getMe"}, {"file": "a/../b"}, {"file": "a/b?c"}, {}):
        assert ask(relay, body).status_code == 400, json.dumps(body)


def test_the_token_is_never_sent(bot):
    class Spy:
        def post(self, url, json=None, headers=None):
            self.seen = repr((url, json, headers))
            return httpx.Response(200, json={}, headers={"X-Telegram-Relay": "1"})

    spy = Spy()
    bot._http = [spy, spy]
    for path in (f"bot{TOKEN}/getFile", f"file/bot{TOKEN}/photos/a.jpg"):
        bot._request(path, {"file_id": "x"})
        assert TOKEN not in spy.seen


def test_failures_are_reported_and_a_timeout_is_not_repeated(bot):
    assert bot._request(f"bot{TOKEN}/getMe") is None and "502" in bot.last_error
    assert bot._request(f"bot{TOKEN}/getWebhookInfo").status_code == 424


def test_an_address_without_the_relay_is_not_mistaken_for_it(bot):
    class Page:
        def post(self, *_a, **_k):
            return httpx.Response(200, html="<html></html>")

    bot._http = [Page(), Page()]
    assert not bot._tg_api("sendMessage", {}) and "no relay found" in bot.last_error


def test_user_is_told_when_a_photo_cannot_be_fetched(bot, monkeypatch):
    monkeypatch.setattr(bot, "_download_telegram_file", lambda *_: False)
    assert "website" in bot._handle_found_step("5", "a@iiitd.ac.in", {"step": "photo"}, "", "id")["text"]
    assert "no photo" in bot._handle_lost_step("5", "a@iiitd.ac.in", {"step": "photo"}, "", "id")["text"]
    assert "in words" in bot._handle_search_step("5", {"step": "query"}, "", "id")["text"]
