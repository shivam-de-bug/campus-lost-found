"""Alert emails through the website's sender (frontend/api/email.js), for hosts that block mail
ports. Runs the real file in Node with a stand-in for Gmail's mail server.
Run: python -m pytest test_email.py"""
import base64
import os
import shutil
import socketserver
import subprocess
import threading
import time

import httpx
import pytest

from app_for_tests import load_app

RELAY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend", "api", "email.js"))
USER, PASS, ANA = "sender@gmail.com", "abcdefghijklmnop", "ana@iiitd.ac.in"

SERVER = """
import http from "node:http";
import { pathToFileURL } from "node:url";
const { POST } = await import(pathToFileURL(process.argv[1]));
const server = http.createServer(async (req, res) => {
  const parts = []; for await (const p of req) parts.push(p);
  const answer = await POST(new Request("http://x/", { method: "POST", headers: req.headers, body: Buffer.concat(parts) }));
  res.writeHead(answer.status, Object.fromEntries(answer.headers)); res.end(Buffer.from(await answer.arrayBuffer()));
});
server.listen(0, "127.0.0.1", () => console.log(server.address().port));
"""


class Gmail(socketserver.StreamRequestHandler):
    """Just enough of a mail server. `busy` is how many connections to turn away first."""
    mails, busy, drop_after_text = [], 0, False

    def handle(self):
        def say(line):
            self.wfile.write(line.encode() + b"\r\n")

        if Gmail.busy:
            Gmail.busy -= 1
            return say("421 busy")
        say("220 hi")
        for raw in self.rfile:
            line = raw.decode().strip()
            if line.startswith("EHLO"):
                say("250-hi")
                say("250 AUTH PLAIN")
            elif line.startswith("AUTH PLAIN"):
                given = base64.b64decode(line.split()[2]).decode().split("\0")[1:]
                say("235 ok" if given == [USER, PASS] else "535 bad password")
            elif line == "DATA":
                say("354 go")
                text = b"".join(iter(self.rfile.readline, b".\r\n")).decode()
                Gmail.mails.append(text)
                if Gmail.drop_after_text:
                    return
                say("250 sent")
            elif line == "QUIT":
                return say("221 bye")
            else:
                say("250 ok")


def start_site(port, password):
    return subprocess.Popen(["node", "--input-type=module", "-e", SERVER, RELAY], stdout=subprocess.PIPE, text=True,
                            env={**os.environ, "SMTP_USER": USER, "SMTP_PASS": password, "SMTP_HOST": "127.0.0.1", "SMTP_PORT": str(port)})


@pytest.fixture(scope="module")
def site():
    if not shutil.which("node"):
        pytest.skip("Node is not installed")
    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Gmail)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    proc = start_site(server.server_address[1], "abcd efgh ijkl mnop")
    yield f"http://127.0.0.1:{int(proc.stdout.readline())}/"
    proc.kill()
    server.shutdown()


@pytest.fixture()
def main(tmp_path):
    return load_app(tmp_path)


@pytest.fixture()
def notifier(main, monkeypatch, site):
    monkeypatch.setattr("notifications.EMAIL_RETRY_AFTER", (0, 0))
    Gmail.mails, Gmail.busy, Gmail.drop_after_text = [], 0, False
    n = main.notifier
    n.smtp_user, n.smtp_pass, n.email_relay_url = USER, PASS, site
    return n


def test_an_alert_is_emailed_through_the_website(notifier):
    notifier.notify_user(ANA, "Ready to collect", "Your code is 1234.")
    [mail] = Gmail.mails
    assert f"To: {ANA}" in mail and "Subject: [404 Found] Ready to collect" in mail and "Your code is 1234." in mail
    assert f"From: 404 Found <{USER}>" in mail


def test_it_tries_again_when_gmail_is_busy_but_never_sends_twice(notifier):
    Gmail.busy = 2
    assert notifier.send_email(ANA, "s", "b") and len(Gmail.mails) == 1
    Gmail.drop_after_text = True
    assert not notifier.send_email(ANA, "s", "b") and len(Gmail.mails) == 2


def test_a_wrong_gmail_password_is_reported_and_not_tried_again(notifier, capsys):
    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Gmail)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    proc = start_site(server.server_address[1], "wrong")
    notifier.smtp_pass, notifier.email_relay_url = "wrong", f"http://127.0.0.1:{int(proc.stdout.readline())}/"
    assert not notifier.send_email(ANA, "s", "b")
    proc.kill()
    server.shutdown()
    assert capsys.readouterr().out.count("app password") == 1


def test_only_our_server_can_send_and_only_to_one_address(notifier, site):
    mail = {"to": ANA, "subject": "s", "text": "b"}
    assert httpx.post(site, json=mail).status_code == 403
    notifier.smtp_pass = "another"
    assert not notifier.send_email(ANA, "s", "b")
    notifier.smtp_pass = PASS
    for to in ("a@b.co, c@d.co", "a@b.co\nBcc: c@d.co", "x", "", None):
        assert not notifier._email_by_relay(to, "s", "b")[0] == ""
    assert Gmail.mails == []


def test_the_password_is_never_sent_and_a_page_is_not_mistaken_for_the_sender(notifier):
    seen = []
    notifier._email_client = type("Spy", (), {"post": lambda _s, *a, **k: seen.append(repr((a, k))) or httpx.Response(200, html="<html></html>")})()
    assert not notifier.send_email(ANA, "s", "b")
    assert len(seen) == 1 and PASS not in seen[0]


def test_resend_test_address_comes_after_gmail_and_a_real_one_before(notifier, monkeypatch):
    used = []
    monkeypatch.setattr(notifier, "_email_by_relay", lambda *_: used.append("gmail") or ("down", False))
    monkeypatch.setattr(notifier, "_email_by_resend", lambda *_: used.append("resend") or ("down", False))
    notifier.resend_key = "k"
    notifier.send_email(ANA, "s", "b")
    notifier.resend_from = "x@iiitd.ac.in"
    notifier.send_email(ANA, "s", "b")
    assert used == ["gmail", "resend", "resend", "gmail"]


def test_hugging_face_goes_through_the_website_and_other_hosts_do_not(main, monkeypatch):
    service = type(main.notifier)
    assert service(main.db).email_relay_url == ""
    monkeypatch.setenv("SPACE_ID", "a/b")
    monkeypatch.setenv("PUBLIC_FRONTEND_URL", "https://site.example/")
    assert service(main.db).email_relay_url == "https://site.example/api/email"


def test_telegram_does_not_wait_for_slow_emails(main, monkeypatch):
    service = type(main.notifier)(main.db)
    told = threading.Semaphore(0)
    free = threading.Event()
    monkeypatch.setattr(service, "send_email", lambda *_: free.wait(10))
    monkeypatch.setattr(service, "send_telegram", lambda *_: told.release())
    monkeypatch.setattr(main.db, "get_chat_id_by_email", lambda _e: "5")
    started = time.monotonic()
    for _ in range(20):
        service.notify_user(ANA, "t", "m")
    assert all(told.acquire(timeout=5) for _ in range(20)) and time.monotonic() - started < 5
    free.set()


def test_a_scan_and_then_the_message_are_emailed_to_the_owner(notifier, main):
    from fastapi.testclient import TestClient
    from app_for_tests import auth
    site = TestClient(main.app)
    main.db.add_registry_item(dict(qr_token="tag", owner_email=ANA, owner_name="Ana", item_name="Bottle", category="Bottles", filename=None))
    finder = auth(main, "ravi@iiitd.ac.in")
    assert site.get("/api/qr/tag", headers=auth(main, ANA)).json()["owner_told"] is False and Gmail.mails == []  # her own tag
    for _ in range(2):  # a reload is not another scan
        assert site.get("/api/qr/tag", headers=finder).json()["owner_told"] is True
    [mail] = Gmail.mails
    assert f"To: {ANA}" in mail and "ravi@iiitd.ac.in" in mail and "scanned the QR tag" in mail
    assert [n["title"] for n in main.db.get_notifications(ANA)] == ["QR Tag Scanned: Bottle"]
    site.get("/api/qr/tag", headers=auth(main, "meera@iiitd.ac.in"))
    assert len(Gmail.mails) == 2
    Gmail.mails.clear()
    assert site.post("/api/qr/tag/notify", json={"location": "Library"}, headers=finder).status_code == 200
    [mail] = Gmail.mails
    assert f"To: {ANA}" in mail and "QR Tag Scanned: Bottle" in mail and "Library" in mail
    # Ana sees every visit: the message belongs to Ravi's scan, and Meera's has none
    seen = lambda: sorted((s["scanner_email"], s["finder_location"]) for s in site.get("/api/registry/tag/scans", headers=auth(main, ANA)).json()["scans"])
    assert seen() == [("meera@iiitd.ac.in", None), ("ravi@iiitd.ac.in", "Library")]
    site.post("/api/qr/tag/notify", json={"location": "Gate"}, headers=finder)  # a second message is kept too
    assert ("ravi@iiitd.ac.in", "Gate") in seen() and len(seen()) == 3


def test_the_log_says_at_the_start_what_is_missing_without_the_password(notifier):
    assert notifier.email_setup() == "EMAIL: set up, sending with Gmail through the website"
    notifier.smtp_pass = ""
    assert "SMTP_PASS not set" in notifier.email_setup() and USER not in notifier.email_setup()
    notifier.resend_key = "k"
    assert "Resend only" in notifier.email_setup()
