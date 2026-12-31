"""Connects the Telegram bot to the server. Run it once from any computer that can reach Telegram,
when the server itself cannot (its log says "webhook NOT secured ... ConnectTimeout"):

    python backend/register_telegram_webhook.py [server address]

It asks for the bot token without showing or saving it. Use the same token as the server's
TELEGRAM_BOT_TOKEN. Needs no extra packages.
"""
import getpass
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request

DEFAULT_SERVER = "https://mishut-17-lost-found.hf.space"


def call(token: str, method: str, payload: dict | None = None) -> dict:
    request = urllib.request.Request(
        f"https://api.telegram.org/bot{token}/{method}",
        data=json.dumps(payload or {}).encode(),
        headers={"Content-Type": "application/json"},
    )
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                return json.load(response)["result"]
        except urllib.error.HTTPError as e:
            if e.code in (401, 404):
                sys.exit("Telegram does not know this token. Copy it again from @BotFather or the server's settings.")
            sys.exit(f"Telegram refused {method}: {e.read().decode(errors='replace')[:200]}")
        except OSError as e:
            problem = getattr(e, "reason", e)
            print(f"Could not connect to Telegram, trying again... ({problem})")
            time.sleep(2)
    sys.exit("This computer could not reach Telegram. Try another network, such as a phone hotspot.")


def register(token: str, server: str) -> str:
    """Returns the bot's username. The secret must match TelegramBotHandler.webhook_secret."""
    username = call(token, "getMe")["username"]
    call(token, "setWebhook", {
        "url": f"{server.rstrip('/')}/api/telegram/webhook",
        "secret_token": hashlib.sha256(f"webhook:{token}".encode()).hexdigest(),
    })
    return username


if __name__ == "__main__":
    address = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SERVER
    if not address.startswith("https://"):
        sys.exit("The server address must start with https://")
    print(f"Server: {address}")
    bot_token = getpass.getpass("Paste the bot token (it stays hidden) and press Enter: ").strip()
    if not bot_token:
        sys.exit("No token entered.")
    name = register(bot_token, address)
    print(f"Done: @{name} now sends its messages to the server.")
    print(f"Also add this to the server's settings: TELEGRAM_BOT_USERNAME = {name}")
