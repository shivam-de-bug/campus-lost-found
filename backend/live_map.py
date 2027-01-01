"""Who plays the explore game on the campus map right now, over one live connection for each player.

Everything is kept in memory and gone when the player leaves: nothing here is saved or logged. Players get to know how many
there are, where the game figures stand and what they ride, and emojis. Who somebody is ("Player 3", or the first name of
who chose to show it) is only told to players whose figures are near, and so is a horn and what somebody types. Never an email, a role, or where
somebody really is."""
import asyncio
import json
import math
import re
import time

from fastapi import WebSocket, WebSocketDisconnect

RIDES = ("foot", "cycle", "motorbike", "auto", "car")
EMOJIS = 6  # how many there are to choose from; the website knows which
MOST = 60  # players at once
REACH = 1000  # metres from the middle of the map
BEAT = 0.2  # seconds between two messages to everyone
QUIET = 45  # seconds without a word until somebody counts as gone; the website speaks every 10
EMOJI_SHOWS = 3.5
HEARS, KNOWS, HONKS = 10, 20, 45  # metres from which a typed message is heard, somebody is known, and a horn is heard
WORDS, PAUSE = 80, 1.5  # the longest message in characters, and the seconds between two
HONK_PAUSE = 0.6
CHECK_ACCOUNT = 60
LONGEST, PER_SECOND = 8192, 25  # of what a player sends: characters, and messages

SIGNED_OUT, REPLACED, FULL, TOO_MUCH = 4401, 4409, 4429, 4408


def first_name(name) -> str:
    words = re.findall(r"[^\W\d_]{2,}", str(name or ""))
    return words[0][:16].capitalize() if words else ""


def words(text) -> str:
    """One line without invisible characters"""
    return " ".join("".join(c if c.isprintable() else " " for c in text).split())[:WORDS].strip() if isinstance(text, str) else ""


def number(value, most: float):
    return round(float(value), 2) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and abs(value) <= most else None


class Player:
    def __init__(self, ws: WebSocket, user: dict, n: int, shows_name: bool):
        self.ws, self.email, self.n, self.shows_name = ws, user["email"].lower(), n, shows_name
        self.first = first_name(user.get("name"))
        self.at = None  # x, y, turn, ride
        self.emoji, self.emoji_until, self.emoji_no = 0, 0.0, 0
        self.outbox, self.spoke, self.honked = [], 0.0, 0.0
        self.knows = ""  # the number and names that it was told last
        self.sending = None


class LiveMap:
    def __init__(self, signed_in_user):
        self.signed_in_user = signed_in_user
        self.players: dict[int, Player] = {}
        self.muted: dict[str, set[str]] = {}  # whose messages somebody does not want, by account, until the server restarts
        self.beating = None

    def labels(self) -> list:
        seen, out = {}, []
        for p in sorted(self.players.values(), key=lambda p: p.n):
            label = f"Player {p.n}"
            if p.shows_name and p.first:
                seen[p.first] = seen.get(p.first, 0) + 1
                label = p.first if seen[p.first] == 1 else f"{p.first} {seen[p.first]}"
            out.append([p.n, label])
        return out

    def near(self, me: Player, metres: float) -> list[Player]:
        return [p for p in self.players.values() if p is not me and p.at and me.at and math.dist(p.at[:2], me.at[:2]) <= metres]

    def who(self, me: Player, labels: list) -> str:
        muted, known = self.muted.get(me.email, ()), {me.n, *(p.n for p in self.near(me, KNOWS))}
        return json.dumps({"you": me.n, "count": len(self.players), "who": [e for e in labels if e[0] in known],
                           "muted": [p.n for p in self.players.values() if p.n in known and p.email in muted]})

    def tell(self, me: Player, near: list[Player], what: str):
        for p in near:
            if me.email not in self.muted.get(p.email, ()) and len(p.outbox) < 30:
                p.outbox.append(what)

    def speak(self, me: Player, text: str):
        """Who is near is decided here and not by the website. Somebody who is muted does not get to know it."""
        near = self.near(me, HEARS)
        said = json.dumps({"said": [me.n, text]})
        me.outbox.append(said if near else json.dumps({"unheard": True}))
        self.tell(me, near, said)

    def mute(self, me: Player, n: int, is_on: bool):
        other = self.players.get(n)
        if other and other is not me:
            own = self.muted.setdefault(me.email, set())
            (own.add if is_on else own.discard)(other.email)

    async def serve(self, ws: WebSocket):
        await ws.accept()
        me = None
        try:
            # The token comes as the first message and not in the address, which ends up in logs
            hello = self.read(await asyncio.wait_for(ws.receive_text(), 10))
            token = hello.get("token")
            user = self.signed_in_user(token) if isinstance(token, str) else None
            if not user:
                return await ws.close(SIGNED_OUT)
            for old in [p for p in self.players.values() if p.email == user["email"].lower()]:
                self.drop(old)  # the same person in another window
                asyncio.create_task(self.close(old.ws, REPLACED))
            if len(self.players) >= MOST:
                return await ws.close(FULL)
            n = next(i for i in range(1, MOST + 1) if i not in self.players)
            me = self.players[n] = Player(ws, user, n, hello.get("name") is True)
            if not self.beating or self.beating.done():
                self.beating = asyncio.create_task(self.beat())
            await self.listen(me, token)
        except (WebSocketDisconnect, asyncio.TimeoutError, RuntimeError):
            await self.close(ws, 1000)
        finally:
            if me:
                self.drop(me)

    @staticmethod
    def read(text: str) -> dict:
        try:
            said = json.loads(text) if len(text) <= LONGEST else None
        except (ValueError, RecursionError):
            said = None
        return said if isinstance(said, dict) else {}

    async def listen(self, me: Player, token: str):
        second, count, checked = 0, 0, time.monotonic()
        while self.players.get(me.n) is me:
            said = self.read(await asyncio.wait_for(me.ws.receive_text(), QUIET))
            now = time.monotonic()
            second, count = (int(now), 1) if int(now) != second else (second, count + 1)
            if count > PER_SECOND:
                return await me.ws.close(TOO_MUCH)
            if now - checked > CHECK_ACCOUNT:  # a removed account or an old sign-in ends here too
                checked = now
                if not self.signed_in_user(token):
                    return await me.ws.close(SIGNED_OUT)
            if isinstance(said.get("at"), list) and len(said["at"]) == 4:
                x, y, turn = (number(v, most) for v, most in zip(said["at"], (REACH, REACH, 1000)))
                if None not in (x, y, turn) and said["at"][3] in RIDES:
                    me.at = [x, y, turn, RIDES.index(said["at"][3])]
            if isinstance(said.get("name"), bool) and said["name"] != me.shows_name:
                me.shows_name = said["name"]
            emoji = said.get("emoji")
            if type(emoji) is int and 0 <= emoji < EMOJIS and now > me.emoji_until - EMOJI_SHOWS + 1:  # one a second
                me.emoji, me.emoji_until, me.emoji_no = emoji, now + EMOJI_SHOWS, me.emoji_no + 1

            text = words(said.get("say"))
            if text and now - me.spoke > PAUSE:
                me.spoke = now
                self.speak(me, text)
            if said.get("honk") is True and me.at and me.at[3] and now - me.honked > HONK_PAUSE:  # nobody on foot has a horn
                me.honked = now
                self.tell(me, self.near(me, HONKS), json.dumps({"honk": me.n}))
            if type(said.get("mute")) is int and isinstance(said.get("on"), bool):
                self.mute(me, said["mute"], said["on"])

    def drop(self, p: Player):
        if self.players.get(p.n) is p:
            del self.players[p.n]

    @staticmethod
    async def close(ws: WebSocket, code: int):
        try:
            await ws.close(code)
        except Exception:
            pass  # it is gone already

    async def beat(self):
        """Tells everyone the same, all of it every time: who misses one message on a slow line lacks nothing afterwards."""
        last, said_at = None, 0.0
        while self.players:
            now = time.monotonic()
            where = [[p.n, *p.at] for p in self.players.values() if p.at]
            emojis = [[p.n, p.emoji, p.emoji_no] for p in self.players.values() if now < p.emoji_until]
            state = json.dumps({"where": where, "emojis": emojis}, separators=(",", ":"))
            labels = self.labels()
            is_new = state != last or now - said_at > 15
            for p in list(self.players.values()):
                if p.sending and not p.sending.done():
                    continue  # its line is slow
                texts, p.outbox = p.outbox, []
                who = self.who(p, labels)
                if p.knows != who:
                    p.knows = who
                    texts = [who, *texts, state]
                elif is_new:
                    texts.append(state)
                if texts:
                    p.sending = asyncio.create_task(self.send(p, *texts))
            if is_new:
                last, said_at = state, now
            await asyncio.sleep(BEAT)

    async def send(self, p: Player, *texts: str):
        try:
            for text in texts:
                await asyncio.wait_for(p.ws.send_text(text), 8)
        except Exception:
            self.drop(p)
            await self.close(p.ws, 1011)
