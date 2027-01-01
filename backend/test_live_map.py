"""Players who see each other on the campus map. Run: python -m pytest test_live_map.py"""
import json

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app_for_tests import auth, load_app


@pytest.fixture(scope="module")
def main(tmp_path_factory):
    return load_app(tmp_path_factory.mktemp("app"))


@pytest.fixture(scope="module")
def client(main):
    with TestClient(main.app) as c:
        yield c


def token(main, email, name="Asha Rao"):
    auth(main, email)
    return main.generate_token({"email": email, "role": "student", "name": name})


def until(ws, test):
    for _ in range(60):
        said = ws.receive_json()
        if test(said):
            return said
    raise AssertionError("never said")


def names(said):
    return [label for _, label in said.get("who", [])]


def refused(client, hello):
    with client.websocket_connect("/ws/map") as ws:
        ws.send_text(hello)
        with pytest.raises(WebSocketDisconnect) as gone:
            ws.receive_json()
        return gone.value.code


def test_visitors_are_refused(main, client):
    for hello in ("{}", "[]", "nonsense", json.dumps({"token": None}), json.dumps({"token": "a.b.c"}), json.dumps({"token": "x" * 9000})):
        assert refused(client, hello) == 4401
    gone = token(main, "gone@iiitd.ac.in")
    with main.db.get_connection() as conn:
        conn.execute("DELETE FROM users WHERE email = 'gone@iiitd.ac.in'")
    assert refused(client, json.dumps({"token": gone})) == 4401
    assert not main.live_map.players


def test_players_see_each_other_and_nothing_private(main, client):
    with client.websocket_connect("/ws/map") as a, client.websocket_connect("/ws/map") as b:
        a.send_json({"token": token(main, "asha@iiitd.ac.in"), "name": True})
        until(a, lambda s: names(s) == ["Asha"])
        b.send_json({"token": token(main, "ben@iiitd.ac.in", "2023504 ben kumar")})
        assert names(until(a, lambda s: s.get("count") == 2)) == ["Asha"]  # only how many there are
        b.send_json({"at": [10.123, -20, 1.5, "cycle"]})
        a.send_json({"at": [60, -20, 0, "foot"]})
        until(a, lambda s: len(s.get("where", [])) == 2)
        b.send_json({"emoji": 2})
        seen = until(a, lambda s: s.get("emojis"))
        assert seen == {"where": [[1, 60.0, -20.0, 0.0, 0], [2, 10.12, -20.0, 1.5, 1]], "emojis": [[2, 2, 1]]}
        a.send_json({"at": [25, -20, 0, "foot"]})  # close enough to see who it is
        assert names(until(a, lambda s: len(names(s)) == 2)) == ["Asha", "Player 2"]
        b.send_json({"name": True})
        said = until(a, lambda s: names(s)[1:] == ["Ben"])
        assert set(said) == {"you", "count", "who", "muted"} and said["you"] == 1
        a.send_json({"at": [60, -20, 0, "foot"]})
        assert until(a, lambda s: names(s) == ["Asha"])["count"] == 2
        b.close()
        until(a, lambda s: s.get("count") == 1)


def test_horn_reaches_who_is_near(main, client, monkeypatch):
    import live_map
    monkeypatch.setattr(live_map, "HONK_PAUSE", 0)
    with client.websocket_connect("/ws/map") as a, client.websocket_connect("/ws/map") as b, client.websocket_connect("/ws/map") as far:
        for ws, who, x, ride in ((a, "asha", 0, "car"), (b, "ben", 30, "foot"), (far, "far", 90, "foot")):
            ws.send_json({"token": token(main, f"{who}@iiitd.ac.in")})
            until(ws, names)
            ws.send_json({"at": [x, 0, 0, ride]})
        until(far, lambda s: len(s.get("where", [])) == 3)
        b.send_json({"honk": True})  # on foot: nothing to honk with
        a.send_json({"honk": "yes"})
        a.send_json({"honk": True})
        seen = []
        until(b, lambda s: seen.append(s) or "honk" in s)
        assert [s["honk"] for s in seen if "honk" in s] == [1]
        b.send_json({"emoji": 1})
        seen = []
        until(far, lambda s: seen.append(s) or s.get("emojis"))
        assert not any("honk" in s for s in seen)


def test_messages_reach_only_who_is_near(main, client, monkeypatch):
    import live_map
    monkeypatch.setattr(live_map, "PAUSE", 0)
    with client.websocket_connect("/ws/map") as a, client.websocket_connect("/ws/map") as b, client.websocket_connect("/ws/map") as far:
        for ws, who, x in ((a, "asha", 0), (b, "ben", 6), (far, "far", 60)):
            ws.send_json({"token": token(main, f"{who}@iiitd.ac.in")})
            until(ws, names)
            ws.send_json({"at": [x, 0, 0, "foot"]})
        until(a, lambda s: len(s.get("where", [])) == 3)
        a.send_json({"say": "  hi\n\u202ethere  " + "x" * 200})
        heard = until(b, lambda s: "said" in s)["said"]
        assert heard[0] == 1 and heard[1].startswith("hi there x") and len(heard[1]) == 80
        assert until(a, lambda s: "said" in s)["said"] == heard
        far.send_json({"say": "anyone?"})
        seen = []
        until(far, lambda s: seen.append(s) or "unheard" in s)
        assert not any("said" in s for s in seen)
        for bad in ("", "   ", 5, None, ["hi"]):
            a.send_json({"say": bad})
        b.send_json({"mute": 1, "on": True})
        assert until(b, lambda s: s.get("muted"))["muted"] == [1]
        a.send_json({"say": "rude"})
        assert until(a, lambda s: "said" in s)["said"] == [1, "rude"]
        b.send_json({"mute": 1, "on": False})
        seen = []
        until(b, lambda s: seen.append(s) or s.get("muted") == [])
        assert not any("said" in s for s in seen)
        a.send_json({"say": "sorry"})
        assert until(b, lambda s: "said" in s)["said"] == [1, "sorry"]


def test_nonsense_is_ignored(main, client):
    with client.websocket_connect("/ws/map") as a:
        a.send_json({"token": token(main, "asha@iiitd.ac.in")})
        for bad in ([1, 2, 3], [1, 2, 3, "rocket"], ["1", 2, 3, "foot"], [5000, 2, 3, "foot"], [True, 2, 3, "foot"], [1, 2, 3, ["foot"]], "x", None):
            a.send_json({"at": bad, "emoji": 99, "name": "yes"})
        a.send_text('{"at": [NaN, 1, 1, "foot"]}')
        a.send_text("[" * 5000)
        a.send_json({"emoji": True})
        a.send_json({"at": [1, 2, 3, "foot"]})
        assert until(a, lambda s: s.get("where")) == {"where": [[1, 1.0, 2.0, 3.0, 0]], "emojis": []}


def test_same_person_twice_and_same_name(main, client):
    with client.websocket_connect("/ws/map") as old, client.websocket_connect("/ws/map") as new, client.websocket_connect("/ws/map") as other:
        old.send_json({"token": token(main, "asha@iiitd.ac.in"), "name": True})
        until(old, names)
        new.send_json({"token": token(main, "ASHA@iiitd.ac.in".lower()), "name": True})
        with pytest.raises(WebSocketDisconnect) as gone:
            until(old, lambda s: False)
        assert gone.value.code == 4409
        other.send_json({"token": token(main, "asha2@iiitd.ac.in"), "name": True})
        new.send_json({"at": [0, 0, 0, "foot"]})
        other.send_json({"at": [5, 0, 0, "foot"]})
        assert names(until(new, lambda s: len(names(s)) == 2)) == ["Asha", "Asha 2"]


def test_full_and_too_much(main, client, monkeypatch):
    import live_map
    monkeypatch.setattr(live_map, "MOST", 1)
    with client.websocket_connect("/ws/map") as a:
        a.send_json({"token": token(main, "asha@iiitd.ac.in")})
        until(a, names)
        assert refused(client, json.dumps({"token": token(main, "ben@iiitd.ac.in")})) == 4429
        for _ in range(80):
            a.send_json({"at": [1, 2, 3, "foot"]})
        with pytest.raises(WebSocketDisconnect) as gone:
            until(a, lambda s: False)
        assert gone.value.code == 4408
