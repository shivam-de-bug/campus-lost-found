"""Small photos for cards, and packed lists. Run: python -m pytest test_speed.py"""
import io
import os

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app_for_tests import auth, load_app

ME = "loser@iiitd.ac.in"


@pytest.fixture(scope="module")
def main(tmp_path_factory):
    app_main = load_app(tmp_path_factory.mktemp("app"))
    exif = Image.Exif()
    exif[0x010E] = "secret-metadata"
    exif[0x0112] = 6  # held upright: shown turned
    big = Image.effect_noise((1600, 1200), 60).convert("RGB")
    for folder, name in ((app_main.LOST_DIR, "lost_1_a.jpg"), (app_main.FOUND_DIR, "2_b.jpg")):
        big.save(os.path.join(folder, name), quality=86, exif=exif)
    with open(os.path.join(app_main.LOST_DIR, "lost_3_c.jpg"), "wb") as f:
        f.write(b"not an image")
    items = [{"filename": "lost_1_a.jpg", "status": "lost", "reported_by": ME, "description": "keys"},
             {"filename": "2_b.jpg", "status": "held", "reported_by": "finder@iiitd.ac.in", "description": "bag"},
             {"filename": "lost_3_c.jpg", "status": "lost", "reported_by": ME, "description": "broken"}]
    app_main.matcher.metadata = items + [{"filename": f"no_image_{n}", "status": "lost", "description": "a long text " * 5} for n in range(30)]
    return app_main


@pytest.fixture(scope="module")
def client(main):
    return TestClient(main.app)


def links(client, headers):
    return {n: p for i in client.get("/all-found", headers=headers).json()["items"] for n, p in i["photo_links"].items()}


def test_a_card_gets_a_small_photo_that_is_turned_right_and_has_no_metadata(main, client):
    link = links(client, auth(main, ME))["lost_1_a.jpg"]
    full, small = client.get(link), client.get(link + "&small=1")
    img = Image.open(io.BytesIO(small.content))
    assert img.size == (480, 640) and not img.getexif()
    assert len(small.content) < len(full.content) / 3
    assert small.headers["cache-control"].startswith("private")


def test_small_needs_the_same_link(main, client):
    link = links(client, auth(main, ME))["lost_1_a.jpg"]
    assert client.get("/lost_items/lost_1_a.jpg?small=1").status_code == 401
    assert client.get(link.replace("sig=", "sig=x") + "&small=1").status_code == 401


def test_a_found_photo_stays_blurred_for_students(main, client):
    link = links(client, auth(main, ME))["2_b.jpg"]
    assert client.get(link).content == client.get(link + "&small=1").content


def test_a_photo_that_cannot_be_shrunk_comes_as_it_is(main, client):
    link = links(client, auth(main, ME))["lost_3_c.jpg"]
    assert client.get(link + "&small=1").content == b"not an image"


def test_lists_are_packed_and_photos_are_not(main, client):
    headers = {**auth(main, ME), "Accept-Encoding": "gzip"}
    assert client.get("/all-found", headers=headers).headers.get("content-encoding") == "gzip"
    assert "content-encoding" not in client.get(links(client, headers)["lost_1_a.jpg"], headers=headers).headers
