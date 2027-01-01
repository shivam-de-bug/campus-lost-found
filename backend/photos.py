"""Decides who gets an original item photo and who gets a blurred copy.

<img> tags cannot send an Authorization header, so API responses, which already require a
login, hand out signed links that expire. Without a valid signature nothing is served.
"""
import hashlib
import hmac
import io
import json
import os
import time
from functools import lru_cache
from urllib.parse import quote

from PIL import Image, ImageFilter, ImageOps

HOUR = 3600
LINK_HOURS = 12
# The photo is reduced to this many pixels on its longest side before being enlarged again,
# so the detail is gone from the file rather than merely hidden.
BLUR_DETAIL = 20
PREVIEW_SIZE = 320
CLEAN_SIZE = 1600
SMALL_SIZE = 640  # for cards and lists


def _signature(secret: str, folder: str, filename: str, expires: int) -> str:
    msg = f"photo:{folder}/{filename}:{expires}".encode()
    return hmac.new(secret.encode(), msg, hashlib.sha256).hexdigest()


LOST_REPORT_PREFIXES = ("lost_", "tg_lost_")


def folder_for(filename: str) -> str:
    return "lost_items" if filename.startswith((*LOST_REPORT_PREFIXES, "tip_")) else "found_items"


def signed_url(secret: str, folder: str, filename: str, path: str = "") -> str:
    """Link to one file, valid for about 12 hours. path overrides the default /folder/filename."""
    # Rounded to the hour so the link stays the same between refreshes and can be cached.
    expires = (int(time.time()) // HOUR + LINK_HOURS + 1) * HOUR
    sig = _signature(secret, folder, filename, expires)
    return f"{path or f'/{folder}/{quote(filename)}'}?expires={expires}&sig={sig}"


def signed_path(secret: str, filename: str) -> str:
    return signed_url(secret, folder_for(filename), filename)


def blurred_path(secret: str, filename: str) -> str:
    # Signed under its own name, so it cannot be turned into a link to the original.
    folder = folder_for(filename)
    # "blurred=1" only tells the page not to blur it a second time; the signature decides what is sent.
    return signed_url(secret, f"blurred/{folder}", filename, f"/{folder}/{quote(filename)}") + "&blurred=1"


def unedited_path(secret: str, filename: str) -> str:
    """The photo as it was uploaded. The usual copy has faces and ID numbers blurred, but staff
    need them to see whose item it is, and the reporter took the photo. Signed under its own name, like the blurred copy."""
    folder = folder_for(filename)
    return signed_url(secret, f"unedited/{folder}", filename, f"/{folder}/{quote(filename)}")


def clean_path(secret: str, filename: str) -> str:
    """The clear photo for a student who passed the ownership check, without the camera and
    location details that the finder's phone may have stored in it."""
    folder = folder_for(filename)
    return signed_url(secret, f"clean/{folder}", filename, f"/{folder}/{quote(filename)}")


def is_valid(secret: str, folder: str, filename: str, expires, sig) -> bool:
    try:
        expires = int(expires)
    except (TypeError, ValueError):
        return False
    if expires < time.time() or not sig:
        return False
    return hmac.compare_digest(_signature(secret, folder, filename, expires).encode(), str(sig).encode())


def is_staff(user: dict | None) -> bool:
    return bool(user) and user.get("role") in ("guard", "admin")


def is_reporter(item: dict, user: dict | None) -> bool:
    email = ((user or {}).get("email") or "").strip().lower()
    return bool(email) and (item.get("reported_by") or "").strip().lower() == email


def photo_names(item: dict) -> list:
    names = [item.get("filename")]
    extra = item.get("extra_photos")
    if isinstance(extra, str) and extra:
        try:
            extra = json.loads(extra)
        except ValueError:
            extra = None
    if isinstance(extra, list):
        names += extra
    return [n for n in names if isinstance(n, str) and n and not n.startswith("text_")]


def links_for(secret: str, item: dict, user: dict | None) -> dict:
    """{filename: signed path} for every photo of the item: as uploaded for staff and its
    reporter. Others get lost items with private details blurred, and only a fully blurred preview of
    found ones. Nothing without a login."""
    if not user:
        return {}
    if is_staff(user) or is_reporter(item, user):
        link = unedited_path
    else:
        link = signed_path if item.get("status") == "lost" else blurred_path
    return {name: link(secret, name) for name in photo_names(item)}


def safe_file(directory: str, filename: str) -> str | None:
    if not filename or filename != os.path.basename(filename) or "\\" in filename or ":" in filename or filename.startswith("."):
        return None
    path = os.path.join(directory, filename)
    return path if os.path.isfile(path) else None


def blurred_copy(path: str) -> bytes | None:
    """JPEG bytes of a blurred copy, or None if the file cannot be read as an image."""
    try:
        return _blur(path, os.path.getmtime(path))
    except Exception as e:
        print(f"PHOTO: could not blur {os.path.basename(path)}: {e}")
        return None


def clean_copy(path: str) -> bytes | None:
    """JPEG bytes of the photo with nothing hidden and no metadata, or None if it cannot be read."""
    try:
        with Image.open(path) as src:
            img = ImageOps.exif_transpose(src).convert("RGB")
        img.thumbnail((CLEAN_SIZE, CLEAN_SIZE))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=88)
        return buf.getvalue()
    except Exception as e:
        print(f"PHOTO: could not copy {os.path.basename(path)}: {e}")
        return None


def small_copy(path: str) -> bytes | None:
    """JPEG bytes of the photo in the size of a card, without metadata, or None if it cannot be read."""
    try:
        return _small(path, os.path.getmtime(path))
    except Exception as e:
        print(f"PHOTO: could not shrink {os.path.basename(path)}: {e}")
        return None


@lru_cache(maxsize=512)
def _small(path: str, _mtime: float) -> bytes:
    with Image.open(path) as src:
        src.draft("RGB", (SMALL_SIZE * 2, SMALL_SIZE * 2))  # large JPEGs are read faster that way
        img = ImageOps.exif_transpose(src).convert("RGBA")
    img.thumbnail((SMALL_SIZE, SMALL_SIZE))
    base = Image.new("RGB", img.size, "white")
    base.paste(img, mask=img.getchannel("A"))
    buf = io.BytesIO()
    base.save(buf, "JPEG", quality=80)
    return buf.getvalue()


@lru_cache(maxsize=512)
def _blur(path: str, _mtime: float) -> bytes:
    with Image.open(path) as src:
        img = ImageOps.exif_transpose(src).convert("RGBA")
    base = Image.new("RGB", img.size, "white")
    base.paste(img, mask=img.getchannel("A"))
    w, h = base.size
    longest = max(w, h)

    def fit(n):
        return max(1, round(w * n / longest)), max(1, round(h * n / longest))

    small = base.resize(fit(BLUR_DETAIL), Image.Resampling.BOX)
    out = small.resize(fit(PREVIEW_SIZE), Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(8))
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=75)  # a new file, so no camera or location metadata is carried over
    return buf.getvalue()
