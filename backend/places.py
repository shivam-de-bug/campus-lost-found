"""Which place on the campus map a written location means."""
import functools
import math
import re

from campus_places import PLACES, TERMS

MAIN_DESK = "Student Centre security desk"  # where students collect items, unless staff keep one elsewhere

PLACE_BY_ID = {p["id"]: p for p in PLACES}
_TERMS = [(re.compile(rf"\b{term}\b"), place) for term, place in TERMS]


def _plain(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower().replace("&", " and ")).strip()


@functools.lru_cache(maxsize=4096)
def place_of(text: str | None) -> str | None:
    """The id of the place, or None if the text names none, or several with none of them first.
    The website does the same in frontend/src/utils/places.js."""
    rest, found = _plain(text or ""), {}
    for pattern, place in _TERMS:  # the longest names come first, so "Old Academic Block" is not "Academic Block"
        for match in pattern.finditer(rest):
            if place:
                found.setdefault(match.start(), place)
        rest = pattern.sub(lambda m: "#" * len(m.group()), rest)
    return found[0] if 0 in found else next(iter(found.values())) if len(set(found.values())) == 1 else None


_FLOORS = "ground first second third fourth fifth sixth seventh eighth ninth tenth eleventh".split()
_FLOOR = re.compile(rf"\b(?:({'|'.join(_FLOORS)})|(\d{{1,2}}) ?(?:st|nd|rd|th)?) floor\b|\bfloor (\d{{1,2}})\b|\b(lower level|basement)\b")


def floor_of(text: str | None) -> int | None:
    """The floor a written location names, 0 for the ground floor and -1 for a level below it. The website does the same in places.js."""
    match = _FLOOR.search(_plain(text or ""))
    if not match:
        return None
    if match[4]:
        return -1
    return _FLOORS.index(match[1]) if match[1] else int(match[2] or match[3])


MOST_VISITED = 8


def clean_visited(text: str | None) -> str | None:
    """The ids of the places a person went to, without unknown ones."""
    ids = [i for i in dict.fromkeys(part.strip() for part in (text or "").split(",")) if i in PLACE_BY_ID]
    return ",".join(ids[:MOST_VISITED]) or None


def was_at(item: dict, place_id: str | None) -> bool:
    """Whether a lost report names this place among the others the person went to."""
    return bool(place_id) and place_id in (item.get("visited") or "").split(",")


CAMPUS = (28.5456, 77.2732)  # about the middle, only to refuse a spot that is somewhere else


def metres_apart(a: tuple, b: tuple) -> float:
    return math.hypot((a[0] - b[0]) * 110_800, (a[1] - b[1]) * 97_800)


def read_spot(text: str | None) -> tuple | None:
    """An exact spot, kept as "latitude,longitude". None if it is no spot on the campus."""
    match = re.fullmatch(r"(\d{2}\.\d{1,7}),(\d{2}\.\d{1,7})", (text or "").strip())
    spot = match and (float(match[1]), float(match[2]))
    return spot if spot and metres_apart(spot, CAMPUS) < 800 else None


def clean_spot(text: str | None) -> str | None:
    return text.strip() if read_spot(text) else None
