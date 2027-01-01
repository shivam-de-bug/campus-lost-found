"""Which place on the campus map a written location means."""
import functools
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
