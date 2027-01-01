// The places on the campus map by name, without the map itself, and which of them a written location means.
import { places, terms } from "../campus/place-names.json";
import { floorName, withoutFloor } from "./floors";

export const GROUPS = [
  ["teaching", "Teaching and research"], ["student-life", "Student life"], ["living", "Hostels and homes"],
  ["sports", "Sports"], ["services", "Services"], ["gardens", "Gardens"], ["gates", "Gates"], ["parking", "Parking"],
];
export const MAIN_DESK = "Student Centre security desk"; // where students collect items, unless staff keep one elsewhere

export const MAX_VISITED = 8; // places that a lost report can name besides its own; the server takes as many

export const mapPlaces = places;
const byId = new Map(places.map((p) => [p.id, p]));
const patterns = terms.map(([term, id]) => [new RegExp(`\\b${term}\\b`, "g"), id]);
const read = new Map();

// The id of the place, or null if the text names none, or several with none of them first.
// The server does the same in backend/places.py.
export function placeOf(text) {
  const plain = (text || "").toLowerCase().replace(/&/g, " and ").replace(/[^a-z0-9]+/g, " ").trim();
  if (!read.has(plain)) {
    const found = new Map();
    let rest = plain;
    for (const [pattern, id] of patterns) { // the longest names come first, so "Old Academic Block" is not "Academic Block"
      rest = rest.replace(pattern, (words, start) => { if (id) found.set(start, id); return "#".repeat(words.length); });
    }
    read.set(plain, found.get(0) || (new Set(found.values()).size === 1 ? [...found.values()][0] : null));
  }
  return read.get(plain);
}

// The place on the map of a desk by its name; without one the main desk
export const deskId = (desk) => (!desk || desk === "Security Desk" ? "student-centre" : placeOf(desk)); // "Security Desk" is from an older server
export const placeName = (id) => byId.get(id)?.name;
export const placeIdOf = (item) => item.place_id ?? placeOf(item.location);
// What the lists and filters call the place of an item: its name on the map, or else what was written
export const placeLabel = (item) => placeName(placeIdOf(item)) || (item.location || "").trim();
export const placeLabels = (items) => {
  const all = new Map(); // "Hotel" and "hotel" are one place
  for (const label of items.map(placeLabel)) if (label && !all.has(label.toLowerCase())) all.set(label.toLowerCase(), label);
  return [...all.values()].sort((a, b) => a.localeCompare(b));
};
// Items that somebody is still looking for. Students don't see those that are kept for somebody else.
export const forMap = (items, staff) => items.filter(({ status, pickup }) => !["claimed", "resolved"].includes(status) && (status !== "ready" || staff || Boolean(pickup)));
export const isAtPlace = (item, label) => placeLabel(item).toLowerCase() === label.toLowerCase();

// Puts a chosen place in front of what is written already: "2nd floor" becomes "Library, 2nd floor"
export const withPlace = (text, id, floor = null) => {
  const more = placeOf(text) ? "" : text.trim();
  return [placeName(id), ...(floor === null ? [more] : [floorName(floor), withoutFloor(more)])].filter(Boolean).join(", ");
};
