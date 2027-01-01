// The floor a written location names, and how floors are called. The server reads them the same way in backend/places.py.
const WORDS = "ground first second third fourth fifth sixth seventh eighth ninth tenth eleventh".split(" ");
const FLOOR = new RegExp(`\\b(?:(${WORDS.join("|")})|(\\d{1,2}) ?(?:st|nd|rd|th)?) floor\\b|\\bfloor (\\d{1,2})\\b`);

export function floorOf(text) {
  const found = (text || "").toLowerCase().replace(/&/g, " and ").replace(/[^a-z0-9]+/g, " ").trim().match(FLOOR);
  if (!found) return null;
  return found[1] ? WORDS.indexOf(found[1]) : Number(found[2] ?? found[3]);
}

const nth = (n) => `${n}${{ 1: "st", 2: "nd", 3: "rd" }[n % 100 > 10 && n % 100 < 14 ? 0 : n % 10] || "th"}`;
export const shortFloor = (n) => (n ? nth(n) : "Ground");
export const floorName = (n) => (n ? `${nth(n)} floor` : "ground floor");
// The text without the floor in it
export const withoutFloor = (text) => text.replace(new RegExp(`\\b(?:${WORDS.join("|")}|\\d{1,2} ?(?:st|nd|rd|th)?) floor\\b|\\bfloor \\d{1,2}\\b`, "i"), "").replace(/^[\s,]+|[\s,]+$/g, "").replace(/,\s*,/g, ",");
