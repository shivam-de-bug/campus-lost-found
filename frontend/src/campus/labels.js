// The names drawn on the maps, the most important first. Both maps leave out a name that would cover another.
import { places } from "./places";

const RANK = { building: 0, gate: 1, pitch: 2, court: 3, sand: 3, paved: 3, garden: 4, parking: 5 };

// Long names go on two lines of about the same length
const wrap = (name) => {
  const words = name.split(" ");
  if (name.length < 12 || words.length < 2) return [name];
  const cuts = words.slice(1).map((_, i) => [words.slice(0, i + 1).join(" "), words.slice(i + 1).join(" ")]);
  return cuts.sort((a, b) => Math.max(...a.map((l) => l.length)) - Math.max(...b.map((l) => l.length)))[0];
};

export const labels = places.map((place) => {
  const lines = wrap(place.name);
  return { place, lines, pin: !place.ring, rank: RANK[place.kind], wide: Math.max(...lines.map((t) => t.length)) * 6.4 + 8, tall: lines.length * 14 + 4 };
}).sort((a, b) => a.rank - b.rank || (b.place.area || 0) - (a.place.area || 0));

export const COUNT_WIDE = 20; // pixels for the number of items beside a name
// The selected place first, then those with the most items
export const inOrder = (selectedId, counts) => {
  const weight = ({ place: { id } }) => {
    const count = counts?.get(id) || 0;
    return id === selectedId ? Infinity : typeof count === "number" ? count : 1;
  };
  return [...labels].sort((a, b) => (weight(a) === weight(b) ? 0 : weight(b) - weight(a)));
};
export const isClear = (box, taken) => taken.every((t) => box[2] < t[0] || box[0] > t[2] || box[3] < t[1] || box[1] > t[3]);
