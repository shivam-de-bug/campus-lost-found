// The parking areas: paved, with marked bays. OpenStreetMap has one point for each and no outline. The main one fills the
// block between its four roads, the other two are bays beside the road at their point. Bays and sizes are estimates.
import { places, roadParking, toEdge } from "./places";

const CAR = { wide: 2.6, deep: 4.9 }, BIKE = { wide: 1.05, deep: 2.1 };
const doors = places.filter((p) => p.entrances).flatMap((p) => p.entrances.map(({ at, out }) => [at, [at[0] + out[0] * 16, at[1] + out[1] * 16]]));
const has = (id) => places.some((p) => p.id === id);
// A piece of ground beside the line from `a` to `b`: `from` to `to` metres to its left, or to its right when negative
function beside(a, b) {
  const long = Math.hypot(b[0] - a[0], b[1] - a[1]), t = [(b[0] - a[0]) / long, (b[1] - a[1]) / long];
  return { long, t, at: (u, v) => [a[0] + t[0] * u - t[1] * v, a[1] + t[1] * u + t[0] * v] };
}
const box = (at, u0, u1, v0, v1) => [at(u0, v0), at(u1, v0), at(u1, v1), at(u0, v1), at(u0, v0)];

// `shades`: green strips with large trees, whose crowns cover the cars
export const lots = [], planters = [], shades = [], bays = [], bayLines = [];
// Charging points for electric cars at the head of some bays, asked for by the project owner; their spots are estimates
export const chargers = [], chargingBays = [];
// A fixed number from 0 to 1 for each bay, so that the same ones are taken every time
export const part = (n) => { const x = Math.sin(n * 127.1 + 3.7) * 43758.5453; return x - Math.floor(x); };
export const takenBays = () => bays.map((b, n) => ({ ...b, n })).filter(({ n }) => part(n) < 0.78);
// Bays in a row. `green`: every so many bays is a planter with a tree.
// `charging`: so many bays have a charging point, which stands at the side of the line, or at the far end when `isFar`
function row(a, b, away, kind, green = 0, charging = 0, isFar = false) {
  const { wide, deep } = kind === "car" ? CAR : BIKE, { long, t, at } = beside(a, b), s = Math.sign(away), count = Math.floor(long / wide);
  let last = false, left = charging;
  for (let i = 0; i < count; i += 1) {
    const mid = at((i + 0.5) * wide, away + (s * deep) / 2), isGreen = green && i % green === green - 1;
    const isOpen = doors.every((d) => toEdge(mid, d) > 3.4); // the way to an entrance stays free
    if (isOpen && isGreen) planters.push(box(at, i * wide + 0.15, (i + 1) * wide - 0.15, away + s * 0.2, away + s * (deep - 0.3)));
    else if (isOpen) {
      bays.push({ at: mid, turn: Math.atan2(t[0] * s, -t[1] * s), kind });
      if (left > 0) {
        left -= 1;
        chargingBays.push(box(at, i * wide + 0.12, (i + 1) * wide - 0.12, away + s * 0.1, away + s * (deep - 0.1)));
        chargers.push({ at: at((i + 0.5) * wide, isFar ? away + s * (deep + 0.3) : away - s * 0.3), turn: Math.atan2(t[0] * s, -t[1] * s) + (isFar ? Math.PI : 0) }); // looks at the bay
      }
    }
    if (isOpen || last) bayLines.push([at(i * wide, away), at(i * wide, away + s * deep)]);
    if (isOpen && i === count - 1) bayLines.push([at(long - (long - count * wide), away), at(count * wide, away + s * deep)]);
    last = isOpen;
  }
}
if (has("parking-main")) {
  lots.push([[-81, -140.1], [-23.6, -139], [-24, -163.3], [-24.4, -167], [-25.8, -169.2], [-29, -170.8], [-33.4, -170.9], [-81, -166.7], [-81, -140.1]]);
  row([-76, -142.3], [-27, -141.4], -0.2, "car", 4, 6);
  row([-76, -165], [-32, -168.8], 0.2, "car", 4);
  const middle = beside([-74, -152.2], [-30, -153.3]);
  planters.push(box(middle.at, 0, middle.long, -0.9, 0.9));
  row([-73, -152.2], [-31, -153.3], -1.1, "bike");
}
// Beside the road, which is 5 m wide
function roadside(a, b, side, kind = "car", green = 0, charging = 0) {
  const { long, at } = beside(a, b), deep = (kind === "car" ? CAR : BIKE).deep;
  lots.push(box(at, -0.6, long + 0.6, side * 1, side * (3.2 + deep)));
  row(a, b, side * 3.1, kind, green, charging, true);
}
if (has("parking-lecture-halls")) for (const [a, b] of roadParking.lines) {
  const { long, at } = beside(a, b), back = 3.1 + CAR.deep;
  lots.push(box(at, -0.6, long + 0.6, 1, back + 0.2));
  shades.push(box(at, -0.6, long + 0.6, back + 0.2, roadParking.reach - 0.2));
  row(a, b, 3.1, "car", 0, 2, true);
}
if (has("parking-hostel")) { roadside([208.6, 161.4], [203.7, 151.2], 1, "car", 3, 2); roadside([201.6, 146.5], [192.8, 133.4], 1, "car", 3); roadside([199.5, 143.4], [192.8, 133.4], -1, "bike"); }
