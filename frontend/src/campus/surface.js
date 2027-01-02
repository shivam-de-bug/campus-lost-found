// How high the surface lies that one stands on: the ground with the road, path or court on top of it
import { corners } from "./corners";
import { partAt } from "./banks";
import { HIGH, baseOf, levelAt } from "./levels";
import { lots } from "./parking";
import { PIT, isOnStairs, onStairs, stairSpot, stairs } from "./sports";
import { hostelEntry } from "./yards";
import { isIn, paths, placeById, places, toEdge, widthOf } from "./places";

// The round corners between them
const rounds = corners.map(({ ring }) => ({ ring: [...ring, ring[0]], box: [Math.min(...ring.map((q) => q[0])), Math.max(...ring.map((q) => q[0])), Math.min(...ring.map((q) => q[1])), Math.max(...ring.map((q) => q[1]))] }));
const ways = paths.filter((p) => !p.outside).map((p) => ({ line: p.line, half: widthOf(p) / 2, top: p.kind === "road" ? 0.52 : 0.57,
  box: [Math.min(...p.line.map((q) => q[0])), Math.max(...p.line.map((q) => q[0])), Math.min(...p.line.map((q) => q[1])), Math.max(...p.line.map((q) => q[1]))] }));
const KERB = 0.7;
const isNear = ({ box, half }, p, more) => p[0] > box[0] - half - more && p[0] < box[1] + half + more && p[1] > box[2] - half - more && p[1] < box[3] + half + more;
const paved = places.filter((p) => ["court", "sand", "paved"].includes(p.kind));

// The stairs to the football ground begin level with the road
export const stairTop = levelAt(onStairs(0, 0)) + 0.5;
function stairAt(p) {
  const [out, w] = stairSpot(p), k = Math.min(1, Math.max(0, (out - stairs.first) / (stairs.end - stairs.first)));
  return Math.abs(w) < stairs.half ? stairTop - k * (stairTop - PIT - 0.1) : null;
}
// The stairs and the landing of the Girls Hostel
export const entryTop = hostelEntry && { high: baseOf(placeById.get("girls-hostel")) + 0.08, low: levelAt(hostelEntry.at(0, hostelEntry.road)) + 0.45 };
function entryAt(p) {
  if (!hostelEntry || Math.abs(p[0] - 108) > 14 || Math.abs(p[1] - 111) > 14) return null;
  const [s, o] = hostelEntry.spot(p), { foot, landing, wide, long } = hostelEntry;
  if (o < 0 || o > wide || s < -0.7 || s > long) return null;
  return entryTop.low + (entryTop.high - entryTop.low) * Math.min(1, Math.max(0, (s - foot) / (landing - foot)));
}
// The stairs through the walls at the hostels: the height of the road, of the top, and of the landing at the Girls Hostel
const climbs = new Map();
export function bankHeights(bank) {
  if (!climbs.has(bank)) {
    const [s0, s1] = bank.parts[0];
    climbs.set(bank, [levelAt(bank.frame.at((s0 + s1) / 2, 2)) + 0.5, HIGH + 0.57, entryTop?.high]);
  }
  return climbs.get(bank);
}
function bankStairAt(p) {
  const on = partAt(p);
  if (!on) return null;
  const heights = bankHeights(on.bank), [a, b] = [on.from, on.to].map((f) => (f === 2 ? heights[2] : heights[0] + (heights[1] - heights[0]) * f));
  return a + (b - a) * on.k;
}
export const isByWay = (p, more) => ways.some((w) => isNear(w, p, more) && toEdge(p, w.line) < w.half + more);
export function surfaceAt(p) {
  const step = isOnStairs(p) ? stairAt(p) : null;
  if (step !== null) return step;
  const entry = entryAt(p) ?? bankStairAt(p);
  if (entry !== null) return entry;
  let top = 0;
  for (const w of ways) if (isNear(w, p, KERB)) { const far = toEdge(p, w.line) - w.half; if (far < 0) top = Math.max(top, w.top); else if (far < KERB) top = Math.max(top, 0.32); }
  if (!top && rounds.some((c) => p[0] > c.box[0] && p[0] < c.box[1] && p[1] > c.box[2] && p[1] < c.box[3] && isIn(p, c.ring))) top = 0.52;
  if (!top) top = lots.some((l) => isIn(p, l)) ? 0.14 : paved.some((q) => isIn(p, q.ring)) ? 0.22 : 0.1;
  return levelAt(p) + top;
}
