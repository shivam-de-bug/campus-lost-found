// Greenery and ground details for both maps, in metres. None of it is surveyed: trees and shrubs fill the free ground
// beside mapped roads, gardens and courts, and the lines on the courts are the usual ones. Everything keeps clear of
// mapped roads, paths, buildings and entrances, and comes out the same every time.
import { corners } from "./corners";
import { edge, isFar, isIn, paths, places, toEdge, widthOf } from "./places";
import { bayLines, chargers, chargingBays, lots, planters, shades } from "./parking";
import { isOnBank } from "./banks";
import { fence, isOnWall } from "./sports";
import { kioskYards } from "./kiosks";
import { levelAt } from "./levels";
import { duct, generatorYard, grove, isAtEntry, isAtRack, plantation, rack, rocky, rockyPatches } from "./yards";

let seed = 7;
const random = () => { // a small fixed-seed generator
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
const apart = (a, b) => { const x = a[0] - b[0], y = a[1] - b[1]; return Math.sqrt(x * x + y * y); };

// Points along a line, `step` apart and `away` to its left (right when negative)
function beside(line, step, away) {
  const out = [];
  for (let i = 1, left = step / 2; i < line.length; i += 1) {
    const [a, b] = [line[i - 1], line[i]], long = apart(a, b), t = [(b[0] - a[0]) / long, (b[1] - a[1]) / long];
    for (; left < long; left += step) out.push([a[0] + t[0] * left - t[1] * away, a[1] + t[1] * left + t[0] * away]);
    left -= long;
  }
  return out;
}

const buildings = places.filter((p) => p.kind === "building");
const rings = buildings.flatMap((p) => (p.wing ? [p.ring, p.wing] : [p.ring]));
// The IIITD sign: letters on a round planter with steps. `facing` looks away from the courtyard of the Girls Hostel, as in the
// project owner's photograph. Radii and heights in metres are estimates.
const spot = places.find((p) => p.id === "iiitd-sign"), middle = (box) => [(box.left + box.right) / 2, (box.bottom + box.top) / 2];
export const sign = { at: middle(spot.box), facing: [-0.987, 0.161], tiers: [7.7, 7.2, 6.7, 6.2], step: 0.45, kerb: 8.6 };
const grounds = places.filter((p) => p.ring && p.kind !== "building" && p !== spot);
const gardens = grounds.filter((p) => p.kind === "garden"), courts = grounds.filter((p) => p.kind !== "garden");
const pins = places.filter((p) => !p.ring), gates = pins.filter((p) => p.kind === "gate");
const doors = buildings.flatMap((p) => p.entrances.map(({ at, out }) => [at[0] + out[0] * 3, at[1] + out[1] * 3]));
const awayFrom = (p, list, metres) => list.every((ring) => isFar(p, ring, metres) || (!isIn(p, ring) && toEdge(p, ring) > metres));
const onPath = (p, spare, list = paths) => list.some((q) => !isFar(p, q.line, widthOf(q) / 2 + spare) && toEdge(p, q.line) < widthOf(q) / 2 + spare);

// The two parks by the faculty homes: an oval play area, and around the larger one a walk. Asked for by the project owner; not surveyed.
const oval = ({ at: [x, y], rx, ry }, far = 0, steps = 40) => Array.from({ length: steps + 1 }, (_, i) => { const w = (i * 2 * Math.PI) / steps; return [x + (rx + far) * Math.cos(w), y + (ry + far) * Math.sin(w)]; });
export const parks = [{ at: [-216.6, -188], rx: 7.2, ry: 13.5, big: true }, { at: [-183, -158], rx: 5, ry: 5 }].filter((p) => isIn(p.at, edge.ring));
export const playGround = parks.map((p) => oval(p));
export const walks = parks.filter((p) => p.big).flatMap((p) => {
  const [inner, outer] = [oval(p, 0.5), oval(p, 2)], [x, y] = p.at, side = x + p.rx + 1.4;
  return [...inner.slice(1).map((q, i) => [inner[i], outer[i], outer[i + 1], q]), [[side, y - 0.8], [side + 3.6, y - 0.8], [side + 3.6, y + 0.8], [side, y + 0.8]], [[x - 0.3, y + p.ry + 1.5], [x + 1.3, y + p.ry + 1.5], [x + 1.3, y + 23.5], [x - 0.3, y + 23.5]]];
});
const inPark = (p, spare) => parks.some((q) => ((p[0] - q.at[0]) / (q.rx + spare)) ** 2 + ((p[1] - q.at[1]) / (q.ry + spare)) ** 2 < 1 || (q.big && apart(p, [q.at[0] + 0.5, q.at[1] + 26]) < 5 + spare));

// The plot of the courts is surfaced up to the roads and up to the next court, as the project owner says, and not only where
// one plays. OpenStreetMap has the courts alone. At the roads it ends below the wall.
export const aprons = [
  { colour: "apron", near: ["tennis-court", "basketball-court"], ring: [[111.3, 194.1], [118.7, 184], ...fence.onWall, [95.2, 215.9], [111.3, 194.1]] },
  { colour: "sand", near: ["volleyball-court"], ring: [[81.4, 205.8], [95.2, 215.9], fence.onWall.at(-1), [78.8, 208.9], [81.4, 205.8]] },
].filter((a) => a.near.every((id) => places.some((p) => p.id === id)));
const plots = [...aprons];
aprons.push(...lots.map((ring) => ({ colour: "parking", ring })), ...chargingBays.map((ring) => ({ colour: "charging", ring, high: 0.11 })), ...[...planters, ...shades].map((ring) => ({ colour: "garden", ring, high: 0.14 })), ...(rocky ? [{ colour: "rock", ring: rocky }] : []), ...rockyPatches.map((ring) => ({ colour: "rock", ring, high: 0.09 })),
  ...kioskYards.map((ring) => ({ colour: "paved", ring, high: 0.11 })),
  ...(rack ? [{ colour: "paved", ring: [[-3.9, 1.5], [3.9, 1.5], [3.9, 4.7], [-3.9, 4.7], [-3.9, 1.5]].map(([u, v]) => rack.at(u, v)), high: 0.12 }] : []));
const onLot = (p, spare) => [...lots, ...shades].some((ring) => !isFar(p, ring, spare) && (isIn(p, ring) || toEdge(p, ring) < spare));
const bare = [rocky, ...rockyPatches].filter(Boolean);
const onRock = (p) => bare.some((ring) => isIn(p, ring));
// Kept clear, as the project owner says: the ground between the Sports Block and the football ground. Also the hostel's entry and the plates.
const fieldSide = [[36, 112], [46, 104], [69, 180], [61, 198], [49.5, 184.5], [54.5, 173.5], [36, 112]];
const isKept = (p, r) => isIn(p, fieldSide) || toEdge(p, fieldSide) < r * 0.6 || isAtEntry(p, r) || isAtRack(p, r * 0.5) || isOnBank(p, r);
// No hedge between the road and the football ground, where one comes in
const gateSide = [[38, 99], [72, 82], [79, 92], [60, 104], [46, 112], [38, 108], [38, 99]];
// On the open ground beside the field, north of the Sports Block, stands one large tree with a hedge around it
export const island = { at: [50.2, 187], r: 3.7 };
const onIsland = (p, r) => apart(p, island.at) < island.r + 3.5 + r;
// Around the hostels stand few trees, but for rows at their entrances
const hostels = places.filter((p) => ["girls-hostel", "old-boys-hostel", "new-boys-hostel"].includes(p.id));
const byHostel = (p) => !(grove && isIn(p, grove)) && hostels.some((h) => p[0] > h.box.left - 15 && p[0] < h.box.right + 15 && p[1] > h.box.bottom - 15 && p[1] < h.box.top + 15 && (isIn(p, h.ring) || toEdge(p, h.ring) < 15));
const onApron = (p, spare) => plots.some((a) => !isFar(p, a.ring, spare) && (isIn(p, a.ring) || toEdge(p, a.ring) < spare));

const isFree = (p, r) => !isKept(p, r) && isIn(p, edge.ring) && toEdge(p, edge.ring) > r + 0.6 && awayFrom(p, rings, r + 0.9)
  && courts.every((c) => awayFrom(p, [c.ring], r + (c.kind === "pitch" ? 0.4 : 2.5))) && !inPark(p, r + 3) && !onApron(p, r * 0.5) && !isOnWall(p, r * 0.4) && !onLot(p, r * 0.4) && !onPath(p, r + 0.5) && pins.every((q) => apart(q.at, p) > 7) && doors.every((d) => apart(d, p) > 6);

// Benches along the edge of every park, turned to its middle. Asked for by the project owner; not surveyed.
export const seats = [];
for (const { ring } of gardens) for (const side of [1, -1]) {
  for (const at of beside(ring, 9, side * 4)) {
    if (!isIn(at, ring) || toEdge(at, ring) < 3.5 || !isFree(at, 1) || seats.some((s) => apart(s.at, at) < 7.5)) continue;
    const i = ring.slice(1).reduce((best, b, n) => (toEdge(at, [ring[n], b]) < toEdge(at, [ring[best], ring[best + 1]]) ? n : best), 0), [a, b] = [ring[i], ring[i + 1]], long = apart(a, b);
    const n = [(-(b[1] - a[1]) / long) * side, ((b[0] - a[0]) / long) * side];
    seats.push({ at, turn: (Math.atan2(n[0], -n[1]) * 180) / Math.PI });
  }
}

const planted = [];
function plant(p, spacing) {
  const r = 1.4 + random() ** 2 * 1.5, at = [p[0] + random() * 1.6 - 0.8, p[1] + random() * 1.6 - 0.8];
  if (onRock(at) && random() < 0.8) return; // few trees between the rocks
  if (gardens.some((g) => isIn(at, g.ring)) || (byHostel(at) && random() < 0.84)) return;
  if (planted.every((t) => apart(t.at, at) > spacing) && seats.every((s) => apart(s.at, at) > 2.6) && isFree(at, r)) planted.push({ at, r, high: r * (2.2 + random() * 0.5), tone: random(), turn: random() * 6.28 });
}
for (const path of paths.filter((p) => p.kind === "road" && !p.outside)) {
  for (const side of [1, -1]) beside(path.line, 5.5, side * (widthOf(path) / 2 + 3.4)).forEach((p) => plant(p, 4.2));
}
// The parks are open lawns with a row of the same tree along their edge, as the project owner says
for (const { ring } of gardens) for (const side of [1, -1]) for (const at of beside(ring, 1.5, side * 2.7)) {
  if (!isIn(at, ring) || toEdge(at, ring) < 2.5 || planted.some((t) => apart(t.at, at) < 6) || seats.some((s) => apart(s.at, at) < 2.3) || onPath(at, 1.3) || !awayFrom(at, rings, 2.6)) continue;
  if (pins.every((q) => apart(q.at, at) > 4) && doors.every((d) => apart(d, at) > 4)) planted.push({ at, r: 1.9, high: 4.9, tone: 0.42, turn: random() * 6.28 });
}
for (const { ring } of courts) for (const side of [1, -1]) beside(ring, 5, side * 3.6).forEach((p) => plant(p, 4.6));
for (const side of [1, -1]) beside(edge.ring, 5, side * 3.2).forEach((p) => plant(p, 4.4));
// Groves on whatever ground is left
for (let i = 0; i < 16000; i += 1) plant([edge.box.left + random() * (edge.box.right - edge.box.left), edge.box.bottom + random() * (edge.box.top - edge.box.bottom)], 3.7);

// Trees between the rocks beside the Old Boys Hostel too, as the project owner asked. Counted by itself, so that the rest stays as it is.
let sown = 7;
const chance = () => { sown = (sown * 16807) % 2147483647; return sown / 2147483647; };
const rockBox = rocky && [Math.min(...rocky.map((p) => p[0])), Math.min(...rocky.map((p) => p[1])), Math.max(...rocky.map((p) => p[0])), Math.max(...rocky.map((p) => p[1]))];
const onRocky = () => [rockBox[0] + chance() * (rockBox[2] - rockBox[0]), rockBox[1] + chance() * (rockBox[3] - rockBox[1])];
if (rocky) for (let i = 0; i < 900; i += 1) {
  const at = onRocky(), r = 1.3 + chance() * 1.1, [tone, turn, tall] = [chance(), chance() * 6.28, chance()];
  if (isIn(at, rocky) && planted.every((t) => apart(t.at, at) > 3.9) && isFree(at, r)) planted.push({ at, r, high: r * (2.2 + tall * 0.5), tone, turn });
}

// A row of shade trees inside the campus wall, as the project owner asked. Also counted by itself.
let rimSeed = 29;
const rimChance = () => { rimSeed = (rimSeed * 16807) % 2147483647; return rimSeed / 2147483647; };
for (const side of [1, -1]) for (const at of beside(edge.ring, 1.2, side * 2)) {
  const r = 1.5 + rimChance() * 0.6, [tone, turn, tall] = [rimChance() * 0.92, rimChance() * 6.28, rimChance()];
  if (!isIn(at, edge.ring) || toEdge(at, edge.ring) < 1.5 || planted.some((t) => apart(t.at, at) < 4.4) || onPath(at, 0.7) || !awayFrom(at, rings, 2.1) || !awayFrom(at, courts.map((c) => c.ring), 1)) continue;
  if (isKept(at, 0.4) || isOnWall(at, 0.4) || onLot(at, 0.3) || onApron(at, 0.4) || inPark(at, 1) || onIsland(at, 1) || (plantation && isIn(at, plantation)) || gates.some((g) => apart(g.at, at) < 6) || doors.some((d) => apart(d, at) < 4)) continue;
  planted.push({ at, r, high: r * (2.3 + tall * 0.4), tone, turn });
}
for (let i = planted.length - 1; i >= 0; i -= 1) if (onIsland(planted[i].at, planted[i].r)) planted.splice(i, 1);
planted.push({ at: island.at, r: 3, high: 7.4, tone: 0.42, turn: 1 });

const yardRings = [generatorYard, duct].filter(Boolean).map((y) => y.ring);
// Lamps along the roads
export const lamps = paths.filter((p) => p.kind === "road" && !p.outside).flatMap((road, n) => beside(road.line, 26, (n % 2 ? 1 : -1) * (widthOf(road) / 2 + 1.1)))
  .filter((p, i, all) => isIn(p, edge.ring) && toEdge(p, edge.ring) > 0.9 && !onPath(p, 0.5) && !onLot(p, 0.3) && awayFrom(p, rings, 1) && awayFrom(p, courts.map((c) => c.ring), 0.3)
    && pins.every((q) => apart(q.at, p) > 5) && doors.every((d) => apart(d, p) > 3) && all.slice(0, i).every((q) => apart(p, q) > 12))
  .map((at) => ({ at, turn: 0 }))
  .filter(({ at }) => !corners.some((c) => isIn(at, [...c.ring, c.ring[0]])));
// None on the sign, none in front that would hide its letters, and none at the generators and the air duct
export const trees = planted.filter(({ at, r }) => {
  const [e, n] = [at[0] - sign.at[0], at[1] - sign.at[1]], front = e * sign.facing[0] + n * sign.facing[1], side = Math.abs(e * sign.facing[1] - n * sign.facing[0]);
  return Math.hypot(e, n) > sign.kerb + r && !(front > 0 && front < 24 && side < 7 + front * 0.3) && awayFrom(at, yardRings, r + 0.5) && !(plantation && isIn(at, plantation)) && lamps.every((l) => apart(l.at, at) > r * 0.8 + 0.3);
});
// One in every planter of the parking, and along the long one. They are wide, so that they shade the cars.
for (const ring of planters) {
  const long = apart(ring[0], ring[1]), deep = apart(ring[1], ring[2]), count = Math.max(1, Math.round(Math.max(long, deep) / 5)), ends = long > deep ? [[ring[0], ring[3]], [ring[1], ring[2]]] : [[ring[0], ring[1]], [ring[3], ring[2]]];
  const [a, b] = ends.map(([p, q]) => [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2]);
  for (let i = 0; i < count; i += 1) { const k = (i + 0.5) / count, r = (long > 12 || deep > 12 ? 2.1 : 2.4) + random() * 0.4; trees.push({ at: [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k], r, high: r * 2.35, tone: random() * 0.92, turn: random() * 6.28 }); }
}

for (const ring of shades) {
  const long = apart(ring[0], ring[1]), count = Math.round(long / 4.6), [a, b] = [[ring[0], ring[3]], [ring[1], ring[2]]].map(([p, q]) => [p[0] * 0.75 + q[0] * 0.25, p[1] * 0.75 + q[1] * 0.25]);
  for (let i = 0; i < count; i += 1) { const k = (i + 0.5) / count, r = 2.7 + random() * 0.4; trees.push({ at: [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k], r, high: r * 2.3, tone: random() * 0.9, turn: random() * 6.28 }); }
}

// Hedges trimmed square, with flower beds between them, as on road dividers: beside the roads, along the longer walls and
// around the gardens. They stay open at paths, entrances and gates. Each piece is PIECE metres long.
export const PIECE = 1.5;
const COLOURS_OF_FLOWERS = 5;
export const hedges = [], beds = [], roundBeds = [];
const walkUp = buildings.flatMap((p) => p.entrances);
const atDoor = (p) => walkUp.some(({ at, out }) => {
  const u = (p[0] - at[0]) * out[0] + (p[1] - at[1]) * out[1], v = Math.abs((p[0] - at[0]) * out[1] - (p[1] - at[1]) * out[0]);
  return u > -1 && u < 12 && v < 3;
});
const blockRing = places.find((p) => p.id === "sports-block")?.ring, byBlock = (p) => blockRing && apart(p, island.at) < 16 && toEdge(p, blockRing) < 4; // the single tree stands alone there
const mayGrow = (p, r) => !byBlock(p) && !isKept(p, r) && isIn(p, edge.ring) && toEdge(p, edge.ring) > r + 0.5 && awayFrom(p, rings, r + 0.7) && awayFrom(p, courts.map((c) => c.ring), r + 0.5)
  && !onPath(p, r + 0.5) && !atDoor(p) && !inPark(p, r + 0.6) && !onApron(p, r) && !isOnWall(p, r) && !onLot(p, r) && pins.every((q) => apart(q.at, p) > 5) && apart(p, sign.at) > sign.kerb + r + 0.8
  && awayFrom(p, yardRings, r + 0.5) && !(plantation && isIn(p, plantation))
  && lamps.every((l) => apart(l.at, p) > r + 0.3) && trees.every((t) => apart(t.at, p) > r + 0.25) // they go on below the crowns
  && !onRock(p) && !isIn(p, gateSide) && !onIsland(p, r) && chargers.every((c) => apart(c.at, p) > r + 0.4) && seats.every((s) => apart(s.at, p) > r + 1.1);
// No hedge runs over the edge of a bank
const isSteep = ([x, y]) => Math.hypot(levelAt([x + 0.9, y]) - levelAt([x - 0.9, y]), levelAt([x, y + 0.9]) - levelAt([x, y - 0.9])) > 0.75;
function hedge(line, away, bedFrom, every, isHere = () => true) {
  line.slice(1).forEach((b, i) => {
    const a = line[i], turn = Math.atan2(b[1] - a[1], b[0] - a[0]), runs = [[]];
    for (const at of beside([a, b], PIECE, away)) {
      if (isHere(at) && mayGrow(at, 0.5) && !isSteep(at) && hedges.every((h) => apart(h.at, at) > 1.3) && beds.every((h) => apart(h.at, at) > 1.3)) runs.at(-1).push(at);
      else if (runs.at(-1).length) runs.push([]);
    }
    for (const run of runs.filter((r) => r.length > 2)) {
      const colour = Math.floor(random() * COLOURS_OF_FLOWERS);
      run.forEach((at, n) => (n % every >= bedFrom ? beds : hedges).push({ at, turn, tone: random() * 0.5 + 0.2, colour: (colour + Math.floor(n / every)) % COLOURS_OF_FLOWERS }));
    }
  });
}
for (const path of paths.filter((p) => p.kind === "road" && !p.outside)) for (const side of [1, -1]) hedge(path.line, side * (widthOf(path) / 2 + 1.9), 8, 12);
for (const { ring } of gardens) for (const side of [1, -1]) hedge(ring, side * 1.1, 6, 9, (p) => isIn(p, ring));
for (const { ring } of buildings.filter((p) => p.area > 150)) for (const side of [1, -1]) hedge(ring, side * 1.8, 5, 8);
for (const { ring, box, area } of gardens) {
  for (let i = 0, left = Math.round(area / 260); i < 200 && left > 0; i += 1) {
    const at = [box.left + random() * (box.right - box.left), box.bottom + random() * (box.top - box.bottom)];
    if (!isIn(at, ring) || toEdge(at, ring) < 3.5 || !mayGrow(at, 2.2) || roundBeds.some((b) => apart(b.at, at) < 11)) continue;
    roundBeds.push({ at, turn: random() * 6.28, tone: 0.4, colour: Math.floor(random() * COLOURS_OF_FLOWERS) }); left -= 1;
  }
}

// The hedge around the single tree
{
  const count = Math.round((2 * Math.PI * island.r) / PIECE);
  for (let i = 0; i < count; i += 1) { const w = (i * 2 * Math.PI) / count; hedges.push({ at: [island.at[0] + island.r * Math.cos(w), island.at[1] + island.r * Math.sin(w)], turn: w + Math.PI / 2, tone: 0.4, colour: 0 }); }
}

// The dense mixed plantation beside the Service Block: large and small trees with bushes of many greens between them
export const shrubs = [];
if (plantation) {
  const xs = plantation.map((p) => p[0]), ys = plantation.map((p) => p[1]), [x0, y0] = [Math.min(...xs), Math.min(...ys)], [wide, deep] = [Math.max(...xs) - x0, Math.max(...ys) - y0];
  const mine = [];
  const fill = (tries, r, room, add) => {
    for (let i = 0; i < tries; i += 1) {
      const at = [x0 + random() * wide, y0 + random() * deep], tone = random(), turn = random() * 6.28;
      if (!isIn(at, plantation) || onPath(at, r + 0.4) || !awayFrom(at, rings, r + 0.5) || gates.some((g) => apart(g.at, at) < 5) || lamps.some((l) => apart(l.at, at) < r + 0.5)) continue;
      if (mine.some((m) => apart(m.at, at) < room + m.room)) continue;
      mine.push({ at, room }); add(at, tone, turn);
    }
  };
  fill(260, 1.5, 1.35, (at, tone, turn) => { const r = 1.4 + tone * 0.7; trees.push({ at, r, high: r * (2.2 + tone * 0.5), tone: tone * 0.92, turn }); });
  fill(260, 0.8, 0.8, (at, tone, turn) => trees.push({ at, r: 1 + tone * 0.3, high: 3.1 + tone * 1.1, tone: tone * 0.92, turn }));
  fill(900, 0.6, 0.42, (at, tone, turn) => shrubs.push({ at, r: 0.5 + tone * 0.45, tone, turn }));
}

// What kind each tree is: the same one along the edges of the parks, and elsewhere a mix in which the large ones give shade
for (const t of trees) {
  const k = (t.turn * 7.3) % 1;
  t.kind = t.tone === 0.42 ? "neem" : t.tone > 0.93 ? "flame" : k < 0.4 || t.r > 2.6 ? "neem" : k < 0.68 ? "mango" : k < 0.93 || t.r > 2.2 ? "tall" : "palm";
  if (t.kind === "palm") t.high *= 1.35;
}

// A row of small round trees of one kind on both sides of the way to a hostel's entrance
for (const { at, out } of hostels.flatMap((h) => h.entrances).filter((e) => !isAtEntry(e.at))) for (const side of [1, -1]) for (let u = 3.4; u < 16; u += 3) {
  const p = [at[0] + out[0] * u - out[1] * side * 3.9, at[1] + out[1] * u + out[0] * side * 3.9];
  if (!isKept(p, 0.7) && !onPath(p, 0.9) && !onLot(p, 0.8) && awayFrom(p, rings, 1.3) && awayFrom(p, courts.map((c) => c.ring), 1) && isIn(p, edge.ring) && lamps.every((l) => apart(l.at, p) > 1.2) && trees.every((t) => apart(t.at, p) > t.r + 0.8)) trees.push({ at: p, r: 1.25, high: 3.7, tone: 0.5, turn: 0, kind: "neem" });
}
// Hedges on three sides of the plates
if (rack) for (const [n, u0, v0, du, dv, turn] of [[4, -4.4, -1.9, 0, PIECE, Math.PI / 2], [4, 4.4, -1.9, 0, PIECE, Math.PI / 2], [6, -3.75, -2.6, PIECE, 0, 0]]) {
  const [a, b] = [rack.at(0, 0), rack.at(1, 0)], across = Math.atan2(b[1] - a[1], b[0] - a[0]);
  for (let i = 0; i < n; i += 1) hedges.push({ at: rack.at(u0 + du * i, v0 + dv * i), turn: across + turn, tone: 0.4, colour: 0 });
}

// Undergrowth: bushes in groups below and between the trees, and tufts of grass on all open ground
export const tufts = [], boulders = [];
const ground = (p, r) => !isKept(p, r) && isIn(p, edge.ring) && toEdge(p, edge.ring) > r + 0.5 && !onPath(p, r + 0.9) && awayFrom(p, rings, r + 0.5) && awayFrom(p, courts.map((c) => c.ring), r + 0.2) && !inPark(p, r + 0.5)
  && !onApron(p, r) && !isOnWall(p, r) && !onLot(p, r) && !isIn(p, gateSide) && !atDoor(p) && apart(p, sign.at) > sign.kerb + r + 0.5 && awayFrom(p, yardRings, r + 0.3) && seats.every((s) => apart(s.at, p) > r + 1.3) && pins.every((q) => apart(q.at, p) > 3);
// What stands on the ground already, by squares of 4 m, so that each new bush looks only at its neighbours
const square = new Map(), keyOf = (x, y) => Math.floor(x / 4) * 1000 + Math.floor(y / 4);
const stand = (at, r) => { const k = keyOf(...at); if (square.has(k)) square.get(k).push([at, r]); else square.set(k, [[at, r]]); };
const isRoom = (p, r) => [-4, 0, 4].every((x) => [-4, 0, 4].every((y) => (square.get(keyOf(p[0] + x, p[1] + y)) || []).every(([q, s]) => apart(p, q) > r + s)));
for (const t of trees) stand(t.at, 0.3);
for (const h of [...hedges, ...beds]) stand(h.at, 0.7);
for (const b of roundBeds) stand(b.at, 1.9);
for (const l of lamps) stand(l.at, 0.3);
for (const c of chargers) stand(c.at, 0.6);
if (rocky) for (let i = 0, n = 0; i < 700 && n < 75; i += 1) {
  const at = onRocky(), r = 0.45 + chance() * 0.5, [tone, turn] = [chance(), chance() * 6.28];
  if (isIn(at, rocky) && ground(at, r) && isRoom(at, r * 0.7)) { shrubs.push({ at, r, tone, turn }); stand(at, r * 0.7); n += 1; }
}
// Rocks fill the bare ground, and some lie among the plants beside the Girls Hostel
for (const [ring, tries, most] of [...bare.map((r, i) => [r, i ? 140 : 900, i ? 1.25 : 1.9]), ...(grove ? [[grove, 260, 0.8]] : [])]) {
  const xs = ring.map((p) => p[0]), ys = ring.map((p) => p[1]), wide = Math.max(...xs) - Math.min(...xs), deep = Math.max(...ys) - Math.min(...ys);
  for (let i = 0; i < tries; i += 1) {
    const at = [Math.min(...xs) + random() * wide, Math.min(...ys) + random() * deep], r = 0.35 + random() ** 3 * most;
    if (isIn(at, ring) && ground(at, r) && isRoom(at, r * 0.72)) { boulders.push({ at, r, tone: random(), turn: random() * 6.28 }); stand(at, r * 0.72); }
  }
}
for (const t of [...trees]) {
  for (let i = 0; i < 4; i += 1) {
    const w = random() * 6.28, far = 0.9 + random() * 2.4, r = 0.4 + random() * 0.5, at = [t.at[0] + Math.cos(w) * far, t.at[1] + Math.sin(w) * far];
    if (isRoom(at, r * 0.7) && ground(at, r)) { shrubs.push({ at, r, tone: random(), turn: random() * 6.28 }); stand(at, r * 0.7); }
  }
}
for (let i = 0; i < 26000; i += 1) {
  const at = [edge.box.left + random() * (edge.box.right - edge.box.left), edge.box.bottom + random() * (edge.box.top - edge.box.bottom)], tone = random();
  if (isRoom(at, 0.2) && ground(at, 0.2)) tufts.push({ at, r: 0.7 + tone * 0.6, tone, turn: random() * 6.28 });
}

// Court markings: [from, to] lines around a middle, `u` metres along the court and `v` across it
const marks = [...bayLines], mown = [], strips = [], nets = [], frames = {}; // `frames` tells the 3D equipment where a court is
function court([x, y], [dx, dy], draw) {
  const n = Math.hypot(dx, dy), t = [dx / n, dy / n], at = (u, v) => [x + t[0] * u - t[1] * v, y + t[1] * u + t[0] * v];
  const line = (...points) => points.slice(1).forEach((p, i) => marks.push([at(...points[i]), at(...p)]));
  const box = (u0, v0, u1, v1) => line([u0, v0], [u1, v0], [u1, v1], [u0, v1], [u0, v0]);
  const oval = (u, v, a, b = a, from = 0, to = 360) => {
    const steps = Math.ceil((to - from) / 15);
    line(...Array.from({ length: steps + 1 }, (_, i) => { const w = ((from + ((to - from) * i) / steps) * Math.PI) / 180; return [u + a * Math.cos(w), v + b * Math.sin(w)]; }));
  };
  const net = (v, low, high) => nets.push({ a: at(0, -v), b: at(0, v), low, high });
  draw({ at, line, box, oval, net });
}
const has = (id) => places.some((p) => p.id === id);
if (has("football-ground")) court([78.9, 136.5], [0.282, 0.959], ({ at, line, box, oval }) => {
  frames.football = at;
  // Mown to the very edge of the ground, in the same stripes as between the goals
  const across = (p) => (p[0] - 78.9) * o[0] + (p[1] - 136.5) * o[1], cut = (ring, u, side) => ring.flatMap((p, i) => {
    const q = ring[(i + 1) % ring.length], a = (across(p) - u) * side, b = (across(q) - u) * side, k = a / (a - b);
    return [...(a >= 0 ? [p] : []), ...(a * b < 0 ? [[p[0] + (q[0] - p[0]) * k, p[1] + (q[1] - p[1]) * k]] : [])];
  });
  const plot = places.find((p) => p.id === "football-ground").ring.slice(0, -1), o = at(1, 0).map((v, c) => v - at(0, 0)[c]);
  for (let i = -30; i < 40; i += 2) { const u = -32 + i * (64 / 11), stripe = cut(cut(plot, u, 1), u + 64 / 11, -1); if (stripe.length > 2) mown.push(stripe); }
  box(-32, -21, 32, 21); line([0, -21], [0, 21]); oval(0, 0, 6);
  for (const s of [1, -1]) { box(s * 32, -11, s * 22, 11); box(s * 32, -5, s * 28, 5); }
});
if (has("cricket-nets")) court([173, 237.6], [-0.695, -0.719], ({ at, line, box }) => {
  frames.cricket = at;
  for (const v of [-2, 2]) {
    strips.push([at(-12.3, v - 1.6), at(12.3, v - 1.6), at(12.3, v + 1.6), at(-12.3, v + 1.6)]);
    box(-12.5, v - 2, 12.5, v + 2);
    for (const u of [-9, 9]) line([u, v - 1.3], [u, v + 1.3]);
  }
});
// A long jump, a shot put and benches beside the cricket nets, asked for by the project owner. Where each one lies is made up;
// the sizes are the usual ones, with a shorter runway and landing area, as the ground has no room for more.
// u: along the outer edge of the ground from its western corner, v: from that edge into the ground
const pits = [], pads = [], fieldSeats = [];
if (has("cricket-nets")) {
  const [west, , north] = [0, 1, 7].map((i) => places.find((p) => p.id === "cricket-nets").ring[i]), long = Math.hypot(north[0] - west[0], north[1] - west[1]), t = [(north[0] - west[0]) / long, (north[1] - west[1]) / long];
  const at = (u, v) => [west[0] + t[0] * u + t[1] * v, west[1] + t[1] * u - t[0] * v], box = (u0, v0, u1, v1) => [at(u0, v0), at(u1, v0), at(u1, v1), at(u0, v1)];
  const line = (...points) => points.slice(1).forEach((p, i) => marks.push([at(...points[i]), at(...p)]));
  const arc = (u, v, r, from, to, steps) => Array.from({ length: steps + 1 }, (_, i) => { const w = ((from + ((to - from) * i) / steps) * Math.PI) / 180; return [u + r * Math.cos(w), v + r * Math.sin(w)]; });
  const turn = (Math.atan2(t[1], t[0]) * 180) / Math.PI;
  strips.push(box(8, 4.3, 39, 5.7)); pits.push(box(39, 3.4, 48, 6.6));
  for (const v of [4.3, 5.7]) line([8, v], [39, v]);
  line([37, 4.3], [37, 5.7]); line([39, 3.4], [48, 3.4], [48, 6.6], [39, 6.6], [39, 3.4]);
  const [u, v] = [14, 14.5], ring = arc(u, v, 1.07, 0, 360, 18);
  for (let i = 1; i < 17; i += 2) pads.push([ring[0], ring[i], ring[i + 1], ring[Math.min(i + 2, 18)]].map((p) => at(...p)));
  line(...ring); line(...arc(u, v, 1.25, -33, 33, 4));
  for (const w of [-17.46, 17.46]) line(...[1.07, 18].map((r) => arc(u, v, r, w, w, 1)[0]));
  for (const r of [6, 10, 14, 18]) line(...arc(u, v, r, -17.46, 17.46, 6));
  for (const s of [16, 25, 34]) fieldSeats.push({ at: at(s, 1.9), turn });
  for (const s of [10, 17]) fieldSeats.push({ at: at(53.5, s), turn: turn - 90 });
}
if (has("basketball-court")) court([115.7, 208.3], [-17.2, 28], ({ at, line, box, oval }) => {
  frames.basketball = at;
  box(-13, -7, 13, 7); line([0, -7], [0, 7]); oval(0, 0, 1.8);
  oval(-12, 0, 6.2, 6.2, -80, 80); oval(12, 0, 6.2, 6.2, 100, 260);
  for (const s of [1, -1]) box(s * 13, -2.4, s * 7.2, 2.4);
});
if (has("tennis-court")) court([138.8, 223], [17.6, -29.9], ({ at }) => {
  frames.tennis = at;
  for (const side of [-7.2, 7.2]) court(at(0, side), [17.6, -29.9], ({ line, box, net }) => {
    box(-11.9, -5.5, 11.9, 5.5); box(-11.9, -4.1, 11.9, 4.1); box(-6.4, -4.1, 6.4, 4.1); line([-6.4, 0], [6.4, 0]); net(6, 0.15, 1.1);
  });
});
// Two sand courts side by side, both along the ground, as the project owner says: each of the usual 16 x 8 m
if (has("volleyball-court")) court([96.35, 199.95], [13.8, 10.1], ({ at }) => {
  frames.volleyball = at;
  for (const side of [-4.15, 4.15]) court(at(side, 0), [-10.1, 13.8], ({ box, net }) => { box(-8, -3.9, 8, 3.9); net(4.05, 1.4, 2.45); });
});
if (has("badminton-court")) court([139.4, 150.3], [16.7, -9], ({ at, line, box, net }) => {
  frames.badminton = at;
  box(-6.7, -3.05, 6.7, 3.05); box(-2, -3.05, 2, 3.05); line([2, 0], [6.7, 0]); line([-2, 0], [-6.7, 0]); net(3.2, 0.76, 1.55);
});

// Lights at the courts, asked for by the project owner: [along, across] the court, and the place each one points at.
// Without such a place a light shines to all sides.
export const masts = [];
function light(name, high, spots) {
  const at = frames[name];
  if (!at) return;
  for (const [u, v, aim] of spots) masts.push({ at: at(u, v), high, aim: aim && at(...aim) });
}
light("football", 15, [1, -1].flatMap((s) => [1, -1].map((t) => [s * 34.6, t * 22.6, [s * 10, 0]])));
light("tennis", 10, [[0, 0]]);
light("volleyball", 7, [-1, 1].flatMap((s) => [-12.9, 0, 12.9].map((v) => [s * 8.25, v, [0, v * 0.5]])));
light("basketball", 7, [-1, 1].flatMap((s) => [-11.5, 0, 11.5].map((u) => [u, s * 7.9, [u * 0.5, 0]])));
export { fieldSeats, frames, marks, mown, nets, pads, pits, strips }; // `strips`: the clay one bowls on

// The joints between the concrete slabs of the roads and footpaths, left out where they meet
const campusPaths = paths.filter((p) => !p.outside);
const jointsOf = (kind, step) => campusPaths.filter((p) => p.kind === kind).flatMap((path) => beside(path.line, step, 0).flatMap((p) => {
  const i = path.line.slice(1).findIndex((b, n) => toEdge(p, [path.line[n], b]) < 0.05), a = path.line[i], b = path.line[i + 1], half = widthOf(path) / 2;
  if (!a || onPath(p, half, campusPaths.filter((q) => q !== path)) || !isIn(p, edge.ring) || toEdge(p, edge.ring) < half) return [];
  const n = [(-(b[1] - a[1]) / apart(a, b)) * half, ((b[0] - a[0]) / apart(a, b)) * half];
  return [[[p[0] - n[0], p[1] - n[1]], [p[0] + n[0], p[1] + n[1]]]];
}));
export const joints = { road: jointsOf("road", 5), footpath: jointsOf("footpath", 2.4) };

// The campus wall, open at the gates and where a road goes through. `posts` are the ends beside an opening.
export const wallRuns = [], posts = [];
edge.ring.slice(1).forEach((b, i) => {
  const a = edge.ring[i], steps = Math.max(1, Math.round(apart(a, b) / 0.5));
  const at = (n) => [a[0] + ((b[0] - a[0]) * n) / steps, a[1] + ((b[1] - a[1]) * n) / steps];
  const isOpen = (p) => gates.some((g) => apart(g.at, p) < 4.5) || onPath(p, 0.6, campusPaths); // a road that only passes outside opens nothing
  let from = null;
  for (let n = 0; n <= steps; n += 1) {
    const open = isOpen(at(n));
    if (!open && from === null) { from = n; if (n) posts.push(at(n)); }
    if (from !== null && (open || n === steps)) { if (n > from) wallRuns.push([at(from), at(n)]); if (open) posts.push(at(n - 1)); from = null; }
  }
});

// Nothing grows where the guests of the kiosks stand and sit. Taken out at the end, so that all other plants stay where they are
const inYard = (p, r) => kioskYards.some((ring) => isIn(p, ring) || toEdge(p, ring) < r);
for (const [list, room] of [[trees, 0.5], [hedges, 0.5], [beds, 0.5], [roundBeds, 1.6], [shrubs, 0.5], [boulders, 0.5], [tufts, 0.1]]) for (let i = list.length - 1; i >= 0; i -= 1) if (inYard(list[i].at, room)) list.splice(i, 1);
