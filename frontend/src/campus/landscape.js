// Greenery and ground details for both maps, in metres. None of it is surveyed: trees and shrubs fill the free ground
// beside mapped roads, gardens and courts, and the lines on the courts are the usual ones. Everything keeps clear of
// mapped roads, paths, buildings and entrances, and comes out the same every time.
import { edge, isIn, paths, places, toEdge, widthOf } from "./places";

let seed = 7;
const random = () => { // a small fixed-seed generator
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
const apart = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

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
const awayFrom = (p, list, metres) => list.every((ring) => !isIn(p, ring) && toEdge(p, ring) > metres);
const onPath = (p, spare, list = paths) => list.some((q) => toEdge(p, q.line) < widthOf(q) / 2 + spare);

// The two parks by the faculty homes: an oval play area, and around the larger one a walk. Asked for by the project owner; not surveyed.
const oval = ({ at: [x, y], rx, ry }, far = 0, steps = 40) => Array.from({ length: steps + 1 }, (_, i) => { const w = (i * 2 * Math.PI) / steps; return [x + (rx + far) * Math.cos(w), y + (ry + far) * Math.sin(w)]; });
export const parks = [{ at: [-216.6, -188], rx: 7.2, ry: 13.5, big: true }, { at: [-183, -158], rx: 5, ry: 5 }].filter((p) => isIn(p.at, edge.ring));
export const playGround = parks.map((p) => oval(p));
export const walks = parks.filter((p) => p.big).flatMap((p) => {
  const [inner, outer] = [oval(p, 0.5), oval(p, 2)], [x, y] = p.at, side = x + p.rx + 1.4;
  return [...inner.slice(1).map((q, i) => [inner[i], outer[i], outer[i + 1], q]), [[side, y - 0.8], [side + 3.6, y - 0.8], [side + 3.6, y + 0.8], [side, y + 0.8]], [[x - 0.3, y + p.ry + 1.5], [x + 1.3, y + p.ry + 1.5], [x + 1.3, y + 23.5], [x - 0.3, y + 23.5]]];
});
const inPark = (p, spare) => parks.some((q) => ((p[0] - q.at[0]) / (q.rx + spare)) ** 2 + ((p[1] - q.at[1]) / (q.ry + spare)) ** 2 < 1 || (q.big && apart(p, [q.at[0] + 0.5, q.at[1] + 26]) < 5 + spare));

const isFree = (p, r) => isIn(p, edge.ring) && toEdge(p, edge.ring) > r + 0.6 && awayFrom(p, rings, r + 1.6)
  && courts.every((c) => awayFrom(p, [c.ring], r + (c.kind === "pitch" ? 0.4 : 2.5))) && !inPark(p, r + 3) && !onPath(p, r + 0.5) && pins.every((q) => apart(q.at, p) > 7) && doors.every((d) => apart(d, p) > 6);

const planted = [];
function plant(p, spacing) {
  const r = 1.5 + random() * 0.9, at = [p[0] + random() * 1.6 - 0.8, p[1] + random() * 1.6 - 0.8];
  if (isFree(at, r) && planted.every((t) => apart(t.at, at) > spacing)) planted.push({ at, r, high: r * (2.2 + random() * 0.5), tone: random(), turn: random() * 6.28 });
}
for (const path of paths.filter((p) => p.kind === "road" && !p.outside)) {
  for (const side of [1, -1]) beside(path.line, 9, side * (widthOf(path) / 2 + 3.4)).forEach((p) => plant(p, 6.5));
}
for (const { ring, box, area } of gardens) {
  for (let i = 0; i < area / 9; i += 1) {
    const p = [box.left + random() * (box.right - box.left), box.bottom + random() * (box.top - box.bottom)];
    if (isIn(p, ring) && (toEdge(p, ring) < 6 || random() < 0.12)) plant(p, 5.2); // the middle stays an open lawn
  }
}
for (const { ring } of courts) for (const side of [1, -1]) beside(ring, 8, side * 3.6).forEach((p) => plant(p, 6.5));
for (const side of [1, -1]) beside(edge.ring, 8, side * 3.6).forEach((p) => plant(p, 6));

// None on the sign, and none in front that would hide its letters
export const trees = planted.filter(({ at, r }) => {
  const [e, n] = [at[0] - sign.at[0], at[1] - sign.at[1]], front = e * sign.facing[0] + n * sign.facing[1], side = Math.abs(e * sign.facing[1] - n * sign.facing[0]);
  return Math.hypot(e, n) > sign.kerb + r && !(front > 0 && front < 24 && side < 7 + front * 0.3);
});

// Lamps along the roads
export const lamps = paths.filter((p) => p.kind === "road" && !p.outside).flatMap((road, n) => beside(road.line, 26, (n % 2 ? 1 : -1) * (widthOf(road) / 2 + 1.1)))
  .filter((p, i, all) => isIn(p, edge.ring) && toEdge(p, edge.ring) > 0.9 && !onPath(p, 0.5) && awayFrom(p, rings, 1) && awayFrom(p, courts.map((c) => c.ring), 0.3)
    && pins.every((q) => apart(q.at, p) > 5) && doors.every((d) => apart(d, p) > 3) && all.slice(0, i).every((q) => apart(p, q) > 12) && trees.every((t) => apart(t.at, p) > 2))
  .map((at) => ({ at, turn: 0 }));

// Low shrubs along the longer walls. The Sports Block has seating on its long side.
export const shrubs = buildings.filter((p) => p.area > 150).flatMap((p) => p.ring.slice(1).flatMap((b, i) => {
  const a = p.ring[i], long = apart(a, b);
  if (long < 8 || (p.id === "sports-block" && long > 50)) return [];
  return [2.4, -2.4].flatMap((away) => beside([a, b], 1.7, away)).filter((q) => random() < 0.7
    && isIn(q, edge.ring) && awayFrom(q, rings, 2) && awayFrom(q, courts.map((c) => c.ring), 1) && !onPath(q, 1) && doors.every((d) => apart(d, q) > 4.5));
})).map((at) => ({ at, r: 0.55 + random() * 0.4, tone: random(), turn: random() * 6.28 }));

// Court markings: [from, to] lines around a middle, `u` metres along the court and `v` across it
const marks = [], mown = [], nets = [], frames = {}; // `frames` tells the 3D equipment where a court is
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
  for (let i = 0; i < 11; i += 2) { const u = -32 + i * (64 / 11); mown.push([at(u, -21), at(u + 64 / 11, -21), at(u + 64 / 11, 21), at(u, 21)]); }
  box(-32, -21, 32, 21); line([0, -21], [0, 21]); oval(0, 0, 6);
  for (const s of [1, -1]) { box(s * 32, -11, s * 22, 11); box(s * 32, -5, s * 28, 5); }
});
if (has("cricket-nets")) court([173, 237.6], [-0.695, -0.719], ({ at, line, box }) => {
  frames.cricket = at;
  for (const v of [-2, 2]) {
    mown.push([at(-11.5, v - 1.5), at(11.5, v - 1.5), at(11.5, v + 1.5), at(-11.5, v + 1.5)]);
    box(-12.5, v - 2, 12.5, v + 2);
    for (const u of [-9, 9]) line([u, v - 1.3], [u, v + 1.3]);
  }
});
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
// Two sand courts side by side, each of the usual 16 x 8 m, which is what fits in the mapped ground
if (has("volleyball-court")) court([96.35, 199.95], [13.8, 10.1], ({ at }) => {
  frames.volleyball = at;
  for (const side of [-6.5, 6.5]) court(at(0, side), [13.8, 10.1], ({ box, net }) => { box(-8, -4, 8, 4); net(4.6, 1.4, 2.45); });
});
if (has("badminton-court")) court([139.4, 150.3], [16.7, -9], ({ line, box, net }) => {
  box(-6.7, -3.05, 6.7, 3.05); box(-2, -3.05, 2, 3.05); line([2, 0], [6.7, 0]); line([-2, 0], [-6.7, 0]); net(3.2, 0.76, 1.55);
});

// Lights at the courts, asked for by the project owner: [along, across] the court, and the place each one points at.
// Without such a place a light shines to all sides. `pools` is how far each court is lit in the dark theme.
export const masts = [], pools = [];
function light(name, high, spots, reach) {
  const at = frames[name];
  if (!at) return;
  for (const [u, v, aim] of spots) masts.push({ at: at(u, v), high, aim: aim && at(...aim) });
  pools.push({ at, reach });
}
light("football", 15, [1, -1].flatMap((s) => [1, -1].map((t) => [s * 34.6, t * 22.6, [s * 10, 0]])), [40, 27]);
light("tennis", 10, [[0, 0]], [18, 18]);
light("volleyball", 7, [-1, 1].flatMap((s) => [-12.9, 0, 12.9].map((v) => [s * 8.25, v, [0, v * 0.5]])), [11, 16]);
light("basketball", 7, [-1, 1].flatMap((s) => [-11.5, 0, 11.5].map((u) => [u, s * 7.9, [u * 0.5, 0]])), [16, 10.5]);
export { frames, marks, mown, nets };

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
  const isOpen = (p) => gates.some((g) => apart(g.at, p) < 4.5) || onPath(p, 0.6);
  let from = null;
  for (let n = 0; n <= steps; n += 1) {
    const open = isOpen(at(n));
    if (!open && from === null) { from = n; if (n) posts.push(at(n)); }
    if (from !== null && (open || n === steps)) { if (n > from) wallRuns.push([at(from), at(n)]); if (open) posts.push(at(n - 1)); from = null; }
  }
});
