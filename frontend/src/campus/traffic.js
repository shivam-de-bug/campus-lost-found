// People and vehicles that move about the 3D map. Decoration, by chance and different every time: it says nothing about real traffic.
import { stepOn } from "./gait";
import { levelAt } from "./levels";
import { edge, isIn, paths, places, toEdge, widthOf } from "./places";
import { surfaceAt } from "./surface";
import { hostelEntry, isAtEntry } from "./yards";

const any = (list) => list[Math.floor(Math.random() * list.length)];
const between = (a, b) => a + Math.random() * (b - a);
const ease = (k) => k * k * (3 - 2 * k);

// The roads and paths as a net. A way that leads out of the campus ends at its edge (`out`): there they leave, and others come in.
const nodes = new Map();
const nodeAt = (at, out = false) => {
  const key = `${at[0].toFixed(1)} ${at[1].toFixed(1)}`;
  if (!nodes.has(key)) nodes.set(key, { at, out, ways: [] });
  return nodes.get(key);
};
function link(p, q, path, out) {
  const a = nodeAt(p), b = nodeAt(q, out), long = Math.hypot(q[0] - p[0], q[1] - p[1]);
  if (long < 0.05) return;
  const way = { a, b, long, wide: widthOf(path), isRoad: path.kind === "road" };
  a.ways.push(way); b.ways.push(way);
}
const inside = paths.filter((p) => !p.outside), apart = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
// A path to a door ends in the middle of another way: that one gets a point there. At the door people go in, and others come out.
const lines = new Map(inside.map((p) => [p, [...p.line]]));
for (const path of inside.filter((p) => p.door)) {
  const end = path.line.at(-1), other = inside.filter((p) => p !== path).reduce((a, b) => (toEdge(end, b.line) < toEdge(end, a.line) ? b : a)), line = lines.get(other);
  if (line.some((p) => apart(p, end) < 0.05)) continue;
  const i = line.slice(1).reduce((best, b, n) => (toEdge(end, [line[n], b]) < toEdge(end, [line[best], line[best + 1]]) ? n : best), 0);
  line.splice(i + 1, 0, end);
}
if (hostelEntry) for (const p of inside) if (p.door && !p.stairs && isAtEntry(p.line[0])) lines.get(p).unshift(hostelEntry.at(hostelEntry.long - 2.4, 0.2), hostelEntry.at(hostelEntry.landing + 0.4, 1)); // up the stairs of the Girls Hostel
for (const path of inside.filter((p) => p.door)) lines.get(path).slice(1).forEach((q, i) => link(q, lines.get(path)[i], path, i === 0));
for (const path of inside.filter((p) => !p.door)) lines.get(path).slice(1).forEach((q, i) => {
  let p = lines.get(path)[i], end = q;
  if (!isIn(p, edge.ring)) [p, end] = [q, p];
  if (!isIn(p, edge.ring)) return;
  if (isIn(end, edge.ring)) { link(p, end, path, false); return; }
  let low = 0, high = 1; // where it crosses the edge of the land
  for (let n = 0; n < 12; n += 1) { const k = (low + high) / 2; if (isIn([p[0] + (end[0] - p[0]) * k, p[1] + (end[1] - p[1]) * k], edge.ring)) low = k; else high = k; }
  link(p, [p[0] + (end[0] - p[0]) * low * 0.97, p[1] + (end[1] - p[1]) * low * 0.97], path, true);
});
const ways = [...new Set([...nodes.values()].flatMap((n) => n.ways))], ends = [...nodes.values()].filter((n) => n.out);

export const KINDS = {
  car: { speed: [5, 7], long: 4, min: 4 }, auto: { speed: [4.5, 6], long: 2.8, min: 4 }, motorbike: { speed: [5.5, 7.5], long: 2, min: 3 },
  cycle: { speed: [3, 4], long: 1.8, min: 3 }, rider: { speed: [5.5, 7], long: 2.1, min: 3 },
  person: { speed: [1.1, 1.6], long: 0.5, min: 0, walks: true }, courier: { speed: [1.5, 1.9], long: 0.5, min: 0, walks: true },
};
const mayUse = (kind, way) => way.wide >= KINDS[kind].min && (KINDS[kind].walks || way.isRoad);
const usable = Object.fromEntries(Object.keys(KINDS).map((kind) => [kind, ways.filter((w) => mayUse(kind, w))]));

const walls = places.filter((p) => p.kind === "building").flatMap((p) => [p.ring, p.wing].filter(Boolean));
// How far from the middle of a way people walk on its left: at its edge, or further in where a building stands right beside it
function walkAt(way, from) {
  const side = from === way.a ? "left" : "right";
  if (way[side] !== undefined) return way[side];
  const [p, q] = from === way.a ? [way.a.at, way.b.at] : [way.b.at, way.a.at], t = [(q[0] - p[0]) / way.long, (q[1] - p[1]) / way.long];
  const isOpen = (s) => { for (let u = 0; u <= way.long; u += 1.5) { const at = [p[0] + t[0] * u - t[1] * s, p[1] + t[1] * u + t[0] * s]; if (walls.some((w) => isIn(at, w) || toEdge(at, w) < 0.5)) return false; } return true; };
  const spots = way.isRoad ? [way.wide / 2 + 0.3, way.wide / 2 - 0.6, way.wide / 2 - 1.4, 0.4] : [0.4, 0];
  way[side] = spots.find(isOpen) ?? spots.at(-1);
  return way[side];
}
// Everyone keeps left: vehicles in their half of the road, people at its edge
function sideOf(m) { return !isWalker(m) ? m.way.wide / 4 : walkAt(m.way, m.from) + m.beside; }
function goal(m) {
  const { a, b, long } = m.way, [p, q] = m.from === a ? [a.at, b.at] : [b.at, a.at], t = [(q[0] - p[0]) / long, (q[1] - p[1]) / long], s = sideOf(m);
  return [p[0] + t[0] * m.gone - t[1] * s, p[1] + t[1] * m.gone + t[0] * s, Math.atan2(t[1], t[0])];
}
export function newMover(kind, beside = 0) {
  const list = usable[kind], far = Math.random() * list.reduce((s, w) => s + w.long, 0);
  let left = far;
  const way = list.find((w) => (left -= w.long) <= 0) || list[0];
  const m = { kind, way, from: Math.random() < 0.5 ? way.a : way.b, gone: Math.random() * way.long, top: between(...KINDS[kind].speed), speed: 0, beside, size: 1, comes: 1, waits: 0, rests: 0, phase: Math.random() * 6, gait: 0, tall: between(0.92, 1.05), tint: Math.random() };
  const [x, y, turn] = goal(m);
  return Object.assign(m, { at: [x, y], turn, high: surfaceAt([x, y]) });
}
const isWalker = (m) => KINDS[m.kind].walks;
// Whoever plays the game on the map (`explore.js`); vehicles wait for them. Without a size nobody plays.
export const player = { kind: "person", at: [0, 0], size: 0 };
// Everybody who moves about now, so that the game can tell whom the player runs into. Empty while nothing moves.
export const crowd = { list: [] };
const HALF = { car: 0.9, auto: 0.66, motorbike: 0.4, cycle: 0.36, rider: 0.42 }; // half of how wide they are
// Where a circle around `p` has to go so that it does not touch `m`, or nothing if it does not
export function awayFromMover(m, p, r) {
  const x = p[0] - m.at[0], y = p[1] - m.at[1];
  if (m.size < 0.5 || Math.abs(x) > 5 || Math.abs(y) > 5) return null;
  if (isWalker(m)) {
    const far = Math.hypot(x, y), by = r + 0.28;
    return far >= by ? null : far < 0.01 ? [p[0] + by, p[1]] : [m.at[0] + (x / far) * by, m.at[1] + (y / far) * by];
  }
  const c = Math.cos(m.turn), s = Math.sin(m.turn), ahead = x * c + y * s, off = y * c - x * s, long = KINDS[m.kind].long / 2, wide = HALF[m.kind];
  const a = Math.min(long, Math.max(-long, ahead)), b = Math.min(wide, Math.max(-wide, off)), far = Math.hypot(ahead - a, off - b);
  let to;
  if (far >= r) return null;
  if (far > 0.001) to = [a + ((ahead - a) / far) * r, b + ((off - b) / far) * r];
  else if (long - Math.abs(ahead) < wide - Math.abs(off)) to = [Math.sign(ahead || 1) * (long + r), off]; // inside: out by the shortest way
  else to = [ahead, Math.sign(off || 1) * (wide + r)];
  return [m.at[0] + to[0] * c - to[1] * s, m.at[1] + to[0] * s + to[1] * c];
}
// Whether somebody is close in front of a vehicle
function isInFront(m, o) {
  const x = o.at[0] - m.at[0], y = o.at[1] - m.at[1], c = Math.cos(m.turn), s = Math.sin(m.turn), ahead = x * c + y * s;
  return ahead > 0 && ahead < KINDS[m.kind].long / 2 + 3.5 && Math.abs(y * c - x * s) < 1.8;
}
function isBlocked(m, all) {
  const c = Math.cos(m.turn), s = Math.sin(m.turn), long = KINDS[m.kind].long;
  for (const o of all) {
    if (o === m || o.size < 0.3) continue;
    const x = o.at[0] - m.at[0], y = o.at[1] - m.at[1], ahead = x * c + y * s, off = Math.abs(y * c - x * s);
    if (ahead > 0 && ahead < (long + KINDS[o.kind].long) / 2 + 2 && off < (isWalker(o) ? 1 : 1.3)) return true;
  }
  return false;
}
export function moveMover(m, dt, all) {
  m.comes = Math.min(1, m.comes + dt / 0.8);
  if (isWalker(m)) {
    if (m.rests > 0) m.rests -= dt; // stands a while
    else if (Math.random() < dt * 0.015) m.rests = between(2, 6);
    m.speed += Math.max(-dt * 2, Math.min(dt * 1.6, (m.rests > 0 ? 0 : m.top) - m.speed));
  } else {
    // Two that wait for each other would wait for ever, so after some seconds one goes on
    m.shock = Math.max(0, (m.shock || 0) - dt);
    const held = player.size > 0 && (m.shock > 0 || isInFront(m, player)), stop = held || (m.waits < 2.5 && isBlocked(m, all));
    m.held = held ? (m.held || 0) + dt : 0;
    m.waits = held ? 0 : stop ? m.waits + dt : m.waits >= 2.5 && m.waits < 4.5 ? m.waits + dt : 0;
    m.speed += Math.max(-dt * 12, Math.min(dt * 3, (stop ? 0 : m.top) - m.speed));
  }
  m.gone += m.speed * dt * (isWalker(m) && m.behind > 1.4 ? 0.3 : 1); // its place on the way waits for somebody who still crosses over
  while (m.gone >= m.way.long) {
    const here = m.from === m.way.a ? m.way.b : m.way.a;
    m.gone -= m.way.long;
    if (here.out) { // gone through the gate; another comes in somewhere
      const gates = ends.filter((n) => n.ways.some((w) => mayUse(m.kind, w)));
      m.from = any(gates); m.way = m.from.ways.find((w) => mayUse(m.kind, w)); m.gone = 0; m.comes = 0; m.tint = Math.random();
      const [x, y, turn] = goal(m);
      m.at = [x, y]; m.turn = turn; if (isWalker(m)) m.high = surfaceAt(m.at);
      break;
    }
    const next = here.ways.filter((w) => w !== m.way && mayUse(m.kind, w));
    if (next.length) m.way = any(next);
    m.from = here;
  }
  // Follows its place on the way a little behind, which rounds the corners
  const [x, y] = goal(m), was = m.at, far = Math.hypot(x - m.at[0], y - m.at[1]);
  let k = Math.min(1, dt * (isWalker(m) ? 3 : 3.4));
  if (isWalker(m)) { m.behind = far; k = Math.min(k, (m.top * 1.3 * dt) / Math.max(far, 0.001)); } // never faster than they can walk
  m.at = [m.at[0] + (x - m.at[0]) * k, m.at[1] + (y - m.at[1]) * k];
  // They look where they really go, also where they cross over or round a corner
  const go = [m.at[0] - was[0], m.at[1] - was[1]], gone = Math.hypot(...go);
  if (gone > dt * 0.15) { const turn = Math.atan2(go[1], go[0]); m.turn += Math.atan2(Math.sin(turn - m.turn), Math.cos(turn - m.turn)) * (1 - Math.exp(-dt * 5)); }
  if (isWalker(m)) { stepOn(m, gone, dt, m.tall * 1.05); m.high += (surfaceAt(m.at) - m.high) * (1 - Math.exp(-dt * 10)); }
  const left = m.way.long - m.gone, leaves = (m.from === m.way.a ? m.way.b : m.way.a).out;
  m.size = ease(m.comes) * (leaves ? ease(Math.min(1, left / 3)) : 1);
}
// Height of what it stands on, and for a vehicle how far it leans up or down the slope
export function stands(m) {
  if (isWalker(m)) return { high: m.high, tip: 0 };
  const c = Math.cos(m.turn) * 1.2, s = Math.sin(m.turn) * 1.2;
  return { high: levelAt(m.at) + 0.51, tip: Math.atan2(levelAt([m.at[0] + c, m.at[1] + s]) - levelAt([m.at[0] - c, m.at[1] - s]), 2.4) };
}
