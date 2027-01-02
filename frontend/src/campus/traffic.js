// People and vehicles that move about the 3D map. Decoration, by chance and different every time: it says nothing about real traffic.
import { stepOn, turnTo } from "./gait";
import { levelAt } from "./levels";
import { edge, isIn, paths, places, toEdge, widthOf } from "./places";
import { approachHigh, cabLine, footpath } from "./railways";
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
// The footpath from the East Gate to the metro station, for people on foot only
const eastWay = [...nodes.values()].filter((n) => n.out).reduce((a, b) => (a && toEdge(a.at, footpath) < toEdge(b.at, footpath) ? a : b), null);
if (eastWay && toEdge(eastWay.at, footpath) < 6) {
  const on = footpath.slice(footpath.findIndex((p) => !isIn(p, edge.ring) && apart(p, eastWay.at) > 2));
  eastWay.out = false;
  [eastWay.at, ...on].slice(1).forEach((q, n) => link([eastWay.at, ...on][n], q, { kind: "footpath", width: 2.4 }, n === on.length - 1));
  for (const n of nodes.values()) for (const w of n.ways) if (!isIn(w.a.at, edge.ring) && !isIn(w.b.at, edge.ring)) w.isOutside = true;
  for (const w of eastWay.ways) if (w.b !== eastWay && !isIn(w.b.at, edge.ring)) w.isOutside = true;
}
const groundAt = (m, at) => (m.way?.isOutside ? approachHigh(at) + 0.02 : surfaceAt(at)); // what somebody on foot stands on
const ways = [...new Set([...nodes.values()].flatMap((n) => n.ways))], ends = [...nodes.values()].filter((n) => n.out);

export const KINDS = {
  car: { speed: [5, 7], long: 4, min: 4 }, cab: { speed: [5, 5.6], long: 4.6, min: 4 }, // the college's 7-seaters
  auto: { speed: [4.5, 6], long: 2.8, min: 4 }, motorbike: { speed: [5.5, 7.5], long: 2, min: 3 },
  cycle: { speed: [3, 4], long: 1.8, min: 3 }, rider: { speed: [5.5, 7], long: 2.1, min: 3 },
  sweeper: { speed: [1.3, 1.7], long: 3, min: 4 }, trike: { speed: [0, 0], long: 1.9, min: 0 }, // the road sweeping machine, and the tricycle of the sweepers on foot (`staff.js`)
  person: { speed: [1.1, 1.6], long: 0.5, min: 0, walks: true }, courier: { speed: [1.5, 1.9], long: 0.5, min: 0, walks: true },
};
// How fast each speeds up and slows down (metres a second, each second), and the tightest bend it can take
const DRIVES = {
  car: { pulls: 1.5, brakes: 2.4, round: 2.5 }, cab: { pulls: 1.3, brakes: 2, round: 2.7 }, auto: { pulls: 1.3, brakes: 2.4, round: 2 }, motorbike: { pulls: 2.2, brakes: 3, round: 1.9 },
  rider: { pulls: 2.2, brakes: 3, round: 1.9 }, cycle: { pulls: 0.8, brakes: 1.8, round: 1.5 }, sweeper: { pulls: 0.6, brakes: 1.5, round: 1.6 },
};
// Whether a vehicle gets from one way into the next at `n`, or would have to turn almost round
const isGentle = (n, a, b) => { const p = (a.a === n ? a.b : a.a).at, q = (b.a === n ? b.b : b.a).at; return ((n.at[0] - p[0]) * (q[0] - n.at[0]) + (n.at[1] - p[1]) * (q[1] - n.at[1])) / (a.long * b.long) > -0.42; };
const mayUse = (kind, way) => way.wide >= KINDS[kind].min && (KINDS[kind].walks || way.isRoad);
const usable = Object.fromEntries(Object.keys(KINDS).map((kind) => {
  let list = ways.filter((w) => mayUse(kind, w));
  if (KINDS[kind].walks) return [kind, list];
  for (let before = Infinity; list.length < before;) { // vehicles stay out of roads that end somewhere, where they could not turn round
    before = list.length;
    const own = new Set(list), isEnd = (n, way) => !n.out && !n.ways.some((w) => w !== way && own.has(w) && isGentle(n, way, w));
    list = list.filter((w) => !isEnd(w.a, w) && !isEnd(w.b, w));
  }
  return [kind, list];
})), allowed = Object.fromEntries(Object.entries(usable).map(([kind, list]) => [kind, new Set(list)]));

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
const PASS = -0.45; // vehicles go over the middle of the road, to pass those who work at its edge
function sideOf(m, { way, from } = m) {
  if (isWalker(m)) return walkAt(way, from) + m.beside + (m.dodge || 0);
  let own = m.kind === "sweeper" ? way.wide / 2 - 0.95 : way.wide / 4; // the machine keeps to the edge
  if (m.aside && m.kind !== "sweeper") own += (way.wide / 2 - 0.35 - own) * ease(m.aside); // a cab that stops, or who lets somebody through
  return own + (PASS - own) * ease(m.passes || 0);
}
// Whether somebody works, stands or walks on this side of the road, just ahead or still beside
function isByWork(m, all) {
  const c = Math.cos(m.turn), s = Math.sin(m.turn), side = sideOf(m);
  return all.some((o) => {
    if (o === m || !(o.works || o.kind === "sweeper" || isWalker(o)) || Math.abs(o.at[0] - m.at[0]) > 14 || Math.abs(o.at[1] - m.at[1]) > 14) return false;
    const x = o.at[0] - m.at[0], y = o.at[1] - m.at[1], ahead = x * c + y * s, off = y * c - x * s + side;
    return ahead > -3.5 && ahead < 11 && off > 0.2 && off < m.way.wide / 2 + 0.2;
  });
}
// Everybody follows a line of `legs`, the ways that they take next. `gone` is how far along the first one the point is that they
// head for, which keeps a little ahead of them.
function spotOn(m, leg, gone) {
  const { way, from } = leg, [p, q] = from === way.a ? [way.a.at, way.b.at] : [way.b.at, way.a.at], t = [(q[0] - p[0]) / way.long, (q[1] - p[1]) / way.long], s = sideOf(m, leg);
  return [p[0] + t[0] * gone - t[1] * s, p[1] + t[1] * gone + t[0] * s, Math.atan2(t[1], t[0])];
}
const endOf = ({ way, from }) => (from === way.a ? way.b : way.a);
function plan(m) {
  let long = -m.gone;
  for (const l of m.legs) long += l.way.long;
  while (long < 18) {
    const last = m.legs.at(-1), here = endOf(last);
    if (here.out || m.tour) break;
    const next = here.ways.filter((w) => w !== last.way && allowed[m.kind].has(w)), soft = isWalker(m) ? next : next.filter((w) => isGentle(here, last.way, w)), way = soft.length ? any(soft) : next.length ? any(next) : last.way;
    m.legs.push({ way, from: here });
    long += way.long;
  }
}
// The leg and the place on it that is `s` metres further on
function further(m, s) {
  let gone = m.gone + s, i = 0;
  while (i < m.legs.length - 1 && gone > m.legs[i].way.long) { gone -= m.legs[i].way.long; i += 1; }
  return [m.legs[i], Math.min(gone, m.legs[i].way.long)];
}
function goOn(m, s) {
  m.gone += s;
  while (m.gone > m.way.long && m.legs.length > 1) { m.gone -= m.way.long; m.legs.shift(); m.way = m.legs[0].way; m.from = m.legs[0].from; }
  m.gone = Math.min(m.gone, m.way.long);
}
export function newMover(kind, beside = 0) {
  if (kind === "cab" && cabStand) return newCab();
  let m = anywhere(kind, beside);
  if (!isWalker(m)) { for (let n = 0; n < 20 && begun.some((at) => apart(at, m.at) < 9); n += 1) m = anywhere(kind, beside); begun.push(m.at); }
  return m;
}
const begun = []; // where vehicles were put at first, not on top of each other
function anywhere(kind, beside) {
  const list = usable[kind], far = Math.random() * list.reduce((s, w) => s + w.long, 0);
  let left = far;
  const way = list.find((w) => (left -= w.long) <= 0) || list[0], leg = { way, from: Math.random() < 0.5 ? way.a : way.b };
  const m = { kind, ...leg, legs: [leg], gone: Math.random() * way.long, top: between(...KINDS[kind].speed), speed: 0, beside, size: 1, comes: 1, waits: 0, rests: 0, phase: Math.random() * 6, gait: 0, tall: between(0.92, 1.05), tint: Math.random() };
  plan(m);
  return putAt(m);
}
function putAt(m) {
  const [x, y, turn] = spotOn(m, m.legs[0], m.gone);
  return Object.assign(m, { at: [x, y], turn, high: groundAt(m, [x, y]), curve: 0, lean: 0, nod: 0, pull: 0 });
}
const isWalker = (m) => KINDS[m.kind].walks;
// Whoever plays the game on the map (`explore.js`); vehicles wait for them. Without a size nobody plays.
export const player = { kind: "person", at: [0, 0], size: 0 };
// Everybody who moves about now, so that the game can tell whom the player runs into. Empty while nothing moves.
export const crowd = { list: [] };
const HALF = { car: 0.9, cab: 0.92, auto: 0.66, motorbike: 0.4, cycle: 0.36, rider: 0.42, sweeper: 0.72, trike: 0.42 }; // half of how wide they are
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
// How fast a vehicle may go so that it can stop behind whoever is in front of it. `player` also counts a little to the side.
function speedBehind(m, o, brakes) {
  const x = o.at[0] - m.at[0], y = o.at[1] - m.at[1], reach = 7 + (m.speed * m.speed) / (2 * brakes);
  if (o.works && m.passes > 0.3 && Math.hypot(x, y) > (KINDS[m.kind].long + KINDS[o.kind].long) / 2) return Infinity; // on its way round them
  if (o.size < 0.3 || Math.abs(x) > reach || Math.abs(y) > reach) return Infinity;
  const c = Math.cos(m.turn), s = Math.sin(m.turn), ahead = x * c + y * s, walks = isWalker(o);
  if (ahead <= 0 || Math.abs(y * c - x * s) > (o === player ? 1.7 : walks ? 1.05 : 1.35)) return Infinity;
  const same = Math.cos(o.turn - m.turn) > 0.5 && o !== player ? o.speed || 0 : 0, free = ahead - (KINDS[m.kind].long + KINDS[o.kind].long) / 2 - 1.5;
  return free > 0 ? Math.sqrt(same * same + 2 * brakes * 0.8 * free) : Math.max(0, same * 0.7 + free * 0.5); // too close: falls back
}
// Where the ways of two vehicles are about to cross, the one that sees the other in front of it lets it go first
function speedAcross(m, o, brakes) {
  const x = o.at[0] - m.at[0], y = o.at[1] - m.at[1], far = Math.hypot(x, y);
  if (far > 13 || isWalker(o) || o.size < 0.3 || !(o.speed > 0.4) || Math.abs(Math.cos(o.turn - m.turn)) > 0.86) return Infinity;
  const c = Math.cos(m.turn), s = Math.sin(m.turn), p = Math.cos(o.turn), q = Math.sin(o.turn), own = Math.max(m.speed, 2), u = p * o.speed - c * own, v = q * o.speed - s * own;
  const t = -(x * u + y * v) / (u * u + v * v);
  if (t < 0 || t > 3 || Math.hypot(x + u * t, y + v * t) > 2.6 || x * c + y * s < -(x * p + y * q)) return Infinity;
  return Math.sqrt(2 * brakes * Math.max(0, far - 4.2));
}
function comesTowards(m, o) {
  const x = o.at[0] - m.at[0], y = o.at[1] - m.at[1], c = Math.cos(m.turn), s = Math.sin(m.turn), ahead = x * c + y * s;
  return !isWalker(o) && !o.works && o.size > 0.3 && ahead > 0 && ahead < 26 && Math.abs(y * c - x * s) < 4.5 && Math.cos(o.turn - m.turn) < -0.3;
}
function drive(m, dt, all) {
  const { pulls, brakes, round } = DRIVES[m.kind], most = m.way.isOutside ? 8.5 : m.top;
  plan(m);
  m.shock = Math.max(0, (m.shock || 0) - dt);
  let want = most, bends = 0;
  // Slows down before a bend, as much as the bend needs
  const wayAt = (s) => { const [l] = further(m, s), [a, b] = l.from === l.way.a ? [l.way.a.at, l.way.b.at] : [l.way.b.at, l.way.a.at]; return Math.atan2(b[1] - a[1], b[0] - a[0]); };
  for (let s = 0, last = m.turn; s <= 12; s += 3) {
    const now = wayAt(s), bend = Math.abs(Math.atan2(Math.sin(now - last), Math.cos(now - last)));
    last = now; bends += bend;
    if (bend > 0.2) { const slow = Math.max(Math.min(1.8, most), most * (1 - bend / 1.9)); want = Math.min(want, Math.sqrt(slow * slow + 2 * brakes * 0.7 * Math.max(0, s - 1))); }
  }
  // Goes round them where the road is straight and nobody comes the other way
  m.stuck = m.speed < 0.15 && !m.held && !m.stops ? (m.stuck || 0) + dt : Math.max(0, (m.stuck || 0) - dt * 4);
  m.frees = m.stuck > 7 ? 3 : Math.max(0, (m.frees || 0) - dt); // a knot of vehicles comes loose again
  if (m.frees > 0 && m.stuck > 7) m.stuck = 0;
  const isPassing = m.passes > 0.3, mayGo = m.frees > 0, goes = !m.stops && (mayGo || bends < (isPassing ? 0.9 : 0.35)) && isByWork(m, all) && (mayGo || isPassing || !all.some((o) => o !== m && comesTowards(m, o)));
  m.passes = Math.min(1, Math.max(0, (m.passes || 0) + (goes ? dt : -dt) * 0.9));
  if (!m.cab) m.aside = Math.min(1, Math.max(0, (m.aside || 0) + (!goes && !m.legs.some((l) => l.way.a.out || l.way.b.out) && all.some((o) => o !== m && o.passes > 0.2 && comesTowards(m, o)) ? dt : -dt) * 1.4)); // makes room for who is passing
  const own = player.size > 0 ? speedBehind(m, player, brakes) : Infinity, held = player.size > 0 && !m.works && (m.shock > 0 || own < 0.6);
  // Two that wait for each other would wait for ever, so after some seconds one goes on
  const isImpatient = m.waits >= 2.5, others = all.reduce((least, o) => (o === m || (!isWalker(o) && m.frees > 0) || (isImpatient && !isWalker(o) && (o.works || Math.cos(o.turn - m.turn) < 0.5)) ? least : Math.min(least, speedBehind(m, o, brakes), speedAcross(m, o, brakes))), Infinity);
  // Who stands in the way of a vehicle that waits goes to the edge of the road
  if (m.waits > 1.2) for (const o of all) if (isWalker(o) && o.legs && apart(o.at, m.at) < 8 && speedBehind(m, o, brakes) < 1) { o.rests = 0; o.hurries = 2.5; }
  m.held = held ? (m.held || 0) + dt : 0;
  m.waits = held ? 0 : (others < 0.5 && m.speed < 0.2) || (isImpatient && m.waits < 4.5) ? m.waits + dt : 0;
  want = Math.min(want, own, others, m.cab ? cabSpeed(m, dt, brakes) : Infinity);
  if (m.shock > 0) want = 0;
  // Pulls and brakes softly, and hard only where it must
  const hard = m.shock > 0 || m.speed - want > 2.5 ? 9 : brakes * 1.3, asks = Math.min(pulls, Math.max(-hard, (want - m.speed) * 3));
  m.pull += (asks - m.pull) * (1 - Math.exp(-dt * (hard > 8 ? 30 : 8)));
  m.speed = Math.max(0, m.speed + m.pull * dt);
  if (want < 0.05 && m.speed < 0.12) { m.speed = 0; m.pull = 0; }
  // Steers for the point ahead
  const ahead = Math.max(2.2, 1.5 + m.speed * 0.5);
  let to = spotOn(m, m.legs[0], m.gone);
  for (let n = 0; n < 40 && Math.hypot(to[0] - m.at[0], to[1] - m.at[1]) < ahead; n += 1) {
    if (m.legs.length < 2 && m.gone >= m.way.long) break;
    goOn(m, 0.25); to = spotOn(m, m.legs[0], m.gone);
  }
  const far = Math.max(0.5, Math.hypot(to[0] - m.at[0], to[1] - m.at[1])), off = Math.atan2(Math.sin(Math.atan2(to[1] - m.at[1], to[0] - m.at[0]) - m.turn), Math.cos(Math.atan2(to[1] - m.at[1], to[0] - m.at[0]) - m.turn));
  const curve = Math.abs(off) > 1.5 ? Math.sign(off) / round : Math.min(1 / round, Math.max(-1 / round, (2 * Math.sin(off)) / far));
  m.curve += (curve - m.curve) * (1 - Math.exp(-dt * 9));
  const gone = m.speed * dt;
  m.turn += gone * m.curve;
  m.at = [m.at[0] + Math.cos(m.turn) * gone, m.at[1] + Math.sin(m.turn) * gone];
  // Two wheels lean into the bend, four a little out of it; the nose goes down when braking
  const push = (m.speed * m.speed * m.curve) / 9.8, k = 1 - Math.exp(-dt * 6), isOnTwo = m.kind === "motorbike" || m.kind === "rider" || m.kind === "cycle";
  m.lean += ((isOnTwo ? -Math.min(0.5, Math.max(-0.5, push * 1.25)) : Math.min(0.05, Math.max(-0.05, push * 0.16))) - m.lean) * k;
  m.nod += (Math.min(0.03, Math.max(-0.045, m.pull * (isOnTwo ? 0.009 : 0.011))) - m.nod) * k;
  if (m.legs.length > 1 || !endOf(m).out) return Infinity;
  const a = m.from.at, b = endOf(m).at; // metres until it has left, along the road: who comes a little beside the end does not turn back for it
  return 0.9 + Math.max(0, ((b[0] - m.at[0]) * (b[0] - a[0]) + (b[1] - m.at[1]) * (b[1] - a[1])) / m.way.long);
}
// Nobody on foot goes through a vehicle or the player
function clearOf(m, at, all) {
  for (const o of all) if (!isWalker(o) && o.size > 0.5) at = awayFromMover(o, at, 0.34) || at;
  return (player.size > 0 && awayFromMover(player, at, 0.3)) || at;
}
function walk(m, dt, all) {
  plan(m);
  if (m.rests > 0) m.rests -= dt; // stands a while
  else if (Math.random() < dt * 0.015) m.rests = between(3, 8);
  // Steps aside for who comes the other way or stands there
  m.asks = (m.asks || 0) - dt;
  m.yields = Math.max(0, (m.yields || 0) - dt); m.hurries = Math.max(0, (m.hurries || 0) - dt);
  if (m.asks <= 0) {
    m.asks = 0.3; m.aims = 0;
    const c = Math.cos(m.turn), s = Math.sin(m.turn);
    for (const o of player.size > 0 ? [...all, player] : all) { // round vehicles that stand, and round the player; lets those go first that drive
      if (o.size < 0.3 || (isWalker(o) && o !== player) || Math.abs(o.at[0] - m.at[0]) > 10 || Math.abs(o.at[1] - m.at[1]) > 10) continue;
      const x = o.at[0] - m.at[0], y = o.at[1] - m.at[1], ahead = x * c + y * s, off = y * c - x * s, a = Math.abs(Math.cos(o.turn - m.turn)), b = Math.abs(Math.sin(o.turn - m.turn));
      const half = HALF[o.kind] || 0.3, long = o === player ? 0.3 : KINDS[o.kind].long / 2, wide = a * half + b * long + 0.5, deep = a * long + b * half;
      if (o !== player && o.speed > 0.8) {
        const p = Math.cos(o.turn), q = Math.sin(o.turn), near = -(x * p + y * q), side = Math.abs(y * p - x * q); // the walker as the driver sees them
        if (b > 0.4 && near > 0 && near < 2 + o.speed * 2 && side > half + 0.35 && side < half + 2.2 && ahead > 0) m.yields = 0.6;
      } else if (ahead > -deep - 0.4 && ahead < deep + 3.2 && Math.abs(off) < wide) { m.aims = Math.max(-3, Math.min(3, (m.dodge || 0) + off + (off < -0.4 ? wide : -wide))); break; }
    }
    if (!m.aims && m.hurries > 0) m.aims = 0.9;
    if (!m.aims) for (const o of all) {
      if (o === m || o.mate === m || !isWalker(o) || Math.abs(o.at[0] - m.at[0]) > 3 || Math.abs(o.at[1] - m.at[1]) > 3) continue;
      const x = o.at[0] - m.at[0], y = o.at[1] - m.at[1], ahead = x * c + y * s, off = y * c - x * s;
      if (ahead > 0.1 && ahead < 2.6 && Math.abs(off) < 0.6 && Math.cos(o.turn - m.turn) < 0.6) { m.aims = off > 0 ? -0.5 : 0.35; break; }
    }
  }
  m.dodge = (m.dodge || 0) + ((m.aims || 0) - (m.dodge || 0)) * (1 - Math.exp(-dt * 3));
  let to = spotOn(m, m.legs[0], m.gone);
  for (let n = 0; n < 12 && Math.hypot(to[0] - m.at[0], to[1] - m.at[1]) < 0.9; n += 1) {
    if (m.legs.length < 2 && m.gone >= m.way.long) break;
    goOn(m, 0.2); to = spotOn(m, m.legs[0], m.gone);
  }
  const x = to[0] - m.at[0], y = to[1] - m.at[1], far = Math.hypot(x, y), rests = m.rests > 0, waits = !rests && m.yields > 0;
  // One who stands looks about, or at the friend they walk with
  if (rests) { if (!m.glance || (m.glanced -= dt) <= 0) { m.glance = m.friend ? 0 : between(-0.9, 0.9); m.glanced = between(1.5, 3.5); } } else m.glance = 0;
  const way = rests ? (m.friend ? Math.atan2(m.friend.at[1] - m.at[1], m.friend.at[0] - m.at[0]) : (m.stood ??= m.turn) + m.glance) : Math.atan2(y, x);
  if (!rests) m.stood = undefined;
  const off = Math.abs(turnTo(m, way, dt)), want = rests || (waits && !m.hurries) ? 0 : m.top * (m.hurries > 0 ? 1.35 : 1) * Math.max(0.12, Math.cos(Math.min(1.5, off))); // slower round a corner
  m.speed += Math.max(-dt * 2.4, Math.min(dt * 1.5, want - m.speed));
  if (m.speed < 0.02) m.speed = 0;
  const gone = m.speed * dt;
  const was = m.at;
  m.at = clearOf(m, [was[0] + Math.cos(m.turn) * gone, was[1] + Math.sin(m.turn) * gone], all);
  // Shut in between vehicles that all wait for this one: goes back the way it came
  m.shut = gone > 0.4 * dt && apart(was, m.at) < gone * 0.35 ? (m.shut || 0) + dt : Math.max(0, (m.shut || 0) - dt);
  if (m.shut > 1.6) { const leg = { way: m.way, from: endOf(m) }; Object.assign(m, leg, { legs: [leg], gone: Math.max(0, m.way.long - m.gone), shut: 0, rests: 0, hurries: 2.5 }); }
  stepOn(m, gone + Math.abs(m.spin) * dt * 0.14, dt, m.tall * 1.05); // the feet also move when somebody turns on the spot
  m.high += (groundAt(m, m.at) - m.high) * (1 - Math.exp(-dt * 10));
  return m.legs.length < 2 && endOf(m).out ? m.way.long - m.gone + far : Infinity;
}
// A friend keeps at the side of somebody, and both look at each other when they stand
export function walkWith(o, dt, all) {
  const a = o.mate, s = 0.68, to = [a.at[0] + Math.sin(a.turnOf ?? a.turn) * s, a.at[1] - Math.cos(a.turnOf ?? a.turn) * s], x = to[0] - o.at[0], y = to[1] - o.at[1], far = Math.hypot(x, y), rests = a.rests > 0;
  if (!rests) a.turnOf = a.turn; // who turns to talk does not swing the other round
  a.friend = o;
  o.way = a.way; o.size = a.size;
  // Come in through another gate, or left behind: fades out, and in again at the friend's side
  o.lost = far > 4 && o.size > 0 ? Math.min(1, (o.lost || 0) + dt * 2.5) : Math.max(0, (o.lost || 0) - dt * 2.5);
  o.size = a.size * (1 - o.lost);
  if (far > 4 && o.size < 0.05) Object.assign(o, { at: to, turn: a.turn, high: groundAt(a, to) });
  const want = far < 0.05 ? 0 : Math.min(a.top * 1.5, a.speed + far * 2);
  o.speed += Math.max(-dt * 3, Math.min(dt * 2.5, want - o.speed));
  const gone = Math.min(Math.hypot(...[to[0] - o.at[0], to[1] - o.at[1]]), o.speed * dt);
  turnTo(o, rests ? Math.atan2(a.at[1] - o.at[1], a.at[0] - o.at[0]) : far > 0.5 ? Math.atan2(y, x) : a.turn, dt);
  if (far > 0.001 && far <= 4) o.at = clearOf(o, [o.at[0] + (x / far) * gone, o.at[1] + (y / far) * gone], all);
  stepOn(o, gone + Math.abs(o.spin) * dt * 0.14, dt, o.tall * 1.05);
  o.high += (groundAt(o, o.at) - o.high) * (1 - Math.exp(-dt * 10));
  // Now one talks with the hands, now the other
  const talks = rests ? Math.max(0, Math.sin((a.rests + (o.phase % 1)) * 1.1)) : 0;
  o.lift = -0.22 * talks * (0.75 + 0.25 * Math.sin(a.rests * 5)); a.lift = rests ? -0.22 * (1 - talks) * (0.75 + 0.25 * Math.sin(a.rests * 4.3)) : 0;
}
export function moveMover(m, dt, all) {
  if (m.cab?.away > 0) { m.cab.away -= dt; if (m.cab.away <= 0) sendCab(m); return; }
  m.comes = Math.min(1, m.comes + dt / 0.8);
  const left = (isWalker(m) ? walk : drive)(m, dt, all);
  m.size = ease(m.comes) * ease(Math.min(1, Math.max(0, left - 0.9) / 2.6));
  if (left > 1) return;
  if (m.cab) { m.cab.away = between(30, 60); m.size = 0; m.speed = 0; return; }
  // Gone through the gate; another comes in somewhere
  const gates = ends.filter((n) => n.ways.some((w) => allowed[m.kind].has(w))), free = gates.filter((n) => isWalker(m) || !all.some((o) => o !== m && !isWalker(o) && apart(o.at, n.at) < 16));
  if (!free.length) { m.size = 0; return; } // waits until there is room
  const from = any(free), leg = { way: from.ways.find((w) => allowed[m.kind].has(w)), from };
  Object.assign(m, leg, { legs: [leg], gone: 0, comes: 0, size: 0, tint: Math.random(), speed: isWalker(m) ? 0 : Math.min(2, m.top) });
  putAt(m);
}

/* The two 7-seater cabs of the college, as the project owner says: they wait at the IIITD Sign, take students to the metro station
   through Gate 1, and come back the same way. How long they wait and stay away is made up. */
const WAITS = [25, 50];
const cabStand = (() => {
  const sign = places.find((p) => p.id === "iiitd-sign"), gate = places.find((p) => p.id === "gate-1"), net = allowed.cab;
  if (!sign || !gate) return null;
  const out = ends.filter((n) => n.ways.some((w) => net.has(w))).reduce((a, b) => (a && apart(a.at, gate.at) < apart(b.at, gate.at) ? a : b), null); // through the opening of Gate 1
  // The longest straight piece of road beside the sign, in the direction of the gate
  const close = [...net].filter((w) => w.long > 12 && toEdge(sign.at, [w.a.at, w.b.at]) < 22).sort((a, b) => toEdge(sign.at, [a.a.at, a.b.at]) - toEdge(sign.at, [b.a.at, b.b.at]))[0];
  if (!out || !close) return null;
  // The shortest drive from one leg to another, without turning round on the road
  const route = (start, isEnd) => {
    const list = [{ leg: start, long: 0, before: null }], seen = [];
    while (list.length) {
      list.sort((a, b) => b.long - a.long);
      const now = list.pop();
      if (seen.some((l) => l.way === now.leg.way && l.from === now.leg.from)) continue;
      seen.push(now.leg);
      if (isEnd(now.leg)) { const legs = []; for (let n = now; n; n = n.before) legs.unshift(n.leg); return legs; }
      const here = endOf(now.leg);
      for (const way of here.ways) if (way !== now.leg.way && net.has(way)) list.push({ leg: { way, from: here }, long: now.long + now.leg.way.long, before: now });
    }
    return null;
  };
  const away = [close.a, close.b].map((from) => route({ way: close, from }, (l) => endOf(l) === out)).filter(Boolean).sort((a, b) => a.length - b.length)[0];
  if (!away) return null;
  const into = out.ways.filter((w) => net.has(w)).map((way) => route({ way, from: out }, (l) => l.way === close && l.from === away[0].from)).find(Boolean);
  // From the gate they follow the real road to the metro station, and come back on it
  const outside = cabLine.slice(cabLine.findIndex((p) => !isIn(p, edge.ring) && apart(p, out.at) > 3 && p[1] < out.at[1])), stops = [{ at: out.at, out: false, ways: [] }, ...outside.map((at) => ({ at, out: false, ways: [] }))], road = stops.slice(1).map((b, i) => ({ way: { a: stops[i], b, long: apart(stops[i].at, b.at), wide: 5.5, isRoad: true, isOutside: true }, from: stops[i] }));
  stops.at(-1).out = true;
  return into && { into: [...road.map(({ way }) => ({ way, from: way.b })).reverse(), ...into], away: [...away, ...road], spots: [close.long - 3.4, close.long - 11.2] };
})();
let cabs = 0;
function newCab() {
  const n = cabs % 2, leg = cabStand.away[0];
  cabs += 1;
  const m = { kind: "cab", ...leg, legs: [...cabStand.away], tour: true, gone: cabStand.spots[n], top: between(...KINDS.cab.speed), speed: 0, beside: 0, size: 1, comes: 1, aside: 1, rests: 0, phase: 0, gait: 0, tall: 1, tint: 0, works: true, cab: { spot: cabStand.spots[n], waits: n ? 45 : 14, away: 0 } };
  m.waits = 0;
  return putAt(m);
}
function sendCab(m) { // back in through the gate
  const legs = [...cabStand.into, ...cabStand.away.slice(1)];
  Object.assign(m, legs[0], { legs, gone: 0, comes: 0, size: 0, speed: 2, aside: 0, passes: 0, works: false });
  m.cab.waits = between(...WAITS);
  putAt(m);
}
// How fast a cab may go so that it stops at its place beside the road. It waits there a while, and then goes on.
function cabSpeed(m, dt, brakes) {
  const { cab } = m, stop = cabStand.away[0], a = stop.from.at, b = endOf(stop).at, t = [(b[0] - a[0]) / stop.way.long, (b[1] - a[1]) / stop.way.long];
  let left = Infinity, long = -m.gone;
  if (cab.waits > 0) for (const [i, l] of m.legs.entries()) {
    if (l.way === stop.way && l.from === stop.from) { left = i ? long + cab.spot + 2.5 : cab.spot - (m.at[0] - a[0]) * t[0] - (m.at[1] - a[1]) * t[1]; break; }
    long += l.way.long;
  }
  m.stops = left < 25;
  m.aside = Math.min(1, Math.max(0, (m.aside || 0) + (left < 9 ? dt : -dt) * 0.6));
  m.works = left < 0.3 && m.speed < 0.3; // the others drive round it
  if (!m.stops) return Infinity;
  if (m.works) { cab.waits -= dt; return 0; }
  return Math.sqrt(2 * brakes * 0.6 * Math.max(0, left - 0.1));
}
// Height of what it stands on, and for a vehicle how far it leans up or down the slope
export function stands(m) {
  if (isWalker(m)) return { high: m.high, tip: 0 };
  const c = Math.cos(m.turn) * 1.2, s = Math.sin(m.turn) * 1.2;
  if (m.way?.isOutside) return { high: approachHigh(m.at) + 0.02, tip: Math.atan2(approachHigh([m.at[0] + c, m.at[1] + s]) - approachHigh([m.at[0] - c, m.at[1] - s]), 2.4) };
  return { high: levelAt(m.at) + 0.51, tip: Math.atan2(levelAt([m.at[0] + c, m.at[1] + s]) - levelAt([m.at[0] - c, m.at[1] - s]), 2.4) };
}
