// Walking routes along the mapped roads and footpaths, in metres. From a door to the nearest path is a straight line.
import { isIn, paths, placeById, places } from "./places";

const apart = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const keyOf = ([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`;
const SPARE = 15; // how much further than the nearest path another one may be
const JOIN = 5; // a path that ends this close to another one is taken to meet it

const onLine = (p, a, b) => {
  const dx = b[0] - a[0], dy = b[1] - a[1], t = Math.min(1, Math.max(0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy || 1)));
  return [a[0] + dx * t, a[1] + dy * t];
};

const at = new Map(), links = new Map();
const link = (a, b) => {
  for (const [p, q] of [[a, b], [b, a]]) {
    at.set(keyOf(p), p);
    links.set(keyOf(p), [...(links.get(keyOf(p)) || []), [keyOf(q), apart(p, q)]]);
  }
};
const inside = paths.filter((p) => !p.outside);
let pieces = inside.flatMap(({ id, line }) => line.slice(1).map((b, i) => ({ id, a: line[i], b })));
const nearest = (p, list) => list.reduce((best, piece) => {
  const on = onLine(p, piece.a, piece.b), far = apart(p, on);
  return !best || far < best.far ? { piece, on, far } : best;
}, null);
// Split a path where the end of another one nearly touches it
for (const { id, line } of inside) {
  for (const end of [line[0], line.at(-1)]) {
    if (pieces.some((q) => q.id !== id && (keyOf(q.a) === keyOf(end) || keyOf(q.b) === keyOf(end)))) continue;
    const near = nearest(end, pieces.filter((q) => q.id !== id));
    if (!near || near.far > JOIN) continue;
    const { piece, on } = near;
    pieces = [...pieces.filter((q) => q !== piece), { ...piece, b: on }, { ...piece, a: on }, { id, a: end, b: on }];
  }
}
pieces = pieces.filter((q) => keyOf(q.a) !== keyOf(q.b));
for (const { a, b } of pieces) link(a, b);

// Only the paths that hang together are walked
const reach = (start) => {
  const seen = new Set([start]), next = [start];
  while (next.length) for (const [k] of links.get(next.pop())) if (!seen.has(k)) { seen.add(k); next.push(k); }
  return seen;
};
const groups = [];
for (const k of links.keys()) if (!groups.some((g) => g.has(k))) groups.push(reach(k));
const joined = groups.reduce((big, g) => (g.size > big.size ? g : big), new Set());
const walkable = pieces.filter((q) => joined.has(keyOf(q.a)));
export const unjoined = inside.filter((p) => !joined.has(keyOf(p.line[0]))).map((p) => p.id);

const buildings = places.filter((p) => p.kind === "building");
// Whether a straight line goes through a building
const isBlocked = (a, b) => {
  const steps = Math.ceil(apart(a, b));
  return Array.from({ length: Math.max(0, steps - 1) }, (_, i) => [a[0] + ((b[0] - a[0]) * (i + 1)) / steps, a[1] + ((b[1] - a[1]) * (i + 1)) / steps])
    .some((p) => buildings.some((place) => isIn(p, place.ring)));
};

// Where a walk can begin or end: the marked entrances, or else any side with a path close to it
const doors = new Map();
function doorsOf(id) {
  if (Array.isArray(id)) return [{ spot: id, ...nearest(id, walkable) }];
  if (!doors.has(id)) {
    const place = placeById.get(id);
    const own = place.entrances?.filter((e) => !e.back); // a back door alone says nothing about the front
    const spots = own?.length ? own.map((e) => e.at)
      : place.ring ? place.ring.slice(1).flatMap((b, i) => [0, 0.25, 0.5, 0.75].map((t) => [place.ring[i][0] + (b[0] - place.ring[i][0]) * t, place.ring[i][1] + (b[1] - place.ring[i][1]) * t])) : [place.at];
    const found = spots.map((spot) => ({ spot, ...nearest(spot, walkable) }));
    if (!own?.length) {
      const least = Math.min(...found.map((d) => d.far)), close = new Map(); // one spot for each path piece
      for (const piece of walkable) {
        const d = spots.map((spot) => { const on = onLine(spot, piece.a, piece.b); return { spot, piece, on, far: apart(spot, on) }; }).reduce((a, b) => (b.far < a.far ? b : a));
        if (d.far <= least + SPARE && !isBlocked(d.spot, d.on)) close.set(piece, d);
      }
      found.splice(0, found.length, ...(close.size ? close.values() : [found.find((d) => d.far === least)]));
    }
    doors.set(id, found);
  }
  return doors.get(id);
}

// The shortest way to a place, from another one or from a point in metres: { line, metres }
export function routeBetween(fromId, toId) {
  const from = doorsOf(fromId), to = doorsOf(toId), far = new Map(), before = new Map(), open = new Map();
  let best = null;
  const offer = (metres, line) => { if (!best || metres < best.metres) best = { metres, line }; };
  for (const d of from) {
    for (const e of to) if (d.piece === e.piece) offer(d.far + apart(d.on, e.on) + e.far, [d.spot, d.on, e.on, e.spot]);
    for (const end of [d.piece.a, d.piece.b]) {
      const metres = d.far + apart(d.on, end);
      if (metres < (far.get(keyOf(end)) ?? Infinity)) { far.set(keyOf(end), metres); before.set(keyOf(end), d); open.set(keyOf(end), metres); }
    }
  }
  const done = new Set();
  while (open.size) {
    const [k, metres] = [...open].reduce((a, b) => (b[1] < a[1] ? b : a));
    open.delete(k); done.add(k);
    for (const [q, long] of links.get(k)) {
      if (done.has(q) || metres + long >= (far.get(q) ?? Infinity)) continue;
      far.set(q, metres + long); before.set(q, k); open.set(q, metres + long);
    }
  }
  for (const e of to) for (const end of [e.piece.a, e.piece.b]) {
    const metres = (far.get(keyOf(end)) ?? Infinity) + apart(end, e.on) + e.far;
    if (best && metres >= best.metres) continue;
    const line = [e.spot, e.on];
    let k = keyOf(end);
    while (typeof k === "string") { line.push(at.get(k)); k = before.get(k); }
    offer(metres, [...line, k.on, k.spot].reverse());
  }
  return { ...best, line: best.line.filter((p, i, all) => !i || apart(p, all[i - 1]) > 0.05) };
}

// The clear turns on a way: [{ metres from its start, side }]. Bends that follow closely on one another count as one.
export function turnsOn(line) {
  let gone = 0;
  const marks = line.map((p, i) => ({ p, metres: (gone += i ? apart(p, line[i - 1]) : 0) })).reduce((kept, m) => (kept.length && apart(m.p, kept.at(-1).p) < 4 ? kept : [...kept, m]), []);
  return marks.slice(1, -1).flatMap(({ p, metres }, i) => {
    const a = marks[i].p, c = marks[i + 2].p, come = [p[0] - a[0], p[1] - a[1]], go = [c[0] - p[0], c[1] - p[1]];
    const turn = Math.atan2(come[0] * go[1] - come[1] * go[0], come[0] * go[0] + come[1] * go[1]);
    return Math.abs(turn) > 0.7 ? [{ metres, side: turn > 0 ? "left" : "right" }] : [];
  });
}

// The next clear turn for somebody at the start of a way, or null if it goes straight on
export const nextTurn = (line) => turnsOn(line.length > 2 ? line.slice(1) : line)[0] || null;
