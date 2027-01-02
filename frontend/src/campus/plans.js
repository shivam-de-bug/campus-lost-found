// Fits the rooms of `rooms.js` into the true outline of their building. The outline is real; how the floor is divided is an estimate.
import { isIn, placeById } from "./places";
import { ARMS, KINDS, roomsOn } from "./rooms";

const sub = (a, b) => [a[0] - b[0], a[1] - b[1]], dot = (a, b) => a[0] * b[0] + a[1] * b[1];
// The part of a shape on the side of a line that `n` points to
function cut(ring, p, n) {
  return ring.flatMap((a, i) => {
    const b = ring[(i + 1) % ring.length], s = dot(sub(a, p), n), t = dot(sub(b, p), n), k = s / (s - t);
    return [...(s >= 0 ? [a] : []), ...(s * t < 0 ? [[a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k]] : [])];
  });
}
// Cutting leaves thin spikes along the outline, and points that stand twice
function clean(ring) {
  let out = ring, before;
  do {
    before = out.length;
    out = out.filter((p, i) => { const q = out[(i + 1) % out.length]; return Math.hypot(p[0] - q[0], p[1] - q[1]) > 0.02; });
    out = out.filter((p, i) => { const a = sub(p, out.at(i - 1)), b = sub(out[(i + 1) % out.length], p); return dot(a, b) > -0.985 * Math.hypot(...a) * Math.hypot(...b); });
  } while (out.length < before && out.length > 2);
  return out;
}
export const areaOf = (ring) => Math.abs(ring.reduce((s, [x, y], i) => { const [u, v] = ring[(i + 1) % ring.length]; return s + x * v - u * y; }, 0)) / 2;
// The point of a shape that lies farthest inside, where its name goes
function heartOf(ring) {
  const xs = ring.map((p) => p[0]), ys = ring.map((p) => p[1]), [l, r, b, t] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)], closed = [...ring, ring[0]];
  const mid = [(l + r) / 2, (b + t) / 2];
  let best = mid, most = -1;
  for (let i = 1; i < 12; i += 1) for (let k = 1; k < 12; k += 1) {
    const p = [l + ((r - l) * i) / 12, b + ((t - b) * k) / 12];
    if (!isIn(p, closed)) continue;
    const free = Math.min(...ring.map((a, n) => { const q = closed[n + 1], d = sub(q, a), u = Math.max(0, Math.min(1, dot(sub(p, a), d) / (dot(d, d) || 1))); return Math.hypot(p[0] - a[0] - d[0] * u, p[1] - a[1] - d[1] * u); })) - Math.hypot(p[0] - mid[0], p[1] - mid[1]) * 0.02;
    if (free > most) { most = free; best = p; }
  }
  return best;
}
const same = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]) < 0.01;

function armPlan(arm, arms, rings, rooms) {
  const [a, b] = arm.line, long = Math.hypot(b[0] - a[0], b[1] - a[1]), u = [(b[0] - a[0]) / long, (b[1] - a[1]) / long], left = [-u[1], u[0]];
  // Where two arms meet, each keeps its side of the line halfway between them
  const joints = arm.line.flatMap((p, end) => arms.filter((o) => o !== arm).flatMap((o) => o.line.flatMap((q, n) => {
    if (!same(p, q)) return [];
    const d = sub(o.line[1 - n], q), l = Math.hypot(...d), away = [d[0] / l, d[1] / l], own = end ? [-u[0], -u[1]] : u;
    return [{ end, p, n: sub(own, away) }];
  })));
  const LAP = 12, from = joints.some((j) => j.end === 0) ? -LAP : 0, to = joints.some((j) => j.end === 1) ? long + LAP : long;
  const piece = (s, t, side, near, deep) => { // from `s` to `t` along the corridor, and from `near` to `deep` away from it
    const v = side < 0 ? [-left[0], -left[1]] : left, at = (k) => [a[0] + u[0] * k, a[1] + u[1] * k];
    const best = rings.map((ring) => {
      let out = cut(cut(ring, at(s), u), at(t), [-u[0], -u[1]]);
      out = cut(cut(out, [a[0] + v[0] * near, a[1] + v[1] * near], v), [a[0] + v[0] * deep, a[1] + v[1] * deep], [-v[0], -v[1]]);
      for (const j of joints) out = cut(out, j.p, j.n);
      return clean(out);
    }).sort((p, q) => areaOf(q) - areaOf(p))[0];
    return best.length > 2 && areaOf(best) > 2 ? { ring: best, u, v, origin: [a[0] + u[0] * s + v[0] * near, a[1] + u[1] * s + v[1] * near], long: t - s, deep: deep - near } : null;
  };
  const cells = [], put = (room, s, t, side) => {
    const isFirst = s < 0.01, isLast = t > long - 0.01, full = !side;
    const cell = full ? piece(isFirst ? from : s, isLast ? to : t, 1, -arm.right, arm.left) : piece(isFirst ? from : s, isLast ? to : t, side, arm.half, side > 0 ? arm.left : arm.right);
    if (!cell) return;
    // The outline may leave less room than the arm is wide
    const far = (way) => cell.ring.map((p) => dot(sub(p, cell.origin), way)), ss = far(cell.u), ds = far(cell.v), [s0, d0] = [Math.min(...ss), Math.min(...ds)];
    const origin = [cell.origin[0] + cell.u[0] * s0 + cell.v[0] * d0, cell.origin[1] + cell.u[1] * s0 + cell.v[1] * d0];
    cells.push({ ...cell, origin, long: Math.max(...ss) - s0, deep: Math.max(...ds) - d0, room, full, mid: arm.right - d0, heart: heartOf(cell.ring), isAlone: full && !arm.half });
  };
  // Rooms over the whole width go to the far end, the others to the shorter side of what is left
  const over = rooms.filter((r) => r.full || !arm.half), rest = rooms.filter((r) => !over.includes(r));
  const fills = rest.filter((r) => r.fill), set = rest.filter((r) => !r.fill), need = over.reduce((s, r) => s + r.size, 0);
  const isAll = !rest.length, k = isAll && need ? long / need : Math.min(1, (long * (set.length ? 0.72 : 1)) / (need || 1));
  let end = long;
  for (const room of [...over].reverse()) { put(room, end - room.size * k, end, 0); end -= room.size * k; }
  if (isAll) { if (!over.length) put({ kind: "blank", id: `blank ${arm.id}`, title: "" }, 0, long, 0); return cells; }
  const sides = [1, -1].filter((s) => (s > 0 ? arm.left : arm.right) > arm.half).map((side) => ({ side, rooms: [], used: 0 }));
  for (const room of set) {
    const wanted = sides.find((s) => room.side && (room.side === "left") === (s.side > 0)), to1 = wanted || sides.reduce((p, q) => (q.used < p.used ? q : p));
    to1.rooms.push(room); to1.used += room.size;
  }
  for (const s of sides) {
    let free = end - s.used;
    const own = [...s.rooms];
    if (fills.length && free > 2) for (const f of fills) { const n = Math.max(1, Math.floor(free / f.size)); own.push(...Array.from({ length: n }, (_, i) => ({ ...f, size: free / n, part: i }))); free = 0; }
    else if (s.used < end / 1.9) own.push({ kind: "blank", id: `blank ${arm.id}${s.side}`, title: "", size: end - s.used * 1.6, isRest: true });
    const scale = end / own.reduce((t, r) => t + r.size, 0);
    let at = 0;
    for (const room of own) { put(room, at, at + room.size * scale, s.side); at += room.size * scale; }
  }
  return cells;
}

// A floor divided around points: every room is what lies closest to its own
function seedPlan({ seeds }, ring, rooms) {
  return seeds.flatMap(([id, p]) => {
    const room = rooms.find((r) => r.arm === id);
    const own = seeds.reduce((out, [other, q]) => (other === id ? out : cut(out, [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2], sub(p, q))), ring), shape = clean(own);
    if (!room || own.length < 3) return [];
    const xs = own.map((c) => c[0]), ys = own.map((c) => c[1]), origin = [Math.min(...xs), Math.min(...ys)];
    return [{ ring: shape, u: [1, 0], v: [0, 1], origin, long: Math.max(...xs) - origin[0], deep: Math.max(...ys) - origin[1], room, heart: heartOf(shape), isAlone: true }];
  });
}

const made = new Map();
// { rings: the outlines, cells: [{ room, ring, heart, u, v, origin, long, deep }] } of one floor. Where a part has no floor (`holes`),
// `mass` are the outlines without that side, `slabs` the same with the bridges over it, and `seen` the rooms below that one looks
// down into, each with `down`: how many floors below it lies.
export function planOf(id, floor) {
  const key = `${id} ${floor}`;
  if (!made.has(key)) {
    const place = placeById.get(id), arms = ARMS[id], rooms = roomsOn(id, floor), open = (r) => r.slice(0, -1);
    let rings = [open(place.ring), ...(place.wing && floor < 2 ? [open(place.wing)] : [])];
    const now = arms.seeds ? [] : arms.filter((a) => !a.floors || a.floors.includes(floor));
    if (floor < 0) { // only as wide as its rooms and the corridor
      const { line: [a, b], half } = now[0], long = Math.hypot(...sub(b, a)), n = [(b[1] - a[1]) / long, -(b[0] - a[0]) / long];
      rings = rings.map((r) => clean(cut(r, [a[0] - n[0] * half, a[1] - n[1] * half], n)));
    }
    const cells = arms.seeds ? seedPlan(arms, rings[0], rooms) : now.flatMap((a) => armPlan(a, now, rings, rooms.filter((r) => r.arm === a.id)));
    const holes = cells.filter((c) => c.room.kind === "void"), mass = holes.reduce((list, c) => list.map((r) => clean(cut(r, c.origin, [-c.v[0], -c.v[1]]))), rings);
    const slabs = [...mass, ...cells.filter((c) => !holes.includes(c) && holes.some((h) => dot(h.v, c.v) > 0.5)).map((c) => c.ring)];
    const isOver = (c) => holes.some((h) => [c.heart, ...c.ring.map((p) => [p[0] * 0.8 + c.heart[0] * 0.2, p[1] * 0.8 + c.heart[1] * 0.2])].some((p) => isIn(p, [...h.ring, h.ring[0]])));
    const lower = holes.length ? planOf(id, floor - 1) : null, seen = lower ? [...lower.cells.filter((c) => c.room.kind !== "void").map((c) => ({ ...c, down: 1 })), ...lower.seen.map((c) => ({ ...c, down: c.down + 1 }))].filter(isOver) : [];
    made.set(key, { rings, cells, holes, mass, slabs, seen });
  }
  return made.get(key);
}
// What is written on the floor: each room once, and rows of the same kind of room once for all
export function labelsOf({ cells }) {
  const rows = new Map(), out = [];
  for (const c of cells) {
    if (c.room.part === undefined) { if (c.room.title && !["blank", "stairs", "lift", "toilets", "walkway"].includes(c.room.kind)) out.push({ room: c.room, at: c.heart }); continue; }
    rows.set(c.room.id, [...(rows.get(c.room.id) || []), c]);
  }
  for (const list of rows.values()) out.push({ room: list[0].room, at: list[Math.floor(list.length / 4)].heart });
  return out;
}
export const toneOf = (kind) => KINDS[kind].tone;
