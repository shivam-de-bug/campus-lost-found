// What stands on the roofs of the hostels and homes: water tanks, a boiler, and mist guns that settle the dust on the
// road below. The project owner asked for them; their spots and sizes are estimates.
import { CylinderGeometry, SphereGeometry } from "three";
import { baseOf } from "./levels";
import { isIn, paths, places, toEdge } from "./places";

const closed = (ring) => [...ring, ring[0]], apart = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const roads = paths.filter((p) => !p.outside && p.kind === "road"), outlines = places.filter((p) => p.kind === "building").map((p) => p.ring);
export const mistGuns = []; // { at, high, turn } of each nozzle, for the mist itself

// Four large tanks on a steel stand, with the pipes that join them
function tanks(pieces, at, top) {
  for (const u of [-1.1, 1.1]) pieces.solid("frame", [at(u - 0.9, -2.15), at(u + 0.9, -2.15), at(u + 0.9, 2.15), at(u - 0.9, 2.15)], top + 0.42, top + 0.55);
  for (const u of [-1.9, 1.9]) for (const w of [-2, 0, 2]) pieces.drum("frame", at(u, w), 0.09, top, top + 0.45);
  for (const u of [-1.1, 1.1]) for (const w of [-1.1, 1.1]) {
    const p = at(u, w), low = top + 0.55;
    pieces.drum("tank", p, 0.95, low, low + 1.75);
    for (const h of [0.3, 0.72, 1.14, 1.56]) pieces.drum("tank", p, 1, low + h, low + h + 0.1);
    pieces.shape("tank", new SphereGeometry(0.95, 20, 5, 0, Math.PI * 2, 0, Math.PI / 2).scale(1, 0.42, 1).translate(p[0], low + 1.75, -p[1]));
    pieces.drum("trim", p, 0.27, low + 2.08, low + 2.22);
  }
  for (const w of [-1.1, 1.1]) pieces.solid("trim", [at(-1.1, w - 0.05), at(1.1, w - 0.05), at(1.1, w + 0.05), at(-1.1, w + 0.05)], top + 0.6, top + 0.7);
}
// A boiler lying on two feet, with its burner, its chimney and the hot pipe to the tanks
function boiler(pieces, at, top, turn) {
  const lying = (colour, r, long, u, h, w = 0) => { const p = at(u, w); pieces.shape(colour, new CylinderGeometry(r, r, long, 20).rotateZ(Math.PI / 2).rotateY(turn).translate(p[0], top + h, -p[1])); };
  for (const u of [-0.95, 0.95]) pieces.solid("frame", [at(u - 0.12, -0.6), at(u + 0.12, -0.6), at(u + 0.12, 0.6), at(u - 0.12, 0.6)], top, top + 0.6);
  lying("concrete", 0.78, 3, 0, 1.25);
  for (const u of [-1.5, -0.6, 0.6, 1.5]) lying("frame", 0.8, 0.07, u, 1.25);
  lying("accent", 0.42, 0.5, 1.72, 1.15); lying("frame", 0.16, 0.45, 2.1, 1.15);
  pieces.drum("frame", at(-1.1, 0), 0.17, top + 1.9, top + 3.9); pieces.drum("trim", at(-1.1, 0), 0.25, top + 3.85, top + 4.02);
  lying("coral", 0.07, 2.6, 0, 0.35, 0.95);
}
// A mist gun on a turning foot: a wide barrel with a ring of nozzles at its mouth
function gun(pieces, [x, y], top, turn) {
  const at = (u, w) => [x + u * Math.cos(turn) - w * Math.sin(turn), y + u * Math.sin(turn) + w * Math.cos(turn)], LEAN = 0.2, high = top + 1.45;
  pieces.drum("frame", [x, y], 0.62, top, top + 0.22); pieces.drum("frame", [x, y], 0.2, top + 0.22, top + 0.75);
  for (const w of [-0.56, 0.56]) pieces.solid("frame", [at(-0.14, w - 0.05), at(0.14, w - 0.05), at(0.14, w + 0.05), at(-0.14, w + 0.05)], top + 0.7, high + 0.12);
  pieces.solid("frame", [at(-0.14, -0.6), at(0.14, -0.6), at(0.14, 0.6), at(-0.14, 0.6)], top + 0.66, top + 0.76);
  const barrel = (colour, front, back, long, u) => pieces.shape(colour, new CylinderGeometry(front, back, long, 20).rotateZ(-Math.PI / 2).translate(u, 0, 0).rotateZ(LEAN).rotateY(turn).translate(x, high, -y));
  barrel("court", 0.4, 0.5, 1.5, 0.1); barrel("accent", 0.52, 0.52, 0.16, -0.66); barrel("trim", 0.47, 0.47, 0.13, 0.86); barrel("frame", 0.34, 0.34, 0.02, 0.94);
  return { nose: at(0.95, 0), high: high + 0.2 };
}

// Finds free spots on a roof and furnishes them. Gives back what the solar panels have to leave room for.
export function furnishRoof(pieces, place, ring, top, higher) {
  const rim = closed(ring), over = higher.map(closed), things = [];
  const room = (p) => (isIn(p, rim) ? Math.min(toEdge(p, rim), ...over.map((h) => (isIn(p, h) ? 0 : toEdge(p, h))), ...things.map(([q, r]) => apart(p, q) - r)) : 0);
  const side = (p) => ring.reduce((best, a, i) => { const b = ring[(i + 1) % ring.length]; return toEdge(p, [a, b]) < best.far && apart(a, b) > 5 ? { far: toEdge(p, [a, b]), turn: Math.atan2(b[1] - a[1], b[0] - a[0]) } : best; }, { far: Infinity, turn: 0 }).turn;
  const frame = ([x, y], turn) => (u, w) => [x + u * Math.cos(turn) - w * Math.sin(turn), y + u * Math.sin(turn) + w * Math.cos(turn)];
  const xs = ring.map((p) => p[0]), ys = ring.map((p) => p[1]), spots = [];
  for (let x = Math.min(...xs); x < Math.max(...xs); x += 1) for (let y = Math.min(...ys); y < Math.max(...ys); y += 1) spots.push([x, y]);

  // The mist guns first: at the edge, where a road runs below and no building stands in between
  const edges = ring.flatMap((a, i) => {
    const b = ring[(i + 1) % ring.length], long = apart(a, b), t = [(b[0] - a[0]) / long, (b[1] - a[1]) / long];
    return long < 5 ? [] : [0.25, 0.5, 0.75].flatMap((k) => [1, -1].flatMap((s) => {
      const n = [-t[1] * s, t[0] * s], q = [a[0] + t[0] * long * k, a[1] + t[1] * long * k], p = [q[0] - n[0] * 1.3, q[1] - n[1] * 1.3];
      if (isIn([q[0] + n[0] * 0.3, q[1] + n[1] * 0.3], rim) || room(p) < 1.1) return [];
      for (let d = 2; d < 34; d += 1) {
        const r = [q[0] + n[0] * d, q[1] + n[1] * d];
        if (outlines.some((o) => isIn(r, o))) return [];
        if (roads.some((w) => toEdge(r, w.line) < 1.5)) return [{ p, far: d, turn: Math.atan2(n[1], n[0]) }];
      }
      return [];
    }));
  }).sort((a, b) => a.far - b.far);
  const own = [];
  for (const e of edges) if (own.length < 2 && own.every((o) => apart(o.p, e.p) > 20)) own.push(e);
  for (const { p, turn } of own) { const { nose, high } = gun(pieces, p, top, turn); things.push([p, 1.2]); mistGuns.push({ at: nose, high: baseOf(place) + high, turn }); }

  const near = (q) => (p) => Math.min(room(p), 4) - apart(p, q) * 0.02, middle = [(Math.min(...xs) + Math.max(...xs)) / 2, (Math.min(...ys) + Math.max(...ys)) / 2];
  const best = (need, from) => { const score = near(from), fits = spots.filter((p) => room(p) > need); return fits.length ? fits.reduce((a, b) => (score(b) > score(a) ? b : a)) : null; };
  const first = best(3, middle);
  if (!first) return things;
  tanks(pieces, frame(first, side(first)), top); things.push([first, 3]);
  const hot = best(2.3, first);
  if (hot) { const turn = side(hot); boiler(pieces, frame(hot, turn), top, turn); things.push([hot, 2.4]); }
  const far = spots.filter((p) => apart(p, first) > 22 && room(p) > 3);
  if (far.length) { const p = far.reduce((a, b) => (room(b) > room(a) ? b : a)); tanks(pieces, frame(p, side(p)), top); things.push([p, 3]); }
  return things;
}
