// Where the hostel ground is held up by walls of rocks set in cement, and the stairs through those walls, as the project owner
// asked: between the two hostels, in front of the badminton court, and in the court of the Girls Hostel. Sizes are estimates.
import { isIn, placeById, toEdge } from "./places";

const isHere = ["girls-hostel", "old-boys-hostel", "nescafe"].every((id) => placeById.has(id));
// `s` metres along a road and `o` metres to its right
function frame(a, b) {
  const long = Math.hypot(b[0] - a[0], b[1] - a[1]), t = [(b[0] - a[0]) / long, (b[1] - a[1]) / long];
  return { at: (s, o) => [a[0] + t[0] * s + t[1] * o, a[1] + t[1] * s - t[0] * o], spot: (p) => [(p[0] - a[0]) * t[0] + (p[1] - a[1]) * t[1], (p[0] - a[0]) * t[1] - (p[1] - a[1]) * t[0]] };
}
const north = frame([104.4, 119.8], [123.4, 177]), bend = frame([125.8, 180.3], [140.1, 197.4]), south = frame([87.7, 56.2], [104.4, 119.8]);
const cross = (a, b) => a[0] * b[1] - a[1] * b[0], sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
const meet = (p, t, q, u) => { const k = cross(sub(q, p), u) / cross(t, u); return [p[0] + t[0] * k, p[1] + t[1] * k]; };
// A line `off` metres to the right of another one
export function shift(line, off) {
  const sides = line.slice(1).map((b, i) => { const a = line[i], long = Math.hypot(b[0] - a[0], b[1] - a[1]), t = [(b[0] - a[0]) / long, (b[1] - a[1]) / long]; return { t, p: [a[0] + t[1] * off, a[1] - t[0] * off], q: [b[0] + t[1] * off, b[1] - t[0] * off] }; });
  return line.map((_, i) => { const [v, w] = [sides[i - 1], sides[i]]; if (!v) return w.p; if (!w || Math.abs(cross(v.t, w.t)) < 1e-3) return v.q; return meet(v.p, v.t, w.p, w.t); });
}

// Stairs that turn back on themselves: one flight along the road, a landing, and a second one behind it. `dir` is the way the
// first flight goes. A part is [s from, s to, o from, o to, the way it climbs, height at its start and end]: 0 is the road, 1 the top.
const FLIGHT = 3.9, TURN = 2, OUT = 3.5, MID = [5.4, 5.7], IN = 7.6, BEHIND = 0.75;
function uStairs(foot, dir, more) {
  const s = (x) => foot + dir * x, part = (x0, x1, o0, o1, f0, f1 = f0) => (dir > 0 ? [s(x0), s(x1), o0, o1, "s", f0, f1] : [s(x1), s(x0), o0, o1, "s", f1, f0]);
  return {
    parts: [part(-more, 0, 2.4, MID[0], 0), part(0, FLIGHT, OUT, MID[0], 0, 0.5), part(FLIGHT, FLIGHT + TURN, OUT, IN, 0.5), part(0, FLIGHT, MID[1], IN, 1, 0.5), part(-more, 0, MID[1], IN + BEHIND, 1)],
    sides: [[[s(0), OUT - 0.1], [s(FLIGHT), OUT - 0.1], 0, 0.5], [[s(FLIGHT), OUT - 0.1], [s(FLIGHT + TURN), OUT - 0.1], 0.5, 0.5], [[s(FLIGHT + TURN), OUT - 0.1], [s(FLIGHT + TURN), 5.1], 0.5, 0.5],
      [[s(-more), 5.55], [s(0), 5.55], 1, 1], [[s(0), 5.55], [s(FLIGHT), 5.55], 1, 0.5]],
  };
}
const first = uStairs(3.4, 1, 1.2), second = uStairs(49.6, -1, 2.4);

// `face` is the top of the wall towards the road, with the high ground on its right. `upright` names the sides of it that stand
// straight beside the stairs, `gap` where the stairs come out: [side, metres from, metres to].
export const banks = isHere ? [
  { // from the stairs of the Girls Hostel to the Old Boys Hostel. At its top a few steps lead on to the landing with the guard (2).
    frame: north, lean: 0.9, upright: [0, 1], gap: [0, 1.5, 3.7], level: [26, 20],
    face: [north.at(-1.3, IN), north.at(9.3, IN), north.at(9.3, 5.2), north.at(20.6, 5.2)],
    road: [north.at(20.6, 2.6), north.at(-1.3, 2.6)], back: [north.at(20.6, 46), north.at(-6, 46), north.at(-4.5, 16.5), north.at(-1.6, 16.3)],
    parts: [...first.parts, [0.45, 2.2, OUT, IN + BEHIND, "s", 1, 1], [-1, 0.45, OUT + 0.1, IN, "s", 2, 1]],
    sides: [...first.sides, [[2.1, OUT - 0.1], [2.1, 5.55], 1, 1], [[-0.7, OUT - 0.1], [2.2, OUT - 0.1], 1, 1]],
  },
  { // the court of the Old Boys Hostel
    frame: north, lean: 0.9, upright: [1, 2, 3], gap: [2, 5.8, 8], level: [12, 10],
    face: [north.at(29.3, 5.2), north.at(43.7, 5.2), north.at(43.7, IN), north.at(52, IN), north.at(52, 5.2), meet(north.at(0, 5.2), sub(north.at(1, 0), north.at(0, 0)), bend.at(0, 5.2), sub(bend.at(1, 0), bend.at(0, 0))), bend.at(10.8, 5.2), bend.at(10.8, 12.2)],
    road: [bend.at(10.8, 2.6), bend.at(0, 2.6), north.at(60, 2.6), north.at(29.3, 2.6)], back: [north.at(61, 15), north.at(57.5, 24), north.at(30.5, 24), north.at(31.5, 7.9), north.at(29.3, 7.6)],
    ...second,
  },
  { // the court of the Girls Hostel, with the straight stairs to its entrance. South of it the ground stays low, for the door to the road.
    frame: south, lean: 0.7, upright: [1, 2, 3], gap: [2, 0, 2.8], level: [13.5, 10],
    face: [south.at(20.7, 6.3), south.at(31.6, 6.3), south.at(31.6, 12.6), south.at(34.4, 12.6), south.at(34.4, 6.3), south.at(54.4, 6.3)],
    road: [south.at(54.4, 2.6), south.at(10, 2.6), south.at(10, 6.4)], back: [south.at(54.4, 9.2), south.at(51.4, 9.3), south.at(50.4, 24), south.at(25.6, 24), south.at(24.3, 8), south.at(21.5, 8)],
    parts: [[31.6, 34.4, 2.4, 3.6, "o", 0, 0], [31.85, 34.15, 3.6, 7.5, "o", 0, 0.5], [31.85, 34.15, 7.5, 8.7, "o", 0.5, 0.5], [31.85, 34.15, 8.7, 12.6, "o", 0.5, 1], [31.6, 34.4, 12.6, 12.6 + BEHIND, "o", 1, 1]],
    sides: [31.73, 34.27].flatMap((s) => [[[s, 3.6], [s, 7.5], 0, 0.5], [[s, 7.5], [s, 8.7], 0.5, 0.5], [[s, 8.7], [s, 12.6], 0.5, 1]]),
  },
].map((b) => {
  const jump = shift(b.face, 0.37), ring = (...points) => [...points, points[0]], xs = [...jump, ...b.back, ...b.road].map((p) => p[0]), ys = [...jump, ...b.back, ...b.road].map((p) => p[1]);
  return { ...b, jump, high: ring(...jump, ...b.back), low: ring(...jump, ...b.road), box: [Math.min(...xs) - 3, Math.min(...ys) - 3, Math.max(...xs) + 3, Math.max(...ys) + 3] };
}) : [];
const near = (p, b) => p[0] > b.box[0] && p[1] > b.box[1] && p[0] < b.box[2] && p[1] < b.box[3];

// Whether the ground is held up at a point (`own`: how much of the height it would have by itself counts there), or how much it lies as low as the road
const ease = (k) => k * k * (3 - 2 * k), clamp = (v) => Math.min(1, Math.max(0, v));
export function bankAt(p) {
  for (const b of banks) {
    if (!near(p, b)) continue;
    if (isIn(p, b.high)) return { isHigh: true, own: ease(clamp((b.frame.spot(p)[1] - b.level[0]) / b.level[1])) };
    const k = isIn(p, b.low) ? 1 : 1 - toEdge(p, b.low) / 1.2;
    if (k > 0) return { isHigh: false, low: ease(clamp(k)) };
  }
  return null;
}
// On which part of the stairs a point lies: how far up, and in which bank
export function partAt(p) {
  for (const b of banks) {
    if (!near(p, b)) continue;
    const [s, o] = b.frame.spot(p), on = b.parts.find(([s0, s1, o0, o1]) => s >= s0 && s <= s1 && o >= o0 && o <= o1);
    if (on) return { bank: b, from: on[5], to: on[6], k: on[4] === "s" ? (s - on[0]) / (on[1] - on[0]) : (o - on[2]) / (on[3] - on[2]) };
  }
  return null;
}
// Nothing grows on the walls and stairs, nor in the narrow strip before them
export const isOnBank = (p, r) => banks.some((b) => near(p, b) && (isIn(p, b.low) || toEdge(p, b.face) < 1.1 + r || (r && toEdge(p, b.low) < r)));

// The sides of a wall without the gap for the stairs: [from, to, whether it stands upright]
export const wallSides = (b) => b.face.slice(1).flatMap((to, i) => {
  const from = b.face[i], long = Math.hypot(to[0] - from[0], to[1] - from[1]), at = (d) => [from[0] + ((to[0] - from[0]) * d) / long, from[1] + ((to[1] - from[1]) * d) / long], isUpright = b.upright.includes(i);
  const runs = b.gap[0] === i ? [[0, b.gap[1]], [b.gap[2], long]] : [[0, long]];
  return runs.filter(([c, d]) => d - c > 0.05).map(([c, d]) => ({ from: at(c), to: at(d), isUpright, side: i }));
});
const band = (a, b, left, right) => { const [p, q] = shift([a, b], right), [r, s] = shift([a, b], -left); return [p, q, s, r, p]; };
export const bankWalls = banks.map((b) => wallSides(b).map(({ from, to, isUpright }) => band(from, to, isUpright ? 0 : b.lean, 0.6))).flat();
export const bankBarriers = [...bankWalls, ...banks.flatMap((b) => b.sides.map(([p, q]) => band(b.frame.at(...p), b.frame.at(...q), 0.1, 0.1)))];
// The steps, for the flat map
export const bankSteps = banks.flatMap((b) => b.parts.filter((p) => p[5] !== p[6]).flatMap(([s0, s1, o0, o1, way]) => Array.from({ length: 6 }, (_, i) => { const k = i / 5; return way === "s" ? [b.frame.at(s0 + (s1 - s0) * k, o0), b.frame.at(s0 + (s1 - s0) * k, o1)] : [b.frame.at(s0, o0 + (o1 - o0) * k), b.frame.at(s1, o0 + (o1 - o0) * k)]; })));
