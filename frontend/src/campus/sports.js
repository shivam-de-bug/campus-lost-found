// The sports plot: football, volleyball, basketball and tennis on one level below the roads around it, as the project owner
// says. A wall of rocks set in cement holds the ground at the roads, stairs go down to the football ground, and a fence runs
// around the basketball and tennis courts with an entry from the football ground. Metres, spots and sizes are estimates.
import { isIn } from "./places";

export const PIT = -1.2; // the height of the whole plot
// The wall follows these lines, with the plot on their left: the edge in front of the IIITD sign, then the middles of the roads
const LINE = [[69.8, 98.5], [96.7, 90.6], [104.4, 119.8], [123.4, 177], [125.8, 180.3], [140.1, 197.4], [156.1, 205.9], [165.8, 216.5], [142.3, 252.9], [123.3, 241.1], [95.4, 222.9], [66, 204.7]];
const HALF = [0, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 1.5, 1.5, 1.5]; // half the width of the road along each part
const OPEN = [[57.9, 188.7], [65.4, 178.5], [44.4, 107]]; // from there on a slope of grass
export const WALL = { back: 1.35, rail: 1.7, front: 2, foot: 3.4 }; // metres from the edge of the road
const BANK = { shelf: 1, slope: 5 };
export const plot = [...LINE, ...OPEN, LINE[0]], grass = [LINE.at(-1), ...OPEN, LINE[0]];

const sub = (a, b) => [a[0] - b[0], a[1] - b[1]], cross = (a, b) => a[0] * b[1] - a[1] * b[0], size = (a) => Math.hypot(a[0], a[1]);
const clamp = (v) => Math.min(1, Math.max(0, v)), ease = (k) => k * k * (3 - 2 * k);
const ways = HALF.map((half, i) => { const d = sub(LINE[i + 1], LINE[i]), long = size(d); return { a: LINE[i], t: [d[0] / long, d[1] / long], long, half }; });
const on = ({ a, t }, s, off) => [a[0] + t[0] * s - t[1] * off, a[1] + t[1] * s + t[0] * off];
// Where two lines meet, each given by a point and a direction
const meet = (p, t, q, u) => { const k = cross(sub(q, p), u) / cross(t, u); return [p[0] + t[0] * k, p[1] + t[1] * k]; };

// The line that lies `off` metres from the edge of the road, on the side of the plot
export const beside = (off) => LINE.map((_, i) => {
  const [v, w] = [ways[i - 1], ways[i]];
  if (!v) return on(w, 0, w.half + off);
  if (!w) return on(v, v.long, v.half + off);
  return meet(on(v, 0, v.half + off), v.t, on(w, 0, w.half + off), w.t);
});
// Metres from the edge of the nearest walled road
function fromRoad(p) {
  let least = Infinity;
  for (const { a, t, long, half } of ways) {
    const d = sub(p, a), s = Math.min(long, Math.max(0, d[0] * t[0] + d[1] * t[1]));
    least = Math.min(least, Math.hypot(d[0] - t[0] * s, d[1] - t[1] * s) - half);
  }
  return least;
}

// The stairs: `out` metres from the middle of the road, `w` to their side
const STAIR_WAY = 1, STAIR_AT = 13.8;
export const stairs = { half: 2.6, from: 2.6, first: 3.9, tread: 0.28, steps: 16, way: STAIR_WAY, s: STAIR_AT };
stairs.end = stairs.first + stairs.tread * stairs.steps;
export const onStairs = (out, w) => on(ways[STAIR_WAY], STAIR_AT + w, out);
export const stairSpot = (p) => { const { a, t } = ways[STAIR_WAY], d = sub(p, a); return [cross(t, d), d[0] * t[0] + d[1] * t[1] - STAIR_AT]; };
const SIDE = 0.4; // the low wall beside the steps
export const isOnStairs = (p, more = 0) => { const [out, w] = stairSpot(p); return out > stairs.from - more && out < stairs.end + more && Math.abs(w) < stairs.half + SIDE + more; };

const xs = plot.map((p) => p[0]), ys = plot.map((p) => p[1]);
const box = [Math.min(...xs) - 7, Math.min(...ys) - 7, Math.max(...xs) + 7, Math.max(...ys) + 7];
const isNear = (p) => p[0] > box[0] && p[1] > box[1] && p[0] < box[2] && p[1] < box[3];
function fromPlot(p) {
  let least = Infinity;
  for (let i = 1; i < plot.length; i += 1) {
    const a = plot[i - 1], t = sub(plot[i], a), d = sub(p, a), k = clamp((d[0] * t[0] + d[1] * t[1]) / (t[0] * t[0] + t[1] * t[1]));
    least = Math.min(least, Math.hypot(d[0] - t[0] * k, d[1] - t[1] * k));
  }
  return least;
}
// How much of the plot's own level counts at a point: 1 all of it, 0 none. `room` gives the free metres beside roads and paths.
export function depthAt(p, room) {
  if (!isNear(p)) return 0;
  if (isIn(p, plot)) {
    const k = clamp((fromRoad(p) - 1.8) / 0.4), [out, w] = stairSpot(p); // the jump lies inside the wall
    return Math.abs(w) < stairs.half + SIDE ? Math.max(k, clamp((out - 3.6) / 0.7)) : k;
  }
  const off = Math.max(0, fromPlot(p) - BANK.shelf);
  if (off >= BANK.slope) return 0;
  const free = room();
  return free <= 0 ? 0 : ease(1 - Math.min(1, off / Math.min(BANK.slope, free + off)));
}
// Nothing grows on the wall and the stairs
export const isOnWall = (p, r) => isNear(p) && ((isIn(p, plot) && fromRoad(p) < WALL.foot + 0.2 + r && fromRoad(p) > WALL.back - 0.3 - r) || isOnStairs(p, r + 0.6));

// The fence: on top of the wall around the two courts, and on the ground between them and the other two
const A = [118.7, 184], B = [111.3, 194.1], C = [95.2, 215.9];
const reach = (line, from, to) => { // where a line that goes on past `to` comes to the wall
  for (let i = 1; i < line.length; i += 1) {
    const t = sub(line[i], line[i - 1]), q = meet(from, sub(to, from), line[i - 1], t), k = ((q[0] - line[i - 1][0]) * t[0] + (q[1] - line[i - 1][1]) * t[1]) / (size(t) ** 2);
    if (k >= 0 && k <= 1 && size(sub(q, to)) < 12) return { q, i };
  }
  return null;
};
const top = beside(WALL.rail), foot = beside(WALL.foot), [start, stop] = [reach(top, B, A), reach(top, B, C)];
const mid = [(A[0] + B[0]) / 2, (A[1] + B[1]) / 2], way = sub(B, A).map((v) => v / size(sub(B, A)));
export const GATE = 5; // metres
export const gate = [-1, 1].map((s) => [mid[0] + (way[0] * GATE * s) / 2, mid[1] + (way[1] * GATE * s) / 2]);
export const fence = {
  high: 3.2,
  onWall: [start.q, ...top.slice(start.i, stop.i), stop.q],
  onGround: [[reach(foot, B, A).q, gate[0]], [gate[1], B, reach(foot, B, C).q]],
};

// Closed shapes that nobody walks through, for the game
const thick = (a, b, r) => { const d = sub(b, a), n = [(-d[1] / size(d)) * r, (d[0] / size(d)) * r]; return [[a[0] - n[0], a[1] - n[1]], [b[0] - n[0], b[1] - n[1]], [b[0] + n[0], b[1] + n[1]], [a[0] + n[0], a[1] + n[1]], [a[0] - n[0], a[1] - n[1]]]; };
// The parts of the wall, parted at the stairs: [number of the line, from, to] with `from` and `to` between 0 and 1
export const wallParts = (() => {
  const gap = (stairs.half + SIDE) / ways[STAIR_WAY].long, at = STAIR_AT / ways[STAIR_WAY].long;
  return ways.flatMap((_, i) => (i === STAIR_WAY ? [[i, 0, at - gap], [i, at + gap, 1]] : [[i, 0, 1]]));
})();
const between = (line, i, k) => [line[i][0] + (line[i + 1][0] - line[i][0]) * k, line[i][1] + (line[i + 1][1] - line[i][1]) * k];
const behind = beside(WALL.back);
// On the line of the stairs the corners of the wall do not lie square to the road, so its ends are put there
export const wallEnds = (line, [i, from, to]) => [from, to].map((k) => (i === STAIR_WAY && k > 0 && k < 1 ? meet(onStairs(0, k * ways[i].long - STAIR_AT), [-ways[i].t[1], ways[i].t[0]], line[i], sub(line[i + 1], line[i])) : between(line, i, k)));
export const wallStrips = wallParts.map((part) => { const [a, b] = wallEnds(behind, part), [d, c] = wallEnds(foot, part); return [a, b, c, d, a]; });
export const barriers = [
  ...wallStrips,
  ...fence.onGround.flatMap((line) => line.slice(1).map((b, i) => thick(line[i], b, 0.1))),
  thick(reach(foot, B, A).q, start.q, 0.1), thick(reach(foot, B, C).q, stop.q, 0.1),
  ...[-1, 1].map((s) => thick(onStairs(stairs.first, s * (stairs.half + SIDE / 2)), onStairs(stairs.end, s * (stairs.half + SIDE / 2)), SIDE / 2)),
];
// The steps, for the flat map
export const stairLines = Array.from({ length: 8 }, (_, i) => { const d = stairs.first + ((stairs.end - stairs.first) * i) / 7; return [onStairs(d, -stairs.half), onStairs(d, stairs.half)]; });
