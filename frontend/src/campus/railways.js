// The railway and the metro beside the campus, in metres. Their lines are OpenStreetMap's; heights, and how the station looks, are estimates.
import data from "./railways.geo.json";
import { levelAt } from "./levels";
import { edge, isIn, toEdge, toMetres } from "./places";

export const FADES = { rail: [500, 640], metro: [890, 1000] }; // metres from the middle of the campus, where they fade away
export const trackOf = (points) => {
  const marks = [0];
  points.slice(1).forEach((p, i) => marks.push(marks[i] + Math.hypot(p[0] - points[i][0], p[1] - points[i][1])));
  return { line: points, marks, long: marks.at(-1) };
};
export const tracks = data.features.filter((f) => f.properties.kind in FADES).map((f) => ({ id: f.id, kind: f.properties.kind, ...trackOf(f.geometry.coordinates.map(toMetres)) }));
export const railway = tracks.filter((t) => t.kind === "rail"), metro = tracks.filter((t) => t.kind === "metro");

// A line with round corners
function rounded(line, reach) {
  return line.flatMap((p, i) => {
    const a = line[i - 1], b = line[i + 1];
    if (!a || !b) return [p];
    const before = Math.hypot(p[0] - a[0], p[1] - a[1]), after = Math.hypot(b[0] - p[0], b[1] - p[1]), turn = Math.abs(Math.atan2((p[0] - a[0]) * (b[1] - p[1]) - (p[1] - a[1]) * (b[0] - p[0]), (p[0] - a[0]) * (b[0] - p[0]) + (p[1] - a[1]) * (b[1] - p[1])));
    if (turn < 0.06) return [p];
    const u = Math.min(reach, before * 0.49), v = Math.min(reach, after * 0.49), from = [0, 1].map((n) => p[n] + ((a[n] - p[n]) * u) / before), to = [0, 1].map((n) => p[n] + ((b[n] - p[n]) * v) / after), steps = Math.max(2, Math.ceil(turn / 0.2));
    return Array.from({ length: steps + 1 }, (_, k) => { const w = k / steps; return [0, 1].map((n) => (1 - w) ** 2 * from[n] + 2 * w * (1 - w) * p[n] + w * w * to[n]); });
  });
}
// The roads from the gates to Govind Puri, the footpath to Harkesh Nagar Okhla, and the line that the cabs take from Gate 1
const lineOf = (f) => rounded(f.geometry.coordinates.map(toMetres), f.properties.kind === "walk" ? 6 : 14);
export const approaches = data.features.filter((f) => f.properties.kind === "road" || f.properties.kind === "walk").map((f) => ({ id: f.id, isWalk: f.properties.kind === "walk", wide: f.properties.kind === "walk" ? 2.4 : 5.6, line: lineOf(f) }));
export const cabLine = lineOf(data.features.find((f) => f.properties.kind === "drive"));
export const footpath = approaches.find((a) => a.isWalk).line;
// How high they lie: as the campus at the gates, and then down to the ground outside
export function approachHigh(p) {
  const k = Math.min(1, toEdge(p, edge.ring) / 70), out = isIn(p, edge.ring) ? 0 : k * k * (3 - 2 * k);
  return (levelAt(p) + 0.5) * (1 - out) + 0.05 * out;
}

// The point so far along a track, and which way it goes there. Before and behind its ends it goes straight on.
export function pointOn({ line, marks }, s) {
  let i = 1;
  while (i < marks.length - 1 && marks[i] < s) i += 1;
  const [a, b] = [line[i - 1], line[i]], k = (s - marks[i - 1]) / (marks[i] - marks[i - 1]);
  return [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, Math.atan2(b[1] - a[1], b[0] - a[0])];
}
// How far along a track it comes closest to a point
export function closestOn({ line, marks }, p) {
  let best = [Infinity, 0];
  for (let i = 1; i < line.length; i += 1) {
    const a = line[i - 1], long = marks[i] - marks[i - 1], t = [(line[i][0] - a[0]) / long, (line[i][1] - a[1]) / long];
    const u = Math.min(long, Math.max(0, (p[0] - a[0]) * t[0] + (p[1] - a[1]) * t[1])), far = Math.hypot(a[0] + t[0] * u - p[0], a[1] + t[1] * u - p[1]);
    if (far < best[0]) best = [far, marks[i - 1] + u];
  }
  return best[1];
}
// The line in the middle between the outer two of some tracks, and how far they are from it, every `step` metres
export function middleOf(list, step) {
  const far = ([x, y]) => Math.hypot(x, y), first = list[0], out = [];
  for (let s = 0; s <= first.long; s += step) {
    const p = pointOn(first, s);
    if (far(p) > FADES[first.kind][1] + step) continue;
    const others = list.slice(1).map((t) => pointOn(t, closestOn(t, p))), q = others.reduce((a, b) => (Math.hypot(b[0] - p[0], b[1] - p[1]) > Math.hypot(a[0] - p[0], a[1] - p[1]) ? b : a));
    out.push({ at: [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2], half: Math.hypot(q[0] - p[0], q[1] - p[1]) / 2 });
  }
  return out;
}

// The next stations to both sides of the campus. `wide` is the room for the name, in pixels.
export const stations = data.features.filter((f) => f.properties.kind === "station")
  .map((f) => ({ name: f.properties.name, at: toMetres(f.geometry.coordinates), long: 140, doors: data.features.filter((d) => d.properties.kind === "entrance" && d.properties.name === f.properties.name).map((d) => toMetres(d.geometry.coordinates)), wide: 52 + f.properties.name.length * 6.2 }));
// The map can be moved as far as the stations
const reach = (i, pick) => pick(...stations.map((s) => s.at[i]), ...edge.ring.map((p) => p[i]));
export const range = { left: reach(0, Math.min), right: reach(0, Math.max), bottom: reach(1, Math.min), top: reach(1, Math.max) };

/* Where the names of the stations go on the screen: at the station, or at the edge of the free part (`free`: left, top, right,
   bottom) with an arrow that points to it, beside the campus and not on it. `onScreen` gives the place of a point of the map,
   `others` are boxes that stay free, and without `pointsOut` only stations that can be seen have a name. */
const TALL = 26;
const meets = (a, b) => a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1];
export const boxOfTag = ({ at: [x, y] }, i) => [x - stations[i].wide / 2, y - TALL / 2, x + stations[i].wide / 2, y + TALL / 2];
export function tagSpots(onScreen, [left, top, right, bottom], others, pointsOut) {
  const taken = [...others];
  let land;
  return stations.map((s, i) => {
    const [x, y] = onScreen(s.at), l = left + s.wide / 2 + 4, r = right - s.wide / 2 - 4, t = top + TALL / 2 + 4, b = bottom - TALL / 2 - 4;
    if (r < l || b < t) return null;
    if (x >= l && x <= r && y >= t && y <= b) { taken.push(boxOfTag({ at: [x, y] }, i)); return { at: [x, y], turn: null }; }
    if (!pointsOut) return null;
    land ??= edge.ring.map((p) => onScreen(p));
    const isClear = (at) => {
      const own = boxOfTag({ at }, i), [x0, y0, x1, y1] = own;
      return !taken.some((o) => meets(own, o)) && !land.some(([u, v]) => u > x0 && u < x1 && v > y0 && v < y1)
        && ![0, 0.25, 0.5, 0.75, 1].some((u) => [0, 1].some((v) => isIn([x0 + (x1 - x0) * u, y0 + (y1 - y0) * v], land)));
    };
    // The point of the edge in that direction, or the next one that is clear
    const cx = (l + r) / 2, cy = (t + b) / 2, dx = x - cx, dy = y - cy, k = Math.min((r - l) / 2 / Math.max(Math.abs(dx), 0.01), (b - t) / 2 / Math.max(Math.abs(dy), 0.01)), best = [cx + dx * k, cy + dy * k], spots = [best];
    for (let u = l; u <= r; u += 14) spots.push([u, t], [u, b]);
    for (let v = t; v <= b; v += 14) spots.push([l, v], [r, v]);
    const far = (p) => Math.hypot(p[0] - best[0], p[1] - best[1]), at = spots.sort((p, q) => far(p) - far(q)).find(isClear);
    if (!at) return null;
    taken.push(boxOfTag({ at }, i));
    return { at, turn: Math.atan2(y - at[1], x - at[0]) };
  });
}
