import { edge, isIn } from "./places";
import { closestOn, pointOn } from "./railways";

// Where a road or footpath to the metro leaves the campus it is as wide as the opening and runs along the edge of the land, so that no gap is left
// between the two: the middle of the opening, and the way along the edge with the land on its right.
export const EASE = 9; // metres, over which the way turns from the edge into its own direction
export function mouthOf(line) {
  const i = line.findIndex((p, n) => n > 0 && !isIn(p, edge.ring)), a = line[i - 1], b = line[i];
  let low = 0, high = 1;
  const at = (k) => [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k];
  if (isIn(a, edge.ring)) for (let n = 0; n < 20; n += 1) { const k = (low + high) / 2; if (isIn(at(k), edge.ring)) low = k; else high = k; }
  const middle = at(low), ring = edge.ring, marks = [0];
  ring.slice(1).forEach((q, n) => marks.push(marks[n] + Math.hypot(q[0] - ring[n][0], q[1] - ring[n][1])));
  const track = { line: ring, marks }, here = closestOn(track, middle), all = marks.at(-1), on = (s) => pointOn(track, (s + all) % all), [p, q] = [on(here - 3), on(here + 3)], long = Math.hypot(q[0] - p[0], q[1] - p[1]);
  const along = [(q[0] - p[0]) / long, (q[1] - p[1]) / long], ahead = line.find((o, n) => n >= i && Math.hypot(o[0] - middle[0], o[1] - middle[1]) > EASE), isLeft = along[0] * -(ahead[1] - middle[1]) + along[1] * (ahead[0] - middle[0]) > 0;
  return { at: middle, n: isLeft ? along : [-along[0], -along[1]], rest: line.slice(i).filter((o) => Math.hypot(o[0] - middle[0], o[1] - middle[1]) > EASE * 0.7) };
}
