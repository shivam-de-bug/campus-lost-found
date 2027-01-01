// How high the surface lies that one stands on: the ground with the road, path or court on top of it
import { levelAt } from "./levels";
import { lots } from "./parking";
import { PIT, isOnStairs, onStairs, stairSpot, stairs } from "./sports";
import { isIn, paths, places, toEdge, widthOf } from "./places";

const ways = paths.filter((p) => !p.outside).map((p) => ({ line: p.line, half: widthOf(p) / 2, top: p.kind === "road" ? 0.52 : 0.57,
  box: [Math.min(...p.line.map((q) => q[0])), Math.max(...p.line.map((q) => q[0])), Math.min(...p.line.map((q) => q[1])), Math.max(...p.line.map((q) => q[1]))] }));
const KERB = 0.7;
const isNear = ({ box, half }, p, more) => p[0] > box[0] - half - more && p[0] < box[1] + half + more && p[1] > box[2] - half - more && p[1] < box[3] + half + more;
const paved = places.filter((p) => ["court", "sand", "paved"].includes(p.kind));

// The stairs to the football ground begin level with the road
export const stairTop = levelAt(onStairs(0, 0)) + 0.5;
function stairAt(p) {
  const [out, w] = stairSpot(p), k = Math.min(1, Math.max(0, (out - stairs.first) / (stairs.end - stairs.first)));
  return Math.abs(w) < stairs.half ? stairTop - k * (stairTop - PIT - 0.1) : null;
}
export const isByWay = (p, more) => ways.some((w) => isNear(w, p, more) && toEdge(p, w.line) < w.half + more);
export function surfaceAt(p) {
  const step = isOnStairs(p) ? stairAt(p) : null;
  if (step !== null) return step;
  let top = 0;
  for (const w of ways) if (isNear(w, p, KERB)) { const far = toEdge(p, w.line) - w.half; if (far < 0) top = Math.max(top, w.top); else if (far < KERB) top = Math.max(top, 0.32); }
  if (!top) top = lots.some((l) => isIn(p, l)) ? 0.14 : paved.some((q) => isIn(p, q.ring)) ? 0.22 : 0.1;
  return levelAt(p) + top;
}
