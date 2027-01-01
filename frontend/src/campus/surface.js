// How high the surface lies that one stands on: the ground with the road, path or court on top of it
import { levelAt } from "./levels";
import { lots } from "./parking";
import { isIn, paths, places, toEdge, widthOf } from "./places";

const ways = paths.filter((p) => !p.outside).map((p) => ({ line: p.line, half: widthOf(p) / 2, top: p.kind === "road" ? 0.52 : 0.57,
  box: [Math.min(...p.line.map((q) => q[0])), Math.max(...p.line.map((q) => q[0])), Math.min(...p.line.map((q) => q[1])), Math.max(...p.line.map((q) => q[1]))] }));
const KERB = 0.7;
const isNear = ({ box, half }, p, more) => p[0] > box[0] - half - more && p[0] < box[1] + half + more && p[1] > box[2] - half - more && p[1] < box[3] + half + more;
const paved = places.filter((p) => ["court", "sand", "paved"].includes(p.kind));

export const isByWay = (p, more) => ways.some((w) => isNear(w, p, more) && toEdge(p, w.line) < w.half + more);
export function surfaceAt(p) {
  let top = 0;
  for (const w of ways) if (isNear(w, p, KERB)) { const far = toEdge(p, w.line) - w.half; if (far < 0) top = Math.max(top, w.top); else if (far < KERB) top = Math.max(top, 0.32); }
  if (!top) top = lots.some((l) => isIn(p, l)) ? 0.14 : paved.some((q) => isIn(p, q.ring)) ? 0.22 : 0.1;
  return levelAt(p) + top;
}
