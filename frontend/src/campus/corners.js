// Round inner corners where roads and footpaths meet, as at real kerbs: for each pair of neighbouring ways at a crossing the
// piece of ground between them, out to an arc.
import { paths, widthOf } from "./places";

const WIDEST = 5, DEEPEST = 1.7; // metres: the radius, and how far it may reach into the green, where hedges begin
const keyOf = (p) => p.map((v) => v.toFixed(2)).join();
const crossings = new Map();
for (const path of paths) path.line.forEach((at, i) => {
  const key = keyOf(at);
  if (!crossings.has(key)) crossings.set(key, { at, arms: [] });
  for (const n of [i - 1, i + 1]) {
    const to = path.line[n];
    if (!to) continue;
    let long = 0, last = at; // as far as the way goes on nearly straight
    const way = Math.atan2(to[1] - at[1], to[0] - at[0]);
    for (let k = n; path.line[k]; k += n - i) { const p = path.line[k]; if (k !== n && Math.abs(Math.sin(Math.atan2(p[1] - last[1], p[0] - last[0]) - way)) > 0.12) break; long += Math.hypot(p[0] - last[0], p[1] - last[1]); last = p; }
    if (long > 0.5) crossings.get(key).arms.push({ path, way, long, half: widthOf(path) / 2 });
  }
});
// The pieces as rings. `more` is how much wider than the way itself, for its edge
function filled(more) {
  const out = [];
  for (const { at, arms } of crossings.values()) {
    if (arms.length < 3) continue;
    const round = [...arms].sort((a, b) => a.way - b.way);
    round.forEach((a, i) => {
      const b = round[(i + 1) % round.length], wide = (b.way - a.way + Math.PI * 2) % (Math.PI * 2), half = wide / 2;
      if (wide < 0.35 || wide > 2.75) return;
      const isFoot = a.path.kind === "footpath" || b.path.kind === "footpath", r0 = Math.min(isFoot ? 2.2 : WIDEST, DEEPEST / (1 / Math.sin(half) - 1)), r = Math.max(0.2, r0 - more);
      const ha = a.half + more, hb = b.half + more, u = [Math.cos(a.way), Math.sin(a.way)], sin = Math.sin(wide), cos = Math.cos(wide);
      const sa = (hb + ha * cos) / sin, sb = (ha + hb * cos) / sin, t = r / Math.tan(half); // where the two edges cross, and from there to the arc
      if (sa + t > a.long || sb + t > b.long) return;
      const from = (s, d, side, h) => [at[0] + d[0] * s - side * d[1] * h, at[1] + d[1] * s + side * d[0] * h];
      const corner = from(sa, u, 1, ha), middle = from(sa + t, u, 1, ha + r), begin = a.way - Math.PI / 2, steps = 8, turn = Math.PI - wide;
      out.push({ isFoot, ring: [corner, ...Array.from({ length: steps + 1 }, (_, k) => { const w = begin - (turn * k) / steps; return [middle[0] + Math.cos(w) * r, middle[1] + Math.sin(w) * r]; })] });
    });
  }
  return out;
}
export const corners = filled(0), cornerEdges = filled(0.7);
