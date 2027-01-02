// The gates themselves, in the openings of the campus wall: two pillars, and leaves of iron bars that stand open to the outside, so
// that cabs and people can pass. At the gates for vehicles a raised barrier stands beside them. How they look is an estimate.
import { BoxGeometry, CylinderGeometry, SphereGeometry } from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { posts } from "./landscape";
import { levelAt } from "./levels";
import { mouthOf } from "./mouths";
import { edge, isIn } from "./places";
import { approaches } from "./railways";

const parts = new Map();
const add = (colour, geometry) => { const g = geometry.index ? geometry.toNonIndexed() : geometry; g.deleteAttribute("uv"); if (!parts.has(colour)) parts.set(colour, []); parts.get(colour).push(g); };
const box = (size, at) => new BoxGeometry(...size).translate(...at);
const HIGH = 2.7, PILLAR = 3.5; // metres

// One leaf along x from its hinge: a frame, upright bars with points, and a plate below
function leaf(long) {
  const bars = Math.round(long / 0.3);
  return [
    ...[0.12, 0.85, HIGH - 0.3].map((y) => box([long, 0.1, 0.07], [long / 2, y, 0])), ...[0.05, long - 0.05].map((x) => box([0.1, HIGH, 0.09], [x, HIGH / 2, 0])),
    ...Array.from({ length: bars - 1 }, (_, i) => box([0.05, HIGH, 0.05], [((i + 1) * long) / bars, HIGH / 2 + 0.08, 0])), box([long - 0.1, 0.66, 0.035], [long / 2, 0.48, 0]),
  ];
}
for (const { line, isWalk } of approaches) {
  const { at, n } = mouthOf(line), out = [[n[1], -n[0]], [-n[1], n[0]]].find(([x, y]) => !isIn([at[0] + x * 1.5, at[1] + y * 1.5], edge.ring));
  const side = (p) => (p[0] - at[0]) * n[0] + (p[1] - at[1]) * n[1], near = posts.filter((p) => Math.hypot(p[0] - at[0], p[1] - at[1]) < 11);
  const ends = [1, -1].map((w) => near.filter((p) => side(p) * w > 0.5).sort((p, q) => Math.abs(side(p)) - Math.abs(side(q)))[0]).filter(Boolean);
  const gap = ends.length === 2 ? Math.hypot(ends[0][0] - ends[1][0], ends[0][1] - ends[1][1]) : 7;
  for (const p of ends) {
    const w = Math.sign(side(p)), low = levelAt(p), stand = (colour, g, turn = 0, [x, y] = p) => add(colour, g.rotateY(turn).translate(x, low, -y)), turn = Math.atan2(n[1], n[0]);
    stand("sandstone", box([1.15, PILLAR + 0.5, 1.15], [0, PILLAR / 2 - 0.25, 0]), turn);
    stand("trim", box([1.45, 0.22, 1.45], [0, PILLAR + 0.1, 0]), turn); stand("trim", box([1.25, 0.14, 1.25], [0, 0.9, 0]), turn);
    stand("lamp", new SphereGeometry(0.3, 14, 10).translate(0, PILLAR + 0.5, 0));
    // A little further open than straight out
    const way = [out[0] + n[0] * w * 0.22, out[1] + n[1] * w * 0.22], hinge = [p[0] + out[0] * 0.6, p[1] + out[1] * 0.6];
    for (const g of leaf(Math.min(3.6, gap / 2 - 0.3))) stand("tank", g.translate(0, 0.52, 0), Math.atan2(way[1], way[0]), hinge);
    if (isWalk || w < 0) continue;
    const foot = [p[0] + n[0] * 1.3 + out[0] * 1.5, p[1] + n[1] * 1.3 + out[1] * 1.5];
    stand("accent", box([0.42, 1.25, 0.42], [0, 1, 0]), turn, foot);
    for (let i = 0; i < 8; i += 1) stand(i % 2 ? "coral" : "trim", new CylinderGeometry(0.07, 0.07, 0.62, 8).translate(0, 1.7 + i * 0.62, 0).rotateZ(0.1), turn, foot);
  }
}
export const gateParts = [...parts].map(([colour, list]) => ({ colour, geometry: mergeGeometries(list) }));
