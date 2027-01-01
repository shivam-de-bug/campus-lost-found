// The walls that hold the hostel ground and the stairs through them, as solid shapes
import { BufferGeometry, CylinderGeometry, Float32BufferAttribute, IcosahedronGeometry, Matrix4, Quaternion, Vector3 } from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { banks, shift, wallSides } from "./banks";
import { HIGH, levelAt } from "./levels";
import { prism } from "./solids";
import { bankHeights } from "./surface";

const mix = (a, b, k) => [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k], apart = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const at = ([x, y], high) => new Vector3(x, high, -y);
const parts = new Map();
const add = (colour, geometry) => {
  const g = geometry.index ? geometry.toNonIndexed() : geometry;
  g.deleteAttribute("uv");
  parts.set(colour, [...(parts.get(colour) || []), g]);
};
const quads = (colour, list) => {
  const g = new BufferGeometry();
  g.setAttribute("position", new Float32BufferAttribute(list.flatMap(([a, b, c, d]) => [a, b, c, a, c, d].flatMap((v) => v.toArray())), 3));
  g.computeVertexNormals();
  add(colour, g);
};
const bar = (a, b, r) => {
  const way = b.clone().sub(a), long = way.length();
  add("frame", new CylinderGeometry(r, r, long, 6).applyQuaternion(new Quaternion().setFromUnitVectors(new Vector3(0, 1, 0), way.normalize())).translate((a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2));
};
// A rail between two points, with posts
function rail(a, b, highA, highB) {
  const n = Math.max(1, Math.round(apart(a, b) / 2)), p = (k, up) => at(mix(a, b, k), highA + (highB - highA) * k + up);
  for (let i = 0; i <= n; i += 1) bar(p(i / n, -0.05), p(i / n, 0.95), 0.045);
  for (const up of [0.5, 0.95]) bar(p(0, up), p(1, up), 0.045);
}
let seed = 23;
const random = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; }; // the same every time

const COPING = 0.35, TOP = HIGH + 0.45, ROCK = 0.95, TONES = ["boulder", "boulder", "stone", "rock"];
for (const bank of banks) {
  const front = shift(bank.face, -0.08), behind = shift(bank.face, 0.75), { lean, upright, face } = bank;
  const isLeaning = (i) => i >= 0 && i < face.length - 1 && !upright.includes(i), bent = shift(face, -lean);
  for (const { from, to, isUpright, side } of wallSides(bank)) {
    const share = (p) => apart(face[side], p) / apart(face[side], face[side + 1]), on = (line, p) => mix(line[side], line[side + 1], share(p));
    // The foot of a leaning wall goes round a corner only together with its neighbour
    const own = shift([face[side], face[side + 1]], -lean), foot = [isLeaning(side - 1) ? bent[side] : own[0], isLeaning(side + 1) ? bent[side + 1] : own[1]];
    const feet = isUpright ? [from, to] : foot, lowAt = (p) => Math.min(levelAt(p), levelAt(mix(from, to, 0.5)) + 3, HIGH) - 0.5;
    const ground = Math.min(...[0, 0.5, 1].map((k) => lowAt(shift([mix(...feet, k), mix(...feet, k + 0.01)], -0.4)[0]))), h = TOP - COPING;
    quads("concrete", [[at(from, h), at(to, h), at(feet[1], ground), at(feet[0], ground)], ...[[from, feet[0], 0], [to, feet[1], 1]].map(([p, q]) => { const b = on(behind, p); return [at(p, h), at(q, ground), at(b, ground), at(b, h)]; })]);
    const [a, b, c, d] = [on(front, from), on(front, to), on(behind, to), on(behind, from)], ring = [a, b, c, d];
    quads("step", [ring.map((p) => at(p, TOP)), ...ring.map((p, i) => { const q = ring[(i + 1) % 4]; return [at(p, TOP), at(q, TOP), at(q, h - 0.3), at(p, h - 0.3)]; })]);
    rail(mix(a, d, 0.5), mix(b, c, 0.5), TOP, TOP);
    if (isUpright) continue;
    // Rocks in rows, each row moved by half a rock, of uneven size
    const wide = Math.max(1, Math.round(apart(from, to))), across = at(to, 0).sub(at(from, 0)).normalize(), slope = at(from, h).sub(at(own[0], ground)).normalize(), out = new Vector3().crossVectors(slope, across).normalize(), rows = Math.round((h - ground) / (ROCK * 0.78));
    if (out.y < 0) out.negate();
    for (let s = 0; s < wide; s += 1) for (let m = 0; m < rows; m += 1) {
      const k = Math.min(0.985, (s + 0.5 + (m % 2 ? 0.5 : 0) + (random() - 0.5) * 0.25) / wide), up = (m + 0.5 + (random() - 0.5) * 0.2) / rows, p = mix(mix(...feet, k), mix(from, to, k), up);
      const g = new IcosahedronGeometry(1, 0).rotateZ(random() * 6.28).scale(ROCK * (0.5 + random() * 0.14), ROCK * (0.38 + random() * 0.12), 0.18 + random() * 0.12);
      g.applyMatrix4(new Matrix4().makeBasis(across, slope, out)).translate(p[0], ground + (h - ground) * up, -p[1]).computeVertexNormals();
      add(TONES[Math.floor(random() * TONES.length)], g);
    }
  }

  // The stairs: solid down to the ground, with a low wall and a rail at their open sides
  const heights = bankHeights(bank), rise = (f) => (f === 2 ? heights[2] : heights[0] + (heights[1] - heights[0]) * f), under = heights[0] - 1.2, ringOf = (s0, s1, o0, o1) => [[s0, o0], [s1, o0], [s1, o1], [s0, o1]].map((p) => bank.frame.at(...p));
  for (const [s0, s1, o0, o1, way, f0, f1] of bank.parts) {
    const [h0, h1] = [rise(f0), rise(f1)], n = Math.max(1, Math.round(Math.abs(h1 - h0) / 0.167));
    for (let i = 0; i < n; i += 1) {
      const [k, j] = [i / n, (i + 1) / n], high = h0 === h1 ? h0 : h0 + (h1 - h0) * (h1 > h0 ? j : k);
      add("step", prism(way === "s" ? ringOf(s0 + (s1 - s0) * k, s0 + (s1 - s0) * j, o0, o1) : ringOf(s0, s1, o0 + (o1 - o0) * k, o0 + (o1 - o0) * j), under, high));
    }
  }
  for (const [p, q, f0, f1] of bank.sides) {
    const [a, b] = [bank.frame.at(...p), bank.frame.at(...q)], [h0, h1] = [rise(f0) + 0.35, rise(f1) + 0.35], [c, d] = shift([a, b], 0.13), [e, f] = shift([a, b], -0.13);
    const over = [at(c, h0), at(d, h1), at(f, h1), at(e, h0)], low = [c, d, f, e].map((v) => at(v, under));
    quads("concrete", [over, ...over.map((v, i) => [low[i], low[(i + 1) % 4], over[(i + 1) % 4], v])]);
    rail(a, b, h0, h1);
  }
}
export const bankParts = [...parts].map(([colour, list]) => ({ colour, geometry: mergeGeometries(list) }));
