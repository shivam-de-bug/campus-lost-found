// The wall of rocks in cement, the stairs and the fence of the sports plot as solid shapes
import { BufferGeometry, CylinderGeometry, Float32BufferAttribute, IcosahedronGeometry, Matrix4, Quaternion, Vector3 } from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { levelAt } from "./levels";
import { prism } from "./solids";
import { PIT, WALL, beside, fence, gate, grass, onStairs, plot, stairs, wallEnds, wallParts } from "./sports";
import { stairTop } from "./surface";

const mix = (a, b, k) => [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k], apart = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const at = ([x, y], high) => new Vector3(x, high, -y);
const parts = new Map();
const add = (colour, geometry) => {
  const g = geometry.index ? geometry.toNonIndexed() : geometry;
  g.deleteAttribute("uv");
  parts.set(colour, [...(parts.get(colour) || []), g]);
};
const quads = (colour, list) => {
  if (!list.length) return;
  const g = new BufferGeometry();
  g.setAttribute("position", new Float32BufferAttribute(list.flatMap(([a, b, c, d]) => [a, b, c, a, c, d].flatMap((v) => v.toArray())), 3));
  g.computeVertexNormals();
  add(colour, g);
};
let seed = 11;
const random = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; }; // the same every time

// The wall leans back against the ground: cement with rocks pressed into it, and a flat top of concrete
const COPING = 0.35, ROCK = 0.95, TONES = ["boulder", "boulder", "stone", "rock"];
const lines = Object.fromEntries(["back", "rail", "front", "foot"].map((name) => [name, beside(WALL[name])])), verge = beside(0.9);
const wallHigh = (p) => levelAt(p) + 0.62; // a little over the road
const LOW = PIT - 0.4;
for (const part of wallParts) {
  const topOf = (p) => wallHigh(p) + (part[0] ? 0 : 0.3); // the lawn at the sign rises behind it
  const ends = (line) => wallEnds(line, part), [back, front, foot, road] = [lines.back, lines.front, lines.foot, verge].map(ends);
  const long = apart(...front), n = Math.max(1, Math.round(long)), cuts = Array.from({ length: n + 1 }, (_, i) => i / n);
  const rows = cuts.map((k) => { const high = topOf(mix(...road, k)); return { high, back: mix(...back, k), front: mix(...front, k), foot: mix(...foot, k) }; });
  const over = (r, k) => mix(r.back, r.front, k), face = [], top = [];
  for (let i = 1; i < rows.length; i += 1) {
    const [a, b] = [rows[i - 1], rows[i]], [h, j] = [a.high - COPING, b.high - COPING];
    face.push([at(a.front, h), at(a.foot, LOW), at(b.foot, LOW), at(b.front, j)], [at(a.back, h), at(b.back, j), at(b.back, j - 2), at(a.back, h - 2)].reverse());
    const c = (r, k, high) => at(over(r, k), high);
    top.push([c(a, -0.12, a.high), c(a, 1.2, a.high), c(b, 1.2, b.high), c(b, -0.12, b.high)], [c(a, 1.2, a.high), c(a, 1.2, h), c(b, 1.2, j), c(b, 1.2, b.high)], [c(b, -0.12, b.high), c(b, -0.12, j), c(a, -0.12, h), c(a, -0.12, a.high)], [c(a, 1.2, h), c(a, -0.12, h), c(b, -0.12, j), c(b, 1.2, j)]);
  }
  const end = (r, flip) => { const q = [[at(r.back, r.high - COPING), at(r.back, LOW), at(r.foot, LOW), at(r.front, r.high - COPING)], [at(over(r, -0.12), r.high), at(over(r, -0.12), r.high - COPING), at(over(r, 1.2), r.high - COPING), at(over(r, 1.2), r.high)]]; return flip ? q.map((v) => [...v].reverse()) : q; };
  const [first, last] = [end(rows[0], false), end(rows.at(-1), true)];
  quads("concrete", [...face, first[0], last[0]]);
  quads("step", [...top, first[1], last[1]]);

  // Rocks in rows, each row moved by half a rock, of uneven size
  const sets = new Map(), out = new Vector3(), side = at(front[1], 0).sub(at(front[0], 0)).normalize();
  for (let s = 0; s < n; s += 1) {
    const r = rows[s], tall = Math.hypot(r.high - COPING - LOW, apart(r.front, r.foot)), count = Math.max(1, Math.round(tall / (ROCK * 0.78)));
    for (let m = 0; m < count; m += 1) {
      const k = Math.min(0.99, (s + 0.5 + (m % 2 ? 0.5 : 0) + (random() - 0.5) * 0.25) / n), up = (m + 0.5 + (random() - 0.5) * 0.2) / count;
      const high = topOf(mix(...road, k)) - COPING, p = mix(mix(...foot, k), mix(...front, k), up), y = LOW + (high - LOW) * up;
      if (y < levelAt(mix(...foot, k)) - 0.4) continue; // below the ground
      const slope = at(mix(...front, k), high).sub(at(mix(...foot, k), LOW)).normalize();
      out.crossVectors(slope, side).normalize(); if (out.y < 0) out.negate();
      const g = new IcosahedronGeometry(1, 0), wide = ROCK * (0.5 + random() * 0.14), tallness = ROCK * (0.38 + random() * 0.12);
      g.rotateZ(random() * 6.28).scale(wide, tallness, 0.2 + random() * 0.14);
      g.applyMatrix4(new Matrix4().makeBasis(side, slope, out)).translate(p[0], y, -p[1]);
      const tone = TONES[Math.floor(random() * TONES.length)];
      g.deleteAttribute("uv"); g.computeVertexNormals();
      sets.set(tone, [...(sets.get(tone) || []), g]);
    }
  }
  for (const [tone, list] of sets) add(tone, mergeGeometries(list));
}

// Concrete stairs with a low wall and a rail on both sides
const bar = (colour, a, b, r) => {
  const way = b.clone().sub(a), long = way.length();
  add(colour, new CylinderGeometry(r, r, long, 6).applyQuaternion(new Quaternion().setFromUnitVectors(new Vector3(0, 1, 0), way.normalize())).translate((a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2));
};
const plate = (from, to, w0, w1) => [onStairs(from, w0), onStairs(to, w0), onStairs(to, w1), onStairs(from, w1)];
const { half, first, tread, steps, from, end } = stairs, rise = (stairTop - PIT - 0.1) / steps, out = half + 0.4;
add("step", prism(plate(from, first, -half, half), PIT - 0.4, stairTop));
for (let i = 0; i < steps; i += 1) add("step", prism(plate(first + i * tread, first + (i + 1) * tread, -half, half), PIT - 0.4, stairTop - (i + 1) * rise));
for (const s of [-1, 1]) {
  const [w0, w1] = [s * half, s * out].sort((a, b) => a - b), high = (d) => stairTop + 0.35 - Math.max(0, d - first) * ((stairTop - PIT - 0.1) / (end - first));
  const p = (d, w, h) => at(onStairs(d, w), h), [a, b] = [3.5, end];
  for (const [d, e] of [[a, first], [first, b]]) {
    const box = [p(d, w0, high(d)), p(e, w0, high(e)), p(e, w1, high(e)), p(d, w1, high(d))], low = [p(d, w0, LOW), p(e, w0, LOW), p(e, w1, LOW), p(d, w1, LOW)];
    quads("concrete", [[...box], ...[0, 1, 2, 3].map((i) => [low[i], low[(i + 1) % 4], box[(i + 1) % 4], box[i]])]);
  }
  const posts = [a + 0.1, first, first + (end - first) / 3, first + ((end - first) * 2) / 3, b - 0.1], w = (w0 + w1) / 2;
  posts.forEach((d, i) => { bar("frame", p(d, w, high(d)), p(d, w, high(d) + 0.95), 0.05); if (i) for (const h of [0.5, 0.95]) bar("frame", p(posts[i - 1], w, high(posts[i - 1]) + h), p(d, w, high(d) + h), 0.05); });
}

// The fence: posts with a rail at the top, and wire between them
const wire = [], panes = [];
function panel(a, b, lowA, lowB, highA, highB) {
  const c = [at(a, lowA), at(b, lowB), at(b, highB), at(a, highA)], across = Math.max(1, Math.round(apart(a, b) / 0.5)), up = 6;
  panes.push(c[0], c[1], c[2], c[0], c[2], c[3]);
  for (let i = 1; i < across; i += 1) wire.push(c[0].clone().lerp(c[1], i / across), c[3].clone().lerp(c[2], i / across));
  for (let i = 1; i < up; i += 1) wire.push(c[0].clone().lerp(c[3], i / up), c[1].clone().lerp(c[2], i / up));
  bar("rail", c[3], c[2], 0.06); bar("rail", c[0], c[3], 0.08); bar("rail", c[1], c[2], 0.08);
}
function run(line, lowAt) {
  line.slice(1).forEach((b, i) => {
    const a = line[i], n = Math.max(1, Math.round(apart(a, b) / 3));
    for (let k = 0; k < n; k += 1) { const [p, q] = [mix(a, b, k / n), mix(a, b, (k + 1) / n)], [l, m] = [lowAt(p), lowAt(q)]; panel(p, q, l, m, l + fence.high, m + fence.high); }
  });
}
// The top of the wall beside a point of the fence on it
const wallTop = (() => {
  const { rail } = lines;
  return (p) => {
    let best = null, far = Infinity;
    for (let i = 1; i < rail.length; i += 1) {
      const [a, b] = [rail[i - 1], rail[i]], x = b[0] - a[0], y = b[1] - a[1], k = Math.min(1, Math.max(0, ((p[0] - a[0]) * x + (p[1] - a[1]) * y) / (x * x + y * y))), d = apart(p, mix(a, b, k));
      if (d < far) { far = d; best = mix(verge[i - 1], verge[i], k); }
    }
    return wallHigh(best) - 0.02;
  };
})();
const ground = () => PIT + 0.1;
run(fence.onWall, wallTop);
for (const line of fence.onGround) run(line, ground);
for (const [p, q] of [[fence.onGround[0][0], fence.onWall[0]], [fence.onGround[1].at(-1), fence.onWall.at(-1)]]) panel(p, q, ground(), wallTop(q), ground() + fence.high, wallTop(q) + fence.high);
// The entry: higher posts with a beam, and two wings that stand open towards the football ground
{
  const [a, b] = gate, long = apart(a, b), t = [(b[0] - a[0]) / long, (b[1] - a[1]) / long], n = [t[1], -t[0]], away = n[0] * (78.9 - a[0]) + n[1] * (136.5 - a[1]) > 0 ? 1 : -1, high = ground() + fence.high;
  for (const p of gate) bar("rail", at(p, ground()), at(p, high + 0.5), 0.14);
  bar("rail", at(a, high + 0.5), at(b, high + 0.5), 0.12);
  for (const [p, s] of [[a, -1], [b, 1]]) panel(p, [p[0] + (n[0] * away + t[0] * 0.35 * s) * 2.2, p[1] + (n[1] * away + t[1] * 0.35 * s) * 2.2], ground(), ground(), high - 0.6, high - 0.6);
}
export const fenceWire = new BufferGeometry().setFromPoints(wire), fencePanes = new BufferGeometry().setFromPoints(panes);
export const sportsParts = [...parts].map(([colour, list]) => ({ colour, geometry: mergeGeometries(list) }));

// Where the floodlights reach: the whole plot evenly, and fading over the slope of grass beside it
export const lit = { at: [], shine: [] };
const shineOn = (points, strength) => { lit.at.push(...points); lit.shine.push(...strength.flatMap((v) => [v, v, v])); };
export const litRing = [...lines.foot, ...plot.slice(lines.foot.length, -1)], litHigh = PIT + 0.34;
{
  const FADE = [0, 2, 4, 6.5, 9], STRONG = [1, 0.72, 0.4, 0.12, 0], n = (a, b) => { const l = apart(a, b); return [(b[1] - a[1]) / l, -(b[0] - a[0]) / l]; };
  const outward = grass.map((p, i) => { const both = [grass[i - 1] && n(grass[i - 1], p), grass[i + 1] && n(p, grass[i + 1])].filter(Boolean), v = both.reduce((s, q) => [s[0] + q[0], s[1] + q[1]], [0, 0]), l = Math.hypot(...v), turn = (v[0] * both[0][0] + v[1] * both[0][1]) / l; return [v[0] / l / Math.max(0.5, turn), v[1] / l / Math.max(0.5, turn)]; });
  const total = grass.slice(1).reduce((s, b, i) => s + apart(grass[i], b), 0);
  let gone = 0;
  grass.slice(1).forEach((b, i) => {
    const a = grass[i], long = apart(a, b), count = Math.ceil(long / 1.5);
    const spot = (k, f) => { const p = mix(a, b, k), o = mix(outward[i], outward[i + 1], k), q = [p[0] + o[0] * FADE[f], p[1] + o[1] * FADE[f]]; return at(q, Math.max(litHigh, levelAt(q) + 0.34)); };
    const much = (k, f) => { const s = gone + long * k; return STRONG[f] * (f ? Math.min(1, s / 6, (total - s) / 6) : 1); };
    for (let c = 0; c < count; c += 1) for (let f = 1; f < FADE.length; f += 1) {
      const [k, m] = [c / count, (c + 1) / count];
      shineOn([spot(k, f - 1), spot(k, f), spot(m, f), spot(k, f - 1), spot(m, f), spot(m, f - 1)], [much(k, f - 1), much(k, f), much(m, f), much(k, f - 1), much(m, f), much(m, f - 1)]);
    }
    gone += long;
  });
}
