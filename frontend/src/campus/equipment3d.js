// What stands on the courts and in the parks: goals, nets, baskets, cricket nets, swings and benches.
// The courts and parks themselves come from the shared data; the equipment has the usual sizes and is not surveyed.
import { BufferGeometry, ConeGeometry, CylinderGeometry, Float32BufferAttribute, Quaternion, TorusGeometry, Vector3 } from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { levelAt } from "./levels";
import { fieldSeats, frames, masts, nets, parks, seats } from "./landscape";
import { litHigh } from "./sports3d";
import { plot } from "./sports";
import { edge, isIn, toEdge } from "./places";

const solids = new Map(), threads = [], sheets = [];
const add = (colour, geometry) => {
  const g = geometry.index ? geometry.toNonIndexed() : geometry;
  g.deleteAttribute("uv");
  solids.set(colour, [...(solids.get(colour) || []), g]);
};
const UP = new Vector3(0, 1, 0);
// `to` turns metres along, across and up of a court or park into a point of the 3D map
const lift = (at) => { const ground = levelAt(at(0, 0)); return (u, v, h) => { const [x, y] = at(u, v); return new Vector3(x, ground + h, -y); }; };
const turned = ([x, y], degrees) => {
  const c = Math.cos((degrees * Math.PI) / 180), s = Math.sin((degrees * Math.PI) / 180);
  return lift((u, v) => [x + u * c - v * s, y + u * s + v * c]);
};

function bar(colour, a, b, r = 0.08) {
  const way = b.clone().sub(a), long = way.length();
  add(colour, new CylinderGeometry(r, r, long, 6).applyQuaternion(new Quaternion().setFromUnitVectors(UP, way.normalize())).translate((a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2));
}
// A flat board between four corners, a little thick
function board(colour, [a, b, c, d], thick = 0.08) {
  const n = b.clone().sub(a).cross(d.clone().sub(a)).normalize().multiplyScalar(thick / 2), top = [a, b, c, d].map((p) => p.clone().add(n)), low = [a, b, c, d].map((p) => p.clone().sub(n));
  const quads = [top, [...low].reverse(), ...[0, 1, 2, 3].map((i) => [low[i], low[(i + 1) % 4], top[(i + 1) % 4], top[i]])];
  const g = new BufferGeometry();
  g.setAttribute("position", new Float32BufferAttribute(quads.flatMap(([p, q, r, s]) => [p, q, r, p, r, s].flatMap((v) => v.toArray())), 3));
  g.computeVertexNormals();
  add(colour, g);
}
// Mesh of a net between four corners
function mesh([a, b, c, d], step = 0.4) {
  sheets.push(a, b, c, a, c, d);
  const across = Math.max(1, Math.round(a.distanceTo(b) / step)), up = Math.max(1, Math.round(a.distanceTo(d) / step));
  for (let i = 0; i <= across; i += 1) threads.push(a.clone().lerp(b, i / across), d.clone().lerp(c, i / across));
  for (let i = 0; i <= up; i += 1) threads.push(a.clone().lerp(d, i / up), b.clone().lerp(c, i / up));
}

// Nets across the courts
for (const { a, b, low, high } of nets) {
  const p = (q, h) => new Vector3(q[0], levelAt(q) + h, -q[1]);
  mesh([p(a, low), p(b, low), p(b, high), p(a, high)], 0.3);
  bar("trim", p(a, high), p(b, high), 0.07);
  for (const q of [a, b]) bar("frame", p(q, 0.1), p(q, high + 0.08), 0.1);
}

if (frames.football) {
  const to = lift(frames.football);
  for (const s of [1, -1]) {
    const front = [-3.66, 3.66].map((v) => [to(s * 32, v, 0.1), to(s * 32, v, 2.5)]), back = [-3.66, 3.66].map((v) => [to(s * 34.2, v, 0.1), to(s * 33.2, v, 2.5)]);
    for (const [low, high] of front) bar("trim", low, high, 0.13);
    bar("trim", front[0][1], front[1][1], 0.13);
    for (const i of [0, 1]) { bar("trim", front[i][1], back[i][1], 0.06); bar("trim", back[i][1], back[i][0], 0.06); mesh([front[i][0], back[i][0], back[i][1], front[i][1]], 0.45); }
    mesh([back[0][0], back[1][0], back[1][1], back[0][1]], 0.45);
    mesh([front[0][1], front[1][1], back[1][1], back[0][1]], 0.45);
  }
}

if (frames.basketball) {
  const to = lift(frames.basketball);
  for (const s of [1, -1]) {
    bar("frame", to(s * 14, 0, 0), to(s * 14, 0, 3.3), 0.15);
    bar("frame", to(s * 14, 0, 3.3), to(s * 12.3, 0, 3.5), 0.1);
    board("trim", [to(s * 12.2, -0.95, 2.9), to(s * 12.2, 0.95, 2.9), to(s * 12.2, 0.95, 4.1), to(s * 12.2, -0.95, 4.1)], 0.1);
    for (const side of [1, -1]) board("coral", [to(s * (12.2 + side * 0.07), -0.35, 3.15), to(s * (12.2 + side * 0.07), 0.35, 3.15), to(s * (12.2 + side * 0.07), 0.35, 3.65), to(s * (12.2 + side * 0.07), -0.35, 3.65)], 0.02);
    const hoop = to(s * 11.75, 0, 3.05);
    add("coral", new TorusGeometry(0.36, 0.055, 5, 14).rotateX(Math.PI / 2).translate(hoop.x, hoop.y, hoop.z));
    for (let i = 0; i < 10; i += 1) {
      const w = (i * Math.PI) / 5, rim = (k, r, h) => new Vector3(hoop.x + r * Math.cos(w + k), hoop.y + h - 3.05, hoop.z + r * Math.sin(w + k));
      threads.push(rim(0, 0.34, 3.05), rim(0.31, 0.22, 2.45), rim(0, 0.34, 3.05), rim(-0.31, 0.22, 2.45));
    }
  }
}

// Two practice lanes side by side, closed by nets at the sides, the end and the top
if (frames.cricket) {
  const to = (u, v, h) => { const q = frames.cricket(u, v); return new Vector3(q[0], levelAt(q) + h, -q[1]); }, [from, end, high] = [-12.5, 12.5, 3.6], sides = [-4, 0, 4], steps = [0, 1, 2, 3, 4, 5].map((i) => from + i * 5);
  for (const v of sides) {
    for (const u of steps) bar("frame", to(u, v, 0), to(u, v, high), 0.09);
    bar("frame", to(from, v, high), to(end, v, high), 0.06);
    mesh([to(from, v, 0.1), to(end, v, 0.1), to(end, v, high), to(from, v, high)], 1.25);
  }
  for (const u of steps) bar("frame", to(u, -4, high), to(u, 4, high), 0.05);
  mesh([to(end, -4, 0.1), to(end, 4, 0.1), to(end, 4, high), to(end, -4, high)], 1.25);
  mesh([to(from, -4, high), to(end, -4, high), to(end, 4, high), to(from, 4, high)], 2); // wide, so that the pitches are seen from above
  for (const v of [-2, 2]) {
    for (const k of [-0.2, 0, 0.2]) bar("accent", to(10.2, v + k, 0.1), to(10.2, v + k, 1), 0.06);
    bar("accent", to(10.2, v - 0.25, 1), to(10.2, v + 0.25, 1), 0.05);
  }
}

// Lights: a pole with lamps that look down at the court, or to all sides
function lamps(at, turn, from, across, rows) {
  const to = turned(at, turn), wide = across * 0.55;
  for (let r = 0; r < rows; r += 1) for (let i = 0; i < across; i += 1) {
    const v = (i - (across - 1) / 2) * 1.1, h = from + r * 1, face = (u) => [to(u, v - 0.45, h), to(u, v + 0.45, h), to(u - 0.35, v + 0.45, h + 0.8), to(u - 0.35, v - 0.45, h + 0.8)];
    board("frame", face(0.25), 0.3); board("lamp", face(0.48), 0.08);
  }
  for (let r = 0; r < rows; r += 1) bar("frame", to(0, -wide, from + 0.4 + r), to(0, wide, from + 0.4 + r), 0.1);
}
for (const { at, high, aim } of masts) {
  const to = turned(at, 0), tall = high > 12, thick = tall ? 0.28 : 0.14;
  bar("frame", to(0, 0, 0), to(0, 0, high + (tall ? 1.8 : 0.6)), thick);
  add("stone", new CylinderGeometry(thick * 2.2, thick * 2.4, 0.5, 8).translate(at[0], levelAt(at) + 0.25, -at[1]));
  if (aim) lamps(at, (Math.atan2(aim[1] - at[1], aim[0] - at[0]) * 180) / Math.PI, high, tall ? 4 : 2, tall ? 2 : 1);
  else for (let i = 0; i < 6; i += 1) { const w = (i * Math.PI) / 3; lamps([at[0] + 0.75 * Math.cos(w), at[1] + 0.75 * Math.sin(w)], i * 60, high, 1, 1); bar("frame", to(0, 0, high + 0.4), to(0.9 * Math.cos(w), 0.9 * Math.sin(w), high + 0.4), 0.07); }
}
// Light on the ground, worked out for every spot from the lamps themselves: strongest where a lamp points, weaker with the
// distance and beside its beam, and added up where the beams of two lamps meet. So there are bright pools and darker places between.
const lampsOn = masts.map(({ at, high, aim }) => ({ at, high, aim: aim && [aim[0] - at[0], aim[1] - at[1]], tall: high > 12 }));
function lightAt(p) {
  let sum = 0;
  for (const { at, high, aim, tall } of lampsOn) {
    const x = p[0] - at[0], y = p[1] - at[1], far2 = x * x + y * y + high * high, far = Math.sqrt(far2);
    if (far > 75) continue;
    let much = (high * high * high) / (far2 * far); // 1 right below the lamp
    if (aim) { const own = Math.hypot(aim[0], aim[1], high), along = Math.max(0, (x * aim[0] + y * aim[1] + high * high) / (far * own)); much *= along ** (tall ? 11 : 6) / (high / own) ** 3; }
    sum += much * (tall ? 0.62 : aim ? 0.5 : 0.95);
  }
  return sum;
}
const SPOT = 2, litAt = [], shine = [], litSpots = new Map();
const litSpot = (i, j) => {
  const key = i * 4096 + j;
  if (!litSpots.has(key)) {
    const p = [i * SPOT, j * SPOT], isOn = isIn(p, plot), off = isOn ? 0 : toEdge(p, plot), much = lightAt(p);
    litSpots.set(key, { off, at: new Vector3(p[0], isOn ? litHigh : Math.max(litHigh, levelAt(p) + 0.34), -p[1]), v: 1.9 * (much / (much + 1.25)) ** 1.25 * Math.max(0, 1 - off / 11) }); // the eye gets used to bright light
  }
  return litSpots.get(key);
};
{
  const xs = plot.map((p) => p[0]), ys = plot.map((p) => p[1]), low = (list) => Math.floor((Math.min(...list) - 12) / SPOT), top = (list) => Math.ceil((Math.max(...list) + 12) / SPOT);
  for (let i = low(xs); i < top(xs); i += 1) for (let j = low(ys); j < top(ys); j += 1) {
    const own = [[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]].map((q) => litSpot(...q));
    if (own.every((s) => s.off > 0) && (own.every((s) => s.off > 11) || !isIn([i * SPOT, j * SPOT], edge.ring))) continue;
    for (const n of [0, 1, 2, 0, 2, 3]) { litAt.push(own[n].at); shine.push(own[n].v, own[n].v, own[n].v); }
  }
}
export const litGround = new BufferGeometry().setFromPoints(litAt);
litGround.setAttribute("color", new Float32BufferAttribute(shine, 3));

// Everything in a park is placed from its middle
function swing(at, turn, seats = 3) {
  const to = turned(at, turn), half = seats * 0.85 + 0.4;
  for (const u of [-half, half]) for (const v of [-1.2, 1.2]) bar("court", to(u, v, 0), to(u, 0, 2.8), 0.1);
  bar("court", to(-half, 0, 2.8), to(half, 0, 2.8), 0.1);
  for (let i = 0; i < seats; i += 1) {
    const u = (i - (seats - 1) / 2) * 1.7, out = [0.5, -0.35, 0.15][i % 3];
    for (const k of [-0.28, 0.28]) bar("frame", to(u + k, 0, 2.8), to(u + k, out, 0.7), 0.03);
    board(i % 2 ? "accent" : "coral", [to(u - 0.35, out - 0.18, 0.68), to(u + 0.35, out - 0.18, 0.68), to(u + 0.35, out + 0.18, 0.68), to(u - 0.35, out + 0.18, 0.68)], 0.1);
  }
}
function slide(at, turn) {
  const to = turned(at, turn), box = (u0, u1, v0, v1, h) => [to(u0, v0, h), to(u1, v0, h), to(u1, v1, h), to(u0, v1, h)];
  for (const u of [-0.8, 0.8]) for (const v of [-0.8, 0.8]) bar("accent", to(u, v, 0), to(u, v, 3.2), 0.09);
  board("sandstone", box(-0.9, 0.9, -0.9, 0.9, 1.8), 0.14);
  const top = to(0, 0, 3.8);
  add("coral", new ConeGeometry(1.7, 1.2, 4).rotateY(Math.PI / 4 + (turn * Math.PI) / 180).translate(top.x, top.y, top.z));
  board("court", [to(0.9, -0.5, 1.8), to(4.3, -0.5, 0.4), to(4.3, 0.5, 0.4), to(0.9, 0.5, 1.8)], 0.1);
  for (const v of [-0.55, 0.55]) bar("court", to(0.9, v, 2.1), to(4.3, v, 0.65), 0.08);
  for (const v of [-0.45, 0.45]) bar("frame", to(-1.9, v, 0), to(-0.9, v, 1.9), 0.06);
  for (let i = 1; i < 6; i += 1) bar("frame", to(-1.9 + i * 0.18, -0.45, i * 0.33), to(-1.9 + i * 0.18, 0.45, i * 0.33), 0.05);
}
function seesaw(at, turn) {
  const to = turned(at, turn);
  board("accent", [to(-2, -0.2, 0.35), to(2, -0.2, 1.15), to(2, 0.2, 1.15), to(-2, 0.2, 0.35)], 0.12);
  for (const v of [-0.3, 0.3]) bar("frame", to(0, v, 0), to(0, 0, 0.75), 0.1);
  for (const [u, h] of [[-1.5, 0.45], [1.5, 1.05]]) bar("coral", to(u, 0, h), to(u, 0, h + 0.5), 0.06);
}
function roundabout([x, y]) {
  add("coral", new CylinderGeometry(1.5, 1.5, 0.16, 18).translate(x, 0.45, -y));
  const to = turned([x, y], 0);
  bar("frame", to(0, 0, 0), to(0, 0, 1.2), 0.12);
  for (let i = 0; i < 6; i += 1) {
    const w = (i * Math.PI) / 3, u = 1.35 * Math.cos(w), v = 1.35 * Math.sin(w);
    bar("trim", to(u, v, 0.5), to(u, v, 1.2), 0.05); bar("trim", to(u, v, 1.2), to(0, 0, 1.2), 0.05);
  }
}
function bench(at, turn) {
  const to = turned(at, turn);
  board("accent", [to(-0.95, -0.3, 0.5), to(0.95, -0.3, 0.5), to(0.95, 0.25, 0.5), to(-0.95, 0.25, 0.5)], 0.1);
  board("accent", [to(-0.95, 0.3, 0.65), to(0.95, 0.3, 0.65), to(0.95, 0.42, 1.1), to(-0.95, 0.42, 1.1)], 0.08);
  for (const u of [-0.75, 0.75]) bar("frame", to(u, 0, 0), to(u, 0, 0.5), 0.07);
}
for (const s of [...seats, ...fieldSeats]) bench(s.at, s.turn);
function shelter([x, y]) {
  const to = turned([x, y], 0);
  add("stone", new CylinderGeometry(3, 3, 0.3, 6).translate(x, 0.15, -y));
  for (let i = 0; i < 6; i += 1) { const w = (i * Math.PI) / 3 + Math.PI / 2; bar("trim", to(2.5 * Math.cos(w), 2.5 * Math.sin(w), 0.3), to(2.5 * Math.cos(w), 2.5 * Math.sin(w), 3), 0.12); }
  add("coral", new ConeGeometry(3.5, 1.6, 6).translate(x, 3.8, -y));
}
for (const { at: [x, y], rx, ry, big } of parks) {
  const p = (u, v) => [x + u, y + v], around = (degrees, far) => p((rx + far) * Math.cos((degrees * Math.PI) / 180), (ry + far) * Math.sin((degrees * Math.PI) / 180));
  if (big) {
    swing(p(0, 8), 0, 4); slide(p(-2.5, 1.5), 0); seesaw(p(-2.8, -4), 20); seesaw(p(-2.6, -6.5), 20); roundabout(p(3.4, -4.6)); swing(p(0.4, -10), 0, 2);
    shelter(p(0.5, 26));
    for (const a of [35, 145, 215, 325]) bench(around(a, 2.6), a - 90);
  } else {
    swing(p(0, 2), 8, 2); slide(p(-1, -2), 8);
    for (const a of [70, 200, 340]) bench(around(a, 1.2), a - 90);
  }
}

export const equipment = [...solids].map(([colour, list]) => ({ colour, geometry: mergeGeometries(list) }));
export const netSheets = new BufferGeometry().setFromPoints(sheets); // a faint surface, so that nets show from far away
export const netLines = new BufferGeometry().setFromPoints(threads);
