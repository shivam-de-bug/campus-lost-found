// The tracks, the bridge of the metro and its station, and the carriages, as solid shapes. What does not come from OpenStreetMap
// (heights, pillars, masts, the station and the look of the trains) is made up after how they usually look in Delhi.
import { BoxGeometry, BufferGeometry, CylinderGeometry, Float32BufferAttribute } from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { FADES, approachHigh, approaches, closestOn, metro, middleOf, pointOn, railway, stations } from "./railways";
import { EASE, mouthOf } from "./mouths";
import { edge, isIn } from "./places";
import { painted, shapesOf } from "./shapes3d";
import { DECK, LONG, RAIL } from "./trains";

const LOW = -5.5; // the floor that the campus seems to stand on
const shapes = new Map();
let kind = "rail"; // what is being made, as the two fade away at different distances
const add = (colour, geometry) => {
  const g = geometry.index ? geometry.toNonIndexed() : geometry;
  g.deleteAttribute("uv");
  const key = `${kind} ${colour}`;
  if (shapes.has(key)) shapes.get(key).push(g); else shapes.set(key, [g]);
};
// What is beside a line on its left: [x, y] there
const across = (rows) => rows.map(({ at, half }, i) => {
  const a = rows[Math.max(0, i - 1)].at, b = rows[Math.min(rows.length - 1, i + 1)].at, long = Math.hypot(b[0] - a[0], b[1] - a[1]);
  return { at, half, n: [-(b[1] - a[1]) / long, (b[0] - a[0]) / long], turn: Math.atan2(b[1] - a[1], b[0] - a[0]) };
});
const spot = ({ at, n }, off) => [at[0] + n[0] * off, at[1] + n[1] * off];
// A shape led along a line. `section` has points [share of the half width, metres more, height], seen along the line from the right to the left
function sweep(colour, rows, section) {
  const points = [];
  rows.slice(1).forEach((r, i) => section.slice(1).forEach((q, j) => {
    const p = section[j], corner = (row, [k, more, high]) => { const [x, y] = spot(row, -(k * row.half + more)); return [x, high === LOW ? LOW : high + (row.warps ? approachHigh([x, y]) : row.high || 0), -y]; };
    const [a, b, c, d] = [corner(rows[i], p), corner(r, p), corner(r, q), corner(rows[i], q)];
    points.push(...a, ...b, ...c, ...a, ...c, ...d);
  }));
  const g = new BufferGeometry();
  g.setAttribute("position", new Float32BufferAttribute(points, 3)); g.computeVertexNormals();
  add(colour, g);
}
const stand = (colour, geometry, row, off, high) => { const [x, y] = spot(row, off); add(colour, geometry.clone().rotateY(row.turn).translate(x, high, -y)); };
const isNear = ({ at }) => Math.hypot(...at) < FADES[kind][1];

// The railway: a strip of ground, the gravel, sleepers and rails, and masts on both sides
const land = across(middleOf(railway, 20));
sweep("garden", land, [[1, 9, 0], [-1, -9, 0]]);
sweep("side", land, [[1, 9, LOW], [1, 9, 0]]); sweep("side", land, [[-1, -9, 0], [-1, -9, LOW]]);
sweep("gravel", land, [[1, 3.2, 0.02], [1, 2.2, 0.38], [-1, -2.2, 0.38], [-1, -3.2, 0.02]]);
const flat = (w, l) => new BoxGeometry(w, 0.1, l);
const rowsOn = (track, step, from = 0, to = track.long) => { const list = []; for (let s = from; s <= to; s += step) { const [x, y, turn] = pointOn(track, s); list.push({ at: [x, y], half: 0, turn, n: [-Math.sin(turn), Math.cos(turn)] }); } return list.filter(isNear); };
const rails = (track, high) => { const rows = rowsOn(track, 12); for (const off of [-0.8, 0.8]) sweep("track", rows, [[0, off + 0.07, high - 0.16], [0, off + 0.07, high], [0, off - 0.07, high], [0, off - 0.07, high - 0.16]]); };
for (const t of railway) { rails(t, RAIL); const one = flat(0.45, 2.7); for (const r of rowsOn(t, 1.8)) stand("sleeper", one, r, 0, 0.4); }
const mast = new CylinderGeometry(0.1, 0.14, 8, 6).translate(0, 4, 0), arm = (way, long) => new BoxGeometry(0.09, 0.09, long).translate(0, 6.9, (way * long) / 2);
const masts = across(middleOf(railway, 48));
for (const r of masts) for (const way of [-1, 1]) { stand("mast", mast, r, way * (r.half + 3.4), 0.1); stand("mast", arm(way, r.half + 2.6), r, way * (r.half + 3.4), 0); }
// The wires, as pairs of points
const wire = [];
for (const t of railway) { const list = rowsOn(t, 24); list.slice(1).forEach((r, i) => wire.push(list[i].at[0], 6.7, -list[i].at[1], r.at[0], 6.7, -r.at[1])); }
export const wires = new BufferGeometry().setAttribute("position", new Float32BufferAttribute(wire, 3));

// The metro: a strip of ground, and the bridge on its pillars
kind = "metro";
const bridge = across(middleOf(metro, 14)), TOP = DECK - 0.3;
sweep("garden", bridge, [[0, 7, -0.05], [0, -7, -0.05]]);
sweep("side", bridge, [[0, 7, LOW], [0, 7, -0.05]]); sweep("side", bridge, [[0, -7, -0.05], [0, -7, LOW]]);
const W = 2.3; // from the middle of the outer track to the edge of the bridge
sweep("concrete", bridge, [[0, 1.6, TOP - 1.7], [1, 1, TOP - 0.45], [1, W, TOP - 0.35], [1, W, TOP + 0.95], [1, W - 0.25, TOP + 0.95], [1, W - 0.25, TOP], [-1, -W + 0.25, TOP], [-1, -W + 0.25, TOP + 0.95], [-1, -W, TOP + 0.95], [-1, -W, TOP - 0.35], [-1, -1, TOP - 0.45], [0, -1.6, TOP - 1.7], [0, 1.6, TOP - 1.7]]);
for (const t of metro) rails(t, DECK);
const pillar = new CylinderGeometry(0.95, 1.05, TOP - 2.6, 14).translate(0, (TOP - 2.6) / 2, 0);
for (const r of across(middleOf(metro, 28))) {
  stand("concrete", pillar, r, 0, 0);
  const wide = r.half * 2 + 1.6, cap = new CylinderGeometry(1, 0.62, 1.1, 4, 1).rotateY(Math.PI / 4).scale(1.5, 1, (wide / 2) * 1.35).translate(0, TOP - 2.1, 0);
  stand("concrete", cap, r, 0, 0);
}

// A station: platforms on both sides, the hall below them, a curved roof on columns, and stairs to the street
const halfAt = (p) => bridge.reduce((a, b) => (Math.hypot(b.at[0] - p[0], b.at[1] - p[1]) < Math.hypot(a.at[0] - p[0], a.at[1] - p[1]) ? b : a));
function build(station) {
  const middle = closestOn(metro[0], station.at), ends = [middle - station.long / 2, middle + station.long / 2];
  const stationRows = (step) => { const list = []; for (let s = ends[0]; s <= ends[1] + 0.01; s += step) { const p = pointOn(metro[0], s), q = pointOn(metro[1], closestOn(metro[1], p)); list.push({ at: [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2], half: halfAt(p).half }); } return across(list); };
  const long = stationRows(station.long / 14), P = 1.72, E = 6.4, FLOOR = TOP + 1.35; // platforms from P to E metres beyond the tracks
  for (const w of [1, -1]) {
    const order = (list) => (w > 0 ? list : [...list].reverse()).map(([k, more, high]) => [k * w, more * w, high]);
    sweep("concrete", long, order([[1, E, TOP - 0.9], [1, E, FLOOR], [1, P, FLOOR], [1, P, TOP - 0.9]]));
    sweep("accent", long, order([[1, P + 0.75, FLOOR + 0.02], [1, P + 0.45, FLOOR + 0.02]])); // the yellow line
    sweep("glass", long, order([[1, E, FLOOR], [1, E, FLOOR + 1.5]])); sweep("glass", long, order([[1, E - 0.08, FLOOR + 1.5], [1, E - 0.08, FLOOR]]));
    sweep("violet", long, order([[1, E + 0.06, FLOOR - 0.75], [1, E + 0.06, FLOOR - 0.15]]));
    sweep("lit", long, order([[1, 2.9, FLOOR + 4.05], [1, 3.4, FLOOR + 4.05]]));
  }
  // The roof, from one side to the other
  const arch = Array.from({ length: 13 }, (_, i) => { const a = (i / 12) * 2 - 1; return [-a, -a * (E + 1.2), FLOOR + 3.7 + Math.cos((a * Math.PI) / 2) ** 0.8 * 2.7]; });
  sweep("canopy", long, arch); sweep("canopy", long, [...arch].reverse().map(([k, m, h]) => [k, m, h - 0.22]));
  sweep("glass", long, arch.slice(5, 8).map(([k, m, h]) => [k * 0.9, m * 0.9, h + 0.05])); // the skylight, and a band along each side
  for (const list of [arch.slice(1, 3), arch.slice(10, 12)]) sweep("violet", long, list.map(([k, m, h]) => [k, m, h + 0.05]));
  const column = new CylinderGeometry(0.16, 0.16, 4.3, 8).translate(0, 2.15, 0);
  for (const r of stationRows(station.long / 10).slice(1, -1)) for (const w of [1, -1]) stand("trim", column, r, w * (r.half + E - 1), FLOOR);
  // The hall below the platforms, and at every entrance of OpenStreetMap a house with the stairs and a bridge from there to the hall
  const hall = long.slice(1, 14), H = TOP - 1.5;
  sweep("concrete", hall, [[1, E - 1, H - 4], [1, E - 1, H], [-1, -E + 1, H], [-1, -E + 1, H - 4], [1, E - 1, H - 4]]);
  for (const w of [1, -1]) sweep("window", hall, (w > 0 ? [[1, E - 0.9, H - 3], [1, E - 0.9, H - 1]] : [[-1, -E + 0.9, H - 1], [-1, -E + 0.9, H - 3]]));
  for (const r of [hall[0], hall.at(-1)]) { const wide = (r.half + E - 1) * 2; stand("concrete", new BoxGeometry(0.3, 4, wide).translate(0, H - 2, 0), r, 0, 0); }
  for (const at of station.doors) {
    const far = (r) => Math.hypot(r.at[0] - at[0], r.at[1] - at[1]), r = hall.slice(1, -1).reduce((a, b) => (far(b) < far(a) ? b : a)), x = at[0] - r.at[0], y = at[1] - r.at[1], long = Math.hypot(x, y), house = { at, turn: Math.atan2(y, x), n: [0, 0] };
    const from = r.half + E - 2, middle = { at: [r.at[0] + (x / long) * ((from + long) / 2), r.at[1] + (y / long) * ((from + long) / 2)], turn: house.turn, n: [0, 0] };
    if (long > from + 2) { stand("concrete", new BoxGeometry(long - from, 3.2, 3.4).translate(0, H - 2, 0), middle, 0, 0); stand("window", new BoxGeometry(long - from - 1, 1.1, 3.5).translate(0, H - 1.7, 0), middle, 0, 0); }
    stand("trim", new BoxGeometry(5, H, 7).translate(0, H / 2, 0), house, 0, 0);
    stand("violet", new BoxGeometry(5.2, 0.8, 7.2).translate(0, 3.6, 0), house, 0, 0);
    for (const size of [[5.1, 2.7, 3.2], [2.6, 2.7, 7.1]]) stand("window", new BoxGeometry(...size).translate(0, 1.35, 0), house, 0, 0);
    stand("garden", new CylinderGeometry(8.5, 8.5, 0.1, 32).translate(0, -0.06, 0), house, 0, 0); stand("foot", new CylinderGeometry(7, 7, 0.1, 32).translate(0, 0.02, 0), house, 0, 0); stand("side", new CylinderGeometry(8.5, 8.5, -LOW - 0.1, 32).translate(0, (LOW - 0.1) / 2, 0), house, 0, 0); // a paved round place, where the ways end
  }
}
stations.forEach(build);
// The roads and footpaths from the gates to the stations, on a strip of ground of their own
const dot = new BoxGeometry(1.5, 0.04, 0.4);
for (const [n, { line, wide, isWalk }] of approaches.entries()) {
  const points = [], mouth = mouthOf(line), led = [mouth.at, ...mouth.rest];
  led.slice(1).forEach((q, i) => { const p = led[i], far = Math.hypot(q[0] - p[0], q[1] - p[1]), steps = Math.ceil(far / (i ? 8 : 1)); for (let k = 0; k < steps; k += 1) points.push([p[0] + ((q[0] - p[0]) * k) / steps, p[1] + ((q[1] - p[1]) * k) / steps]); });
  points.push(line.at(-1));
  const open = isWalk ? wide / 2 + 0.3 : 3.7, rows = across(points.map((at) => ({ at, half: wide / 2 }))).map((r) => {
    const far = Math.min(1, Math.hypot(r.at[0] - mouth.at[0], r.at[1] - mouth.at[1]) / EASE), k = far * far * (3 - 2 * far), x = mouth.n[0] + (r.n[0] - mouth.n[0]) * k, y = mouth.n[1] + (r.n[1] - mouth.n[1]) * k, long = Math.hypot(x, y);
    return { ...r, n: [x / long, y / long], half: open + (r.half - open) * k, high: approachHigh(r.at), warps: far < 1 };
  }), up = n * 0.004, more = isWalk ? 1.2 : 2.6; // no two lie exactly as high where they meet
  // Goes on a little way under the land, so that nothing shows between them, and over the kerb of the road inside
  const within = (far) => [1, -1].map((w) => ({ ...rows[0], at: [rows[0].at[0] - rows[0].n[1] * far * w, rows[0].at[1] + rows[0].n[0] * far * w] })).find((r, k) => k || isIn(r.at, edge.ring)), sunk = { ...within(2.5), warps: false, high: rows[0].high - 1.4 };
  sweep("garden", [sunk, ...rows], [[1, more, -0.1 + up], [-1, -more, -0.1 + up]]);
  sweep("side", [sunk, ...rows], [[1, more, LOW], [1, more, -0.1 + up]]); sweep("side", [sunk, ...rows], [[-1, -more, -0.1 + up], [-1, -more, LOW]]);
  sweep(isWalk ? "foot" : "road", [within(2.6), rows[0]], [[1, 0, up + 0.012], [-1, 0, up + 0.012]]);
  { const r = rows.at(-1); stand("side", new BoxGeometry(0.1, -LOW - 0.2 + r.high, (r.half + more) * 2).translate(0, (LOW + r.high - 0.2) / 2, 0), r, 0, 0); } // closes its end
  if (isWalk) for (const w of [1, -1]) sweep("step", rows, w > 0 ? [[1, 0.16, up - 0.1], [1, 0.16, up + 0.07], [1, 0, up + 0.07], [1, 0, up]] : [[-1, 0, up], [-1, 0, up + 0.07], [-1, -0.16, up + 0.07], [-1, -0.16, up - 0.1]]); // kerbs on both sides of the footpath
  sweep(isWalk ? "foot" : "road", rows, [[1, 0, -0.1], [1, 0, up], [-1, 0, up], [-1, 0, -0.1]]);
  const marks = [0];
  points.slice(1).forEach((q, i) => marks.push(marks[i] + Math.hypot(q[0] - points[i][0], q[1] - points[i][1])));
  for (let d = 2; d < marks.at(-1); d += 4) { const [x, y, turn] = pointOn({ line: points, marks }, d); stand("violet", dot, { at: [x, y], n: [0, 0], turn }, 0, approachHigh([x, y]) + 0.06); } // dots in the colour of the metro show the way from the gate
}
export const railwayParts = [...shapes].map(([key, list]) => ({ key, kind: key.split(" ")[0], colour: key.split(" ")[1], geometry: mergeGeometries(list) }));
for (const list of shapes.values()) list.forEach((g) => g.dispose());

/* The carriages look along x and stand on the rails at height 0. `shine` is how much a part shines in the evening. */
const s = shapesOf(0.5);
const made = (list) => mergeGeometries(list.map(([g, shine = 0]) => g.setAttribute("shine", new Float32BufferAttribute(new Float32Array(g.attributes.position.count).fill(shine), 1))));
const box = (colour, size, at, shine) => [painted(new BoxGeometry(...size).translate(...at), colour), shine];
const DARK = "#2a2d33", GLASS = "#35505f";
const bogies = (half) => [-1, 1].flatMap((w) => [box("#34373c", [3.4, 0.5, 2.3], [w * half, 0.62, 0]), ...[-1.1, 1.1].map((x) => [s.disc("#4a4d52", 0.46, 2.0, [w * half + x, 0.46, 0], 14)])]);
const sides = (make) => [1, -1].flatMap(make);
const SILVER = "#cdd3d9", VIOLET = "#7a4fa3";
function metroCar(isHead) {
  const l = LONG.car / 2, body = isHead ? [[-l, 1, 3.85, 1.45, 1.38, 7], [l - 2.2, 1, 3.85, 1.45, 1.38, 7], [l - 0.9, 0.95, 3.72, 1.42, 1.3, 6], [l - 0.1, 0.95, 3.0, 1.34, 1.16, 5], [l, 1.05, 2.3, 1.25, 1.1, 5]] : [[-l, 1, 3.85, 1.45, 1.38, 7], [0, 1, 3.85, 1.45, 1.38, 7], [l, 1, 3.85, 1.45, 1.38, 7]];
  const doors = [-7.4, -2.5, 2.5, 7.4].filter((x) => !isHead || x < 7);
  const to = isHead ? l - 2.6 : l - 0.5, from = -l + 0.5, wide = to - from, at = (from + to) / 2;
  return made([
    [s.hull(SILVER, body, 1)], ...bogies(LONG.car * 0.34), box(DARK, [LONG.car * 0.4, 0.55, 2.3], [0, 0.72, 0]), box("#a9b0b7", [6, 0.25, 1.9], [-1, 3.93, 0]),
    ...sides((z) => [box(VIOLET, [wide, 0.3, 0.05], [at, 1.55, z * 1.45]), box(GLASS, [wide, 0.85, 0.05], [at, 2.62, z * 1.42], 1), ...doors.flatMap((x) => [box("#e3e7ea", [1.5, 2.25, 0.07], [x, 2.2, z * 1.44]), box(GLASS, [1.1, 0.85, 0.09], [x, 2.62, z * 1.44], 1)])]),
    ...(isHead ? [[s.hull("#17191d", [[l - 1.02, 2.15, 3.66, 1.3, 1.2, 5], [l - 0.1, 2.15, 2.98, 1.25, 1.12, 5], [l + 0.03, 2.15, 2.4, 1.15, 1.05, 5]], 1)], box(VIOLET, [0.08, 0.3, 2.2], [l - 0.01, 1.85, 0]), ...sides((z) => [box("#fff3c4", [0.1, 0.2, 0.4], [l, 1.45, z * 0.85], 2)])] : []),
  ]);
}
function coach() {
  const l = LONG.coach / 2, body = [[-l, 1.05, 3.95, 1.55, 1.42, 7], [0, 1.05, 3.95, 1.55, 1.42, 7], [l, 1.05, 3.95, 1.55, 1.42, 7]];
  return made([
    [s.hull("#a8322c", body, 1)], ...bogies(LONG.coach * 0.34), box(DARK, [LONG.coach * 0.36, 0.5, 2.2], [0, 0.75, 0]), box("#8d9298", [LONG.coach - 1, 0.14, 1.9], [0, 3.97, 0]),
    ...sides((z) => [box("#c9cdd1", [LONG.coach - 0.3, 0.95, 0.05], [0, 2.6, z * 1.53]), ...Array.from({ length: 9 }, (_, i) => box(GLASS, [1.35, 0.66, 0.08], [(i - 4) * 2, 2.62, z * 1.53], 1)), ...[-1, 1].map((w) => box("#7d2420", [0.85, 2.1, 0.07], [w * (l - 0.95), 2.2, z * 1.53]))]),
  ]);
}
function engine() {
  const l = LONG.engine / 2, body = [[-l, 1.1, 2.3, 1.35, 1.2, 5], [-l + 0.5, 1.05, 3.5, 1.5, 1.35, 6], [-l + 1.3, 1.05, 3.85, 1.52, 1.4, 7], [0, 1.05, 3.85, 1.52, 1.4, 7], [l - 1.3, 1.05, 3.85, 1.52, 1.4, 7], [l - 0.5, 1.05, 3.5, 1.5, 1.35, 6], [l, 1.1, 2.3, 1.35, 1.2, 5]];
  return made([
    [s.hull("#eef0ef", body, 1)], ...bogies(LONG.engine * 0.32), box(DARK, [5, 0.6, 2.2], [0, 0.75, 0]), box("#8d9298", [12, 0.35, 1.9], [0, 3.95, 0]),
    ...sides((z) => [box("#c8302a", [LONG.engine - 1.6, 0.5, 0.05], [0, 1.95, z * 1.51]), ...[-3.6, -1.2, 1.2, 3.6].map((x) => box("#5d646b", [1.6, 0.7, 0.07], [x, 3.0, z * 1.46]))]),
    ...[-1, 1].flatMap((w) => [box(GLASS, [0.12, 0.8, 2.3], [w * (l - 0.42), 2.95, 0], 0.4), box("#c8302a", [0.1, 0.45, 2.5], [w * (l - 0.05), 1.7, 0]), box("#fff3c4", [0.1, 0.24, 0.5], [w * (l - 0.02), 2.2, 0], w > 0 ? 2 : 0)]),
    ...[-4.2, 4.2].map((x) => [s.tube("#4a4d52", [[x - 0.9, 4.05, 0], [x + 0.7, 4.8, 0], [x - 0.3, 5.75, 0]], 0.05, 6)]), ...[-4.5, 3.9].map((x) => box("#4a4d52", [0.25, 0.07, 1.9], [x, 5.78, 0])),
  ]);
}
export const carriages = { head: metroCar(true), car: metroCar(false), coach: coach(), engine: engine() };
