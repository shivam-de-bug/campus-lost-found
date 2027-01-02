// The greenery, court lines and campus wall as solid shapes, and the soft colours of the ground
import { BufferGeometry, CanvasTexture, Color, CylinderGeometry, DodecahedronGeometry, Float32BufferAttribute, IcosahedronGeometry, Matrix4, Object3D, SRGBColorSpace, ShapeUtils, Vector2, Vector3 } from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { stagePlants } from "./amphitheatre3d";
import { card, covered, crownOf, lightOf, palmOf, stemOf, topOf } from "./foliage";
import { signPlants } from "./landmark3d";
import { PIECE, beds, boulders, hedges, joints, lamps, marks, mown, pads, parks, pits, playGround, posts, roundBeds, shrubs, strips, trees, tufts, walks, wallRuns } from "./landscape";
import { baseOf, climbs, levelAt } from "./levels";
import { edge, paths, placeById, places, toEdge } from "./places";
import { prism } from "./solids";
import { settle, top3d } from "./terrain3d";
import { plantation } from "./yards";

// The kinds of trees. Crowns are 1 wide from their middle and about 1.3 high; `stem` stands on the ground below them.
const KINDS = {
  neem: { masses: [[0, 0.74, 0, 0.64, 0.95], [0.48, 0.56, 0.14, 0.44], [-0.44, 0.5, -0.28, 0.46], [-0.12, 0.46, 0.5, 0.44], [0.12, 1.02, -0.12, 0.42], [-0.34, 0.86, 0.26, 0.38], [0.3, 0.84, -0.42, 0.38]], look: { cell: "fine", cards: 62, size: 0.3, round: 1 } },
  mango: { masses: [[0, 0.7, 0, 0.8, 0.92], [0.44, 0.46, -0.3, 0.5], [-0.42, 0.46, 0.3, 0.52], [0.1, 0.42, 0.5, 0.42]], look: { cards: 58, size: 0.32, round: 1, tint: (k, more) => lightOf(k * 0.85, more * 0.9) } },
  tall: { masses: [[0.04, 0.52, 0, 0.5, 0.9], [-0.16, 0.8, 0.12, 0.52, 0.9], [0.18, 0.98, -0.1, 0.5, 0.9], [-0.04, 1.12, 0.06, 0.44, 0.9]], look: { cell: "fine", cards: 52, size: 0.27, round: 1, tint: (k, more) => { const [r, g, b] = lightOf(k, more); return [r * 1.03, g * 1.02, b * 0.95]; } } },
  flame: { masses: [[0, 0.84, 0, 0.62, 0.5], [0.58, 0.72, 0.1, 0.42, 0.55], [-0.5, 0.74, 0.3, 0.44, 0.55], [-0.2, 0.7, -0.56, 0.42, 0.55], [0.24, 0.72, 0.58, 0.38, 0.55]], look: { cell: "fine", cards: 48, size: 0.28 } },
};
const crowns3d = Object.fromEntries(Object.entries(KINDS).map(([name, { masses, look }]) => [name, crownOf(masses, look)]));
crowns3d.palm = palmOf();
const blossoms = crownOf(KINDS.flame.masses.map(([x, y, z, r, f]) => [x, y + 0.05, z, r * 1.03, f]), { cell: "blossom", cards: 74, size: 0.25, only: -0.15, tint: (k, more) => [0.8 + 0.25 * k * more, 0.8 + 0.25 * k * more, 0.8 + 0.25 * k * more] });
// Stems are drawn as high as the crown is stretched, so 0.52 is where the crown begins
const branches = (top, far) => [0.4, 2.3, 4.3].map((w, i) => stemOf([[0.01, top - 0.12 - i * 0.03, 0, 0.05], [Math.cos(w) * far * 0.5, top + 0.16, Math.sin(w) * far * 0.5, 0.036], [Math.cos(w) * far, top + 0.42, Math.sin(w) * far, 0.014]], 5));
const stems = {
  broad: mergeGeometries([stemOf([[0, -0.12, 0, 0.17], [0.01, 0.05, 0, 0.105], [0.03, 0.34, 0.01, 0.08], [0, 0.66, 0, 0.07], [0, 1.1, 0, 0.03]]), ...branches(0.58, 0.44)]),
  tall: stemOf([[0, -0.12, 0, 0.12], [0, 0.05, 0, 0.075], [0.02, 0.5, 0, 0.06], [0, 1.3, 0, 0.025]]),
  palm: stemOf([[-0.1, -0.1, 0, 0.13], [-0.1, 0.06, 0, 0.085], [-0.05, 0.5, 0.01, 0.068], [0.01, 1, 0, 0.06], [0, 1.52, 0, 0.07], [0, 1.58, 0, 0.02]]),
};
const stemOfKind = (kind) => stems[kind] ? kind : "broad";
const bush = crownOf([[0, 0.34, 0, 0.82, 0.8], [0.42, 0.26, 0.3, 0.5], [-0.4, 0.24, -0.26, 0.52]], { cards: 20, size: 0.42, squash: 1, blows: 0.015 });

// A rock with flat faces, and a tuft of grass: blades that lean outwards
const rock = new DodecahedronGeometry(1, 0).scale(1, 0.75, 0.85).rotateZ(0.3).translate(0, 0.25, 0);
const blades = new BufferGeometry();
blades.setAttribute("position", new Float32BufferAttribute(Array.from({ length: 7 }, (_, i) => {
  const w = i * 0.9, c = Math.cos(w), s = Math.sin(w), high = 0.5 + (i % 3) * 0.14;
  return [c * 0.06 - s * 0.07, 0, s * 0.06 + c * 0.07, c * 0.32, high, s * 0.32, c * 0.06 + s * 0.07, 0, s * 0.06 - c * 0.07];
}).flat(), 3));
blades.setAttribute("normal", new Float32BufferAttribute(Array.from({ length: 21 }, () => [0, 1, 0]).flat(), 3));
// A piece of clipped hedge with soft edges, and leaves that stand out a little
function row(wide, high, cards, size) {
  const w = wide / 2, e = Math.min(0.16, high * 0.3), side = [[-w * 0.96, -0.25], [-w, high - e], [-w + e, high], [w - e, high], [w, high - e], [w * 0.96, -0.25]], l = PIECE / 2 + 0.02, at = [], normal = [], index = [];
  side.forEach(([z, y], i) => { for (const x of [-l, l]) { at.push(x, y, z); const up = y >= high - e ? (i === 2 || i === 3 ? 0.9 : 0.4) : 0.05, n = Math.hypot(up, 1 - up); normal.push(0, up / n, ((1 - up) / n) * Math.sign(z)); } if (i) { const a = i * 2; index.push(a - 2, a - 1, a + 1, a - 2, a + 1, a); } });
  for (const x of [-l, l]) { const from = at.length / 3; for (const [z, y] of side) { at.push(x, y, z); normal.push(Math.sign(x), 0, 0); } for (let i = 1; i < 5; i += 1) index.push(...(x > 0 ? [from, from + i + 1, from + i] : [from, from + i, from + i + 1])); }
  const g = new BufferGeometry();
  g.setAttribute("position", new Float32BufferAttribute(at, 3)); g.setAttribute("normal", new Float32BufferAttribute(normal, 3)); g.setIndex(index);
  const lit = (y) => lightOf(Math.min(1, Math.max(0, y / high)), 1.02), leaves = Array.from({ length: cards }, (_, i) => {
    const x = ((i + 0.5) / cards - 0.5) * PIECE, z = [-1, 1, 0][i % 3] * (w - size * 0.45), y = high - size * (i % 3 === 2 ? 0.45 : 0.62);
    return card("broad", [x, y, z], size, [0, 0.85, 0.5 * Math.sign(z)], lit(high * 0.95), 0.006);
  });
  return mergeGeometries([covered(g, lit, undefined, "dense", 0.9), ...leaves]);
}
const clipped = row(0.95, 0.9, 7, 0.27), low = row(1, 0.33, 4, 0.2), round = covered(new CylinderGeometry(1.75, 1.85, 0.6, 20).translate(0, 0.05, 0), (y) => lightOf(y > 0 ? 0.7 : 0), undefined, "dense", 0.6);
// Flowers in rows over a bed, and in rings over a round one
const flower = (x, z, n) => card("flower", [x, 0.42 + (n % 4) * 0.03, z], 0.13 + (n % 3) * 0.02, [0, 1, 0], [0.92 + (n % 3) * 0.05, 0.92 + (n % 3) * 0.05, 0.92 + (n % 3) * 0.05], 0.01);
const rows = mergeGeometries(Array.from({ length: 24 }, (_, n) => flower(((n % 6) - 2.5) * 0.25 + (Math.floor(n / 6) % 2) * 0.1, (Math.floor(n / 6) - 1.5) * 0.23, n)));
const ringOf = (r, count) => Array.from({ length: count }, (_, n) => flower(r * Math.cos((n * 2 * Math.PI) / count), r * Math.sin((n * 2 * Math.PI) / count), n));
const single = card("flower", [0, 0, 0], 1, [0, 1, 0], [1, 1, 1], 0.03);
// Marigold, rose, white, violet and red
const PETALS = ["#ffb02e", "#f2679c", "#fff6e6", "#a679e0", "#ec5240"].map((c) => new Color(c));
const petals = (list, next = 0) => list.map(({ colour }) => PETALS[(colour + next) % PETALS.length]);

const holder = new Object3D();
holder.rotation.order = "YZX";
const placed = (list, scaleOf, low = 0, follows = false) => list.map((p) => {
  const [wide, high] = scaleOf(p);
  holder.position.set(p.at[0], levelAt(p.at) + (typeof low === "function" ? low(p) : low), -p.at[1]);
  const c = (Math.cos(p.turn) * PIECE) / 2, s = (Math.sin(p.turn) * PIECE) / 2;
  holder.rotation.set(0, p.turn, follows ? Math.atan2(levelAt([p.at[0] + c, p.at[1] + s]) - levelAt([p.at[0] - c, p.at[1] - s]), PIECE) : 0);
  holder.scale.set(wide, high, wide);
  holder.updateMatrix();
  return new Matrix4().copy(holder.matrix);
});
// Every plant is a little lighter or darker than the next
const tints = (list) => list.map(({ tone }) => new Color().setScalar(0.8 + tone * 0.32).lerp(new Color(1.12, 1.02, 0.72), tone > 0.75 ? 0.45 : 0));
// Where each tree is drawn, in the order of `trees`, for the monkeys that shake one: `treeParts` has for every tree its
// pieces, [name of the mesh, number in it, place], the crown last
const stemAt = placed(trees, (t) => [t.r, t.high * 0.62]), crownsAt = placed(trees, (t) => [t.r, t.high * 0.62], (t) => t.high * 0.32);
const pieces = new Map(); // name of a mesh to the places and trees in it
const put = (name, at, tree) => { if (!pieces.has(name)) pieces.set(name, { at: [], of: [] }); const own = pieces.get(name); own.at.push(at); own.of.push(tree); return [name, own.at.length - 1, at]; };
export const treeParts = trees.map((t, i) => [put(`stem ${stemOfKind(t.kind)}`, stemAt[i], t), ...(t.kind === "flame" ? [put("blossoms", crownsAt[i], t)] : []), put(t.kind, crownsAt[i], t)]);
export const crownTint = (i) => tints([trees[i]])[0];
export { bush as leafBall };
// Where something can sit on a tree: points on top of its leaves, { at, high, out }, `out` being the side of the tree it is on
const seatsOf = new Map();
export function seatsIn(i) {
  if (!seatsOf.has(i)) {
    const masses = KINDS[trees[i].kind]?.masses, place = crownsAt[i], [x, y] = trees[i].at, all = [];
    if (masses) for (const [r, count] of [[0.3, 5], [0.52, 9], [0.68, 10]]) for (let k = 0; k < count; k += 1) {
      const w = (k * 6.283) / count + r, a = r * Math.cos(w), b = r * Math.sin(w), high = topOf(masses, a, b);
      if (high === null) continue;
      const q = new Vector3(a, high, b).applyMatrix4(place), at = [q.x, -q.z];
      all.push({ at, high: q.y, out: Math.atan2(at[1] - y, at[0] - x), far: r });
    }
    seatsOf.set(i, all);
  }
  return seatsOf.get(i);
}
const grown = ([name, { at, of }]) => name.startsWith("stem") ? { colour: "trunk", name, shaken: true, geometry: stems[name.slice(5)], at }
  : name === "blossoms" ? { colour: "bloom", name, shaken: true, leaves: true, geometry: blossoms, at } : { colour: "tree", name, shaken: true, leaves: true, geometry: crowns3d[name], at, tints: tints(of) };
// The plants on the IIITD sign and behind the stage stand higher than the ground
const raised = (list, id, size, low = 0) => { const ground = baseOf(placeById.get(id)); return list.map((p) => { holder.position.set(p.at[0], ground + p.high + low * p.r, -p.at[1]); holder.rotation.set(0, p.turn, 0); holder.scale.setScalar(p.r * size); holder.updateMatrix(); return holder.matrix.clone(); }); };
const potted = [...signPlants.bushes, ...stagePlants], pottedAt = [...raised(signPlants.bushes, "iiitd-sign", 1.1, -0.5), ...raised(stagePlants, "amphitheatre", 1.1, -0.5)];
export const greenery = [
  ...[...pieces].map(grown),
  { colour: "shrub", leaves: true, geometry: bush, at: placed(shrubs, (s) => [s.r, s.r]), tints: tints(shrubs) },
  { colour: "shrub", leaves: true, geometry: bush.clone(), at: pottedAt, tints: tints(potted) },
  { colour: "flower", leaves: true, small: true, geometry: single, at: raised(signPlants.marigolds, "iiitd-sign", 1), tints: signPlants.marigolds.map(() => PETALS[0]) },
  { colour: "tuft", geometry: blades, at: placed(tufts, (s) => [s.r, s.r]), tints: tints(tufts), small: true },
  { colour: "boulder", geometry: rock, at: placed(boulders, (b) => [b.r, b.r * (0.7 + b.tone * 0.5)], (b) => -b.r * 0.15), tints: tints(boulders) },
  { colour: "shrub", leaves: true, geometry: clipped, at: placed(hedges, () => [1, 1], 0, true), tints: tints(hedges) },
  { colour: "shrub", leaves: true, geometry: low, at: placed(beds, () => [1, 1], 0, true), tints: tints(beds) },
  { colour: "flower", leaves: true, small: true, geometry: rows, at: placed(beds, () => [1, 1], 0, true), tints: petals(beds) },
  { colour: "shrub", leaves: true, geometry: round, at: placed(roundBeds, () => [1, 1]), tints: tints(roundBeds) },
  { colour: "flower", leaves: true, small: true, geometry: mergeGeometries([...ringOf(1.55, 34), ...ringOf(1.2, 27)]), at: placed(roundBeds, () => [1, 1]), tints: petals(roundBeds) },
  { colour: "flower", leaves: true, small: true, geometry: mergeGeometries([...ringOf(0.85, 19), ...ringOf(0.5, 11), ...ringOf(0.2, 4)]), at: placed(roundBeds, () => [1, 1.15]), tints: petals(roundBeds, 2) },
  { colour: "frame", geometry: new CylinderGeometry(0.1, 0.14, 4.2, 5).translate(0, 2.1, 0), at: placed(lamps, () => [1, 1]) },
  { colour: "lamp", geometry: new IcosahedronGeometry(0.42, 2).translate(0, 4.4, 0), at: placed(lamps, () => [1, 1]) },
];

// Flat strips and corners on the ground
function flat(shapes, high) {
  const points = shapes.flatMap(([a, b, c, d]) => {
    const up = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) > 0 ? [a, b, c, a, c, d] : [a, c, b, a, d, c];
    return up.flatMap(([x, y]) => [x, high, -y]);
  });
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new Float32BufferAttribute(points, 3));
  geometry.setAttribute("normal", new Float32BufferAttribute(points.map((_, i) => (i % 3 === 1 ? 1 : 0)), 3));
  return settle(geometry);
}
const strip = ([a, b], wide) => {
  const long = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, n = [(-(b[1] - a[1]) / long) * wide / 2, ((b[0] - a[0]) / long) * wide / 2];
  return [[a[0] - n[0], a[1] - n[1]], [b[0] - n[0], b[1] - n[1]], [b[0] + n[0], b[1] + n[1]], [a[0] + n[0], a[1] + n[1]]];
};
const threes = (ring) => ShapeUtils.triangulateShape(ring.map((p) => new Vector2(...p)), []).map(([a, b, c]) => [ring[a], ring[b], ring[c], ring[c]]);
const post = ([x, y], half) => [[x - half, y - half], [x + half, y - half], [x + half, y + half], [x - half, y + half]];

export const groundDetails = [
  { colour: "sand", geometry: mergeGeometries([flat(playGround.flatMap((ring, n) => ring.slice(1).map((p, i) => [parks[n].at, ring[i], p, p])), 0.14), ...(pits.length ? [flat(pits, 0.2)] : [])]) },
  { colour: "foot", geometry: mergeGeometries([flat(walks, 0.15), ...(pads.length ? [flat(pads, 0.2)] : [])]) },
  { colour: "mown", geometry: flat(mown.flatMap(threes), 0.14) },
  { colour: "strip", geometry: flat(strips, 0.2) },
  { colour: "mark", geometry: flat(marks.map((m) => strip(m, 0.22)), 0.26) },
  { colour: "joint", geometry: mergeGeometries([flat(joints.road.map((j) => strip(j, 0.14)), 0.46), flat(joints.footpath.map((j) => strip(j, 0.1)), 0.56)]) },
];
// The wall follows the slope
const inSteps = ([a, b], long) => {
  const n = Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / long), at = (k) => [a[0] + ((b[0] - a[0]) * k) / n, a[1] + ((b[1] - a[1]) * k) / n];
  return Array.from({ length: n }, (_, k) => [at(k), at(k + 1)]);
};
const onGround = (geometry) => {
  const { position } = geometry.attributes;
  for (let i = 0; i < position.count; i += 1) position.setY(i, position.getY(i) + levelAt([position.getX(i), -position.getZ(i)]));
  return geometry;
};
// Concrete stairs where a path goes down steeply, with a low wall on both sides that follows them
const TREAD = 0.4, HALF = 1.5, THICK = 0.28;
const isInWay = (p) => paths.some((w) => !w.outside && toEdge(p, w.line) < 1.45); // no wall across another path
const flights = climbs.flatMap((line) => {
  // Points one tread apart, each with the direction across the path, so that the steps close up in bends too
  const at = [];
  let gone = 0;
  line.slice(1).forEach((b, i) => {
    const a = line[i], long = Math.hypot(b[0] - a[0], b[1] - a[1]);
    for (; at.length * TREAD <= gone + long; ) { const t = (at.length * TREAD - gone) / long; at.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]); }
    gone += long;
  });
  const high = at.map(levelAt), across = at.map((_, n) => { const a = at[Math.max(0, n - 2)], b = at[Math.min(at.length - 1, n + 2)], long = Math.hypot(b[0] - a[0], b[1] - a[1]); return [-(b[1] - a[1]) / long, (b[0] - a[0]) / long]; });
  const point = (n, v) => [at[n][0] + across[n][0] * v, at[n][1] + across[n][1] * v], box = (n, v0, v1) => [point(n, v0), point(n + 1, v0), point(n + 1, v1), point(n, v1)];
  const isSteep = (n) => n >= 0 && n < at.length - 1 && Math.abs(high[n + 1] - high[n]) >= 0.06;
  const wall = (n, side) => {
    const g = prism(box(n, ...(side > 0 ? [HALF, HALF + THICK] : [-HALF - THICK, -HALF])), -1, 0.98), { position } = g.attributes, far = (k, x, y) => Math.hypot(x - at[k][0], y - at[k][1]);
    for (let i = 0; i < position.count; i += 1) { const x = position.getX(i), y = -position.getZ(i); position.setY(i, position.getY(i) + high[far(n, x, y) < far(n + 1, x, y) ? n : n + 1]); }
    return g;
  };
  return at.slice(1).flatMap((_, n) => {
    let from = n, to = n;
    while (isSteep(from - 1)) from -= 1;
    while (isSteep(to + 1)) to += 1;
    if (!isSteep(n) || to - from < 3) return []; // one or two alone are only a bump in the path
    return [prism(box(n, -HALF, HALF), Math.min(high[n], high[n + 1]) - 0.6, Math.max(high[n], high[n + 1]) + 0.5), ...[-1, 1].filter((side) => !isInWay(point(n, side * (HALF + THICK / 2)))).map((side) => wall(n, side))];
  });
});
export const standing = [
  ...(flights.length ? [{ colour: "step", geometry: mergeGeometries(flights) }] : []),
  { colour: "fence", geometry: mergeGeometries([...wallRuns.flatMap((r) => inSteps(r, 2).map((s) => onGround(prism(strip(s, 0.4), -0.3, 1.7)))), ...posts.map((p) => onGround(prism(post(p, 0.45), -0.3, 2.5)))]) },
];

const EDGE = 40; // metres of free space around the campus in the pictures below
const { left, right, bottom, top } = edge.box;
const size = [right - left + EDGE * 2, top - bottom + EDGE * 2];
function paint(scale, draw) {
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(size[0] * scale); canvas.height = Math.round(size[1] * scale);
  const pen = canvas.getContext("2d");
  const trace = (ring) => { pen.beginPath(); ring.forEach(([x, y]) => pen.lineTo((x - left + EDGE) * scale, (top + EDGE - y) * scale)); pen.closePath(); };
  // Only the blurred shadow of a shape: the shape itself is drawn outside the picture
  const soft = (rings, colour, blur, grow = 0) => {
    pen.save();
    pen.translate(-canvas.width * 2, 0);
    pen.shadowOffsetX = canvas.width * 2; pen.shadowBlur = blur * scale; pen.shadowColor = colour;
    pen.lineWidth = grow * 2 * scale; pen.lineJoin = "round";
    for (const ring of rings) { trace(ring); pen.fill(); if (grow) pen.stroke(); }
    pen.restore();
  };
  // Soft round spots [x, y, radius], all in one go
  const spots = (list, colour, blur) => {
    pen.save();
    pen.translate(-canvas.width * 2, 0);
    pen.shadowOffsetX = canvas.width * 2; pen.shadowBlur = blur * scale; pen.shadowColor = colour;
    pen.beginPath();
    for (const [x, y, r] of list) { const a = (x - left + EDGE) * scale, b = (top + EDGE - y) * scale; pen.moveTo(a + r * scale, b); pen.arc(a, b, r * scale, 0, 6.3); }
    pen.fill();
    pen.restore();
  };
  draw({ pen, canvas, soft, spots });
  const texture = new CanvasTexture(canvas);
  texture.colorSpace = SRGBColorSpace;
  texture.anisotropy = 4;
  return texture;
}

const buildingRings = places.filter((p) => p.kind === "building").flatMap((p) => (p.wing ? [p.ring, p.wing] : [p.ring]));
// Lawn between the buildings, paving around them, and a soft shade where they meet the ground
export const paintGround = (colours, scale) => paint(scale, ({ pen, canvas, soft, spots }) => {
  pen.fillStyle = colours.lawn;
  pen.fillRect(0, 0, canvas.width, canvas.height);
  soft(buildingRings, colours.land, 3, 5);
  soft(places.filter((p) => p.ring && ["court", "sand", "paved"].includes(p.kind)).map((p) => p.ring), colours.land, 2, 1.6);
  if (plantation) soft([plantation], colours.garden, 1.5);
  soft(buildingRings, colours.shade, 7, 0.6);
  // Where plants and rocks touch the ground
  spots(trees.map((t) => [...t.at, t.r * 0.62]), colours.shade, 2.6);
  spots([...[...shrubs, ...boulders].map((p) => [...p.at, p.r * 0.8]), ...[...hedges, ...beds].map((p) => [...p.at, 0.62])], colours.shade, 0.9);
});
// The shade under the whole campus
export const paintUnder = (colours) => paint(0.6, ({ soft }) => soft([edge.ring], colours.shade, 34));

const at = top3d.attributes.position;
top3d.setAttribute("uv", new Float32BufferAttribute(Array.from({ length: at.count }, (_, i) => [(at.getX(i) - left + EDGE) / size[0], (-at.getZ(i) - bottom + EDGE) / size[1]]).flat(), 2));
export { top3d };
export const under = { size, at: [(left + right) / 2, -(bottom + top) / 2] };
