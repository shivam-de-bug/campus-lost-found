// The greenery, court lines and campus wall as solid shapes, and the soft colours of the ground
import { BoxGeometry, BufferGeometry, CanvasTexture, Color, CylinderGeometry, DodecahedronGeometry, Float32BufferAttribute, ConeGeometry, IcosahedronGeometry, Matrix4, Mesh, Object3D, Raycaster, SRGBColorSpace, Vector3 } from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { PIECE, beds, boulders, hedges, joints, lamps, marks, mown, parks, playGround, posts, roundBeds, shrubs, slender, strips, trees, tufts, walks, wallRuns } from "./landscape";
import { climbs, levelAt } from "./levels";
import { edge, places } from "./places";
import { prism } from "./solids";
import { settle, top3d } from "./terrain3d";
import { plantation } from "./yards";

const blob = (x, y, z, r, squash = 0.9) => new IcosahedronGeometry(r, 1).scale(1, squash, 1).translate(x, y, z);
const crown = mergeGeometries([blob(0, 0.66, 0, 0.72), blob(0.42, 0.42, 0.12, 0.5), blob(-0.34, 0.4, -0.3, 0.52), blob(-0.1, 0.38, 0.44, 0.46)]);
const trunk = new CylinderGeometry(0.1, 0.15, 1, 6).translate(0, 0.5, 0).toNonIndexed();
const bush = blob(0, 0.4, 0, 1, 0.75);

// A rock with flat faces, and a tuft of grass: blades that lean outwards
const rock = new DodecahedronGeometry(1, 0).scale(1, 0.75, 0.85).rotateZ(0.3).translate(0, 0.25, 0);
const blades = new BufferGeometry();
blades.setAttribute("position", new Float32BufferAttribute(Array.from({ length: 7 }, (_, i) => {
  const w = i * 0.9, c = Math.cos(w), s = Math.sin(w), high = 0.5 + (i % 3) * 0.14;
  return [c * 0.06 - s * 0.07, 0, s * 0.06 + c * 0.07, c * 0.32, high, s * 0.32, c * 0.06 + s * 0.07, 0, s * 0.06 - c * 0.07];
}).flat(), 3));
blades.setAttribute("normal", new Float32BufferAttribute(Array.from({ length: 21 }, () => [0, 1, 0]).flat(), 3));
// A piece of hedge cut square, a little narrower at the top
const clipped = new BoxGeometry(PIECE + 0.04, 1.1, 0.95).toNonIndexed().translate(0, 0.35, 0);
for (let i = 0, p = clipped.attributes.position; i < p.count; i += 1) if (p.getY(i) > 0.5) p.setZ(i, p.getZ(i) * 0.86);
clipped.computeVertexNormals();
// Flowers in rows over a bed, and in rings over a round one
const flower = (x, z, n) => new IcosahedronGeometry(0.15 + (n % 3) * 0.02, 0).translate(x, 0.42 + (n % 4) * 0.035, z);
const rows = mergeGeometries(Array.from({ length: 15 }, (_, n) => flower(((n % 5) - 2) * 0.3 + (Math.floor(n / 5) % 2) * 0.1, (Math.floor(n / 5) - 1) * 0.29, n)));
const ringOf = (r, count) => Array.from({ length: count }, (_, n) => flower(r * Math.cos((n * 2 * Math.PI) / count), r * Math.sin((n * 2 * Math.PI) / count), n));
const low = new BoxGeometry(PIECE, 0.6, 1).toNonIndexed().translate(0, 0.05, 0), round = new CylinderGeometry(1.75, 1.85, 0.6, 20).toNonIndexed().translate(0, 0.05, 0);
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
// Where each tree is drawn, in the order of `trees`, for the monkeys that shake one
const isBloom = (t) => t.tone > 0.93, counted = { tree: 0, bloom: 0 };
export const trunkAt = placed(trees, (t) => [1.4, t.high * 0.45]);
const crowns = placed(trees, (t) => [t.r, t.high * 0.62], (t) => t.high * 0.32);
export const crownAt = trees.map((t, i) => { const name = isBloom(t) ? "bloom" : "tree"; counted[name] += 1; return { name, n: counted[name] - 1, at: crowns[i] }; });
export const crownTint = (i) => (crownAt[i].name === "tree" ? tints([trees[i]])[0] : new Color("#ffffff"));
export { bush as leafBall };
// Where something can sit on a tree: points on top of its leaves, { at, high, out }, `out` being the side of the tree it is on
let seatsOnCrown;
const seatsOf = new Map();
export function seatsIn(i) {
  if (!seatsOnCrown) {
    const mesh = new Mesh(crown), ray = new Raycaster(), down = new Vector3(0, -1, 0);
    seatsOnCrown = [[0.3, 5], [0.52, 9], [0.68, 10]].flatMap(([r, count]) => Array.from({ length: count }, (_, k) => {
      const w = (k * 6.283) / count + r;
      ray.set(new Vector3(r * Math.cos(w), 4, r * Math.sin(w)), down);
      const hit = ray.intersectObject(mesh)[0];
      return hit && hit.face.normal.y > 0.3 ? hit.point.clone() : null;
    })).filter(Boolean);
  }
  if (!seatsOf.has(i)) seatsOf.set(i, seatsOnCrown.map((p) => {
    const q = p.clone().applyMatrix4(crownAt[i].at), at = [q.x, -q.z], [x, y] = trees[i].at;
    return { at, high: q.y, out: Math.atan2(at[1] - y, at[0] - x), far: Math.hypot(p.x, p.z) };
  }));
  return seatsOf.get(i);
}
export const greenery = [
  { colour: "trunk", geometry: trunk, at: trunkAt },
  ...[["tree", trees.filter((t) => !isBloom(t))], ["bloom", trees.filter(isBloom)]].map(([colour, list]) => (
    { colour, geometry: crown, at: crownAt.filter((c) => c.name === colour).map((c) => c.at), tints: colour === "tree" ? tints(list) : undefined })),
  { colour: "shrub", geometry: new ConeGeometry(1, 1, 8).translate(0, 0.56, 0), at: placed(slender, (t) => [t.r, t.high]), tints: tints(slender) },
  { colour: "shrub", geometry: bush, at: placed(shrubs, (s) => [s.r, s.r]), tints: tints(shrubs) },
  { colour: "tuft", geometry: blades, at: placed(tufts, (s) => [s.r, s.r]), tints: tints(tufts), small: true },
  { colour: "boulder", geometry: rock, at: placed(boulders, (b) => [b.r, b.r * (0.7 + b.tone * 0.5)], (b) => -b.r * 0.15), tints: tints(boulders) },
  { colour: "shrub", geometry: clipped, at: placed(hedges, () => [1, 1], 0, true), tints: tints(hedges) },
  { colour: "shrub", geometry: low, at: placed(beds, () => [1, 1], 0, true), tints: tints(beds) },
  { colour: "flower", geometry: rows, at: placed(beds, () => [1, 1], 0, true), tints: petals(beds) },
  { colour: "shrub", geometry: round, at: placed(roundBeds, () => [1, 1]), tints: tints(roundBeds) },
  { colour: "flower", geometry: mergeGeometries([...ringOf(1.5, 26), ...ringOf(1.15, 20)]), at: placed(roundBeds, () => [1, 1]), tints: petals(roundBeds) },
  { colour: "flower", geometry: mergeGeometries([...ringOf(0.78, 14), ...ringOf(0.4, 7), flower(0, 0, 3)]), at: placed(roundBeds, () => [1, 1.15]), tints: petals(roundBeds, 2) },
  { colour: "frame", geometry: new CylinderGeometry(0.1, 0.14, 4.2, 5).translate(0, 2.1, 0), at: placed(lamps, () => [1, 1]) },
  { colour: "lamp", geometry: new IcosahedronGeometry(0.42, 1).translate(0, 4.4, 0), at: placed(lamps, () => [1, 1]) },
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
const post = ([x, y], half) => [[x - half, y - half], [x + half, y - half], [x + half, y + half], [x - half, y + half]];

export const groundDetails = [
  { colour: "sand", geometry: flat(playGround.flatMap((ring, n) => ring.slice(1).map((p, i) => [parks[n].at, ring[i], p, p])), 0.14) },
  { colour: "foot", geometry: flat(walks, 0.15) },
  { colour: "mown", geometry: flat(mown, 0.14) },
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
// Concrete stairs where a path goes down steeply, with a low wall on both sides
const TREAD = 0.4, HALF = 1.5;
const flights = climbs.flatMap((line) => line.slice(1).flatMap((b, i) => {
  const a = line[i], long = Math.hypot(b[0] - a[0], b[1] - a[1]), t = [(b[0] - a[0]) / long, (b[1] - a[1]) / long];
  const point = (s, v) => [a[0] + t[0] * s - t[1] * v, a[1] + t[1] * s + t[0] * v], box = (s, v0, v1) => [point(s, v0), point(s + TREAD, v0), point(s + TREAD, v1), point(s, v1)];
  return Array.from({ length: Math.floor(long / TREAD) }, (_, n) => n * TREAD).flatMap((s) => {
    const heights = [levelAt(point(s, 0)), levelAt(point(s + TREAD, 0))], [under, over] = [Math.min(...heights), Math.max(...heights)];
    if (over - under < 0.045) return [];
    return [prism(box(s, -HALF, HALF), under - 0.6, over + 0.5), ...[-1, 1].map((w) => prism(box(s, ...[w * HALF, w * (HALF + 0.3)].sort((p, q) => p - q)), under - 1, over + 1))];
  });
}));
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
  draw({ pen, canvas, soft });
  const texture = new CanvasTexture(canvas);
  texture.colorSpace = SRGBColorSpace;
  texture.anisotropy = 4;
  return texture;
}

const buildingRings = places.filter((p) => p.kind === "building").flatMap((p) => (p.wing ? [p.ring, p.wing] : [p.ring]));
// Lawn between the buildings, paving around them, and a soft shade where they meet the ground
export const paintGround = (colours, scale) => paint(scale, ({ pen, canvas, soft }) => {
  pen.fillStyle = colours.lawn;
  pen.fillRect(0, 0, canvas.width, canvas.height);
  soft(buildingRings, colours.land, 3, 5);
  soft(places.filter((p) => p.ring && ["court", "sand", "paved"].includes(p.kind)).map((p) => p.ring), colours.land, 2, 1.6);
  if (plantation) soft([plantation], colours.garden, 1.5);
  soft(buildingRings, colours.shade, 7, 0.6);
});
// The shade under the whole campus
export const paintUnder = (colours) => paint(0.6, ({ soft }) => soft([edge.ring], colours.shade, 34));

const at = top3d.attributes.position;
top3d.setAttribute("uv", new Float32BufferAttribute(Array.from({ length: at.count }, (_, i) => [(at.getX(i) - left + EDGE) / size[0], (-at.getZ(i) - bottom + EDGE) / size[1]]).flat(), 2));
export { top3d };
export const under = { size, at: [(left + right) / 2, -(bottom + top) / 2] };
