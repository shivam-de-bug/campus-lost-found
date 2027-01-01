// The greenery, court lines and campus wall as solid shapes, and the soft colours of the ground
import { BufferGeometry, CanvasTexture, Color, CylinderGeometry, Float32BufferAttribute, IcosahedronGeometry, Matrix4, Object3D, SRGBColorSpace, ShapeGeometry, Shape, Vector2 } from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { joints, lamps, marks, mown, parks, playGround, posts, shrubs, trees, walks, wallRuns } from "./landscape";
import { edge, places } from "./places";
import { prism } from "./solids";

const blob = (x, y, z, r, squash = 0.9) => new IcosahedronGeometry(r, 1).scale(1, squash, 1).translate(x, y, z);
const crown = mergeGeometries([blob(0, 0.66, 0, 0.72), blob(0.42, 0.42, 0.12, 0.5), blob(-0.34, 0.4, -0.3, 0.52), blob(-0.1, 0.38, 0.44, 0.46)]);
const trunk = new CylinderGeometry(0.1, 0.15, 1, 6).translate(0, 0.5, 0).toNonIndexed();
const bush = blob(0, 0.4, 0, 1, 0.75);

const holder = new Object3D();
const placed = (list, scaleOf, low = 0) => list.map((p) => {
  const [wide, high] = scaleOf(p);
  holder.position.set(p.at[0], typeof low === "function" ? low(p) : low, -p.at[1]);
  holder.rotation.set(0, p.turn, 0);
  holder.scale.set(wide, high, wide);
  holder.updateMatrix();
  return new Matrix4().copy(holder.matrix);
});
// Every plant is a little lighter or darker than the next
const tints = (list) => list.map(({ tone }) => new Color().setScalar(0.8 + tone * 0.32).lerp(new Color(1.12, 1.02, 0.72), tone > 0.75 ? 0.45 : 0));
export const greenery = [
  { colour: "trunk", geometry: trunk, at: placed(trees, (t) => [1.4, t.high * 0.45]) },
  ...[["tree", trees.filter((t) => t.tone <= 0.93)], ["bloom", trees.filter((t) => t.tone > 0.93)]].map(([colour, list]) => (
    { colour, geometry: crown, at: placed(list, (t) => [t.r, t.high * 0.62], (t) => t.high * 0.32), tints: colour === "tree" ? tints(list) : undefined })),
  { colour: "shrub", geometry: bush, at: placed(shrubs, (s) => [s.r, s.r]), tints: tints(shrubs) },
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
  return geometry;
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
  { colour: "mark", geometry: flat(marks.map((m) => strip(m, 0.22)), 0.26) },
  { colour: "joint", geometry: mergeGeometries([flat(joints.road.map((j) => strip(j, 0.14)), 0.46), flat(joints.footpath.map((j) => strip(j, 0.1)), 0.56)]) },
];
export const standing = [
  { colour: "fence", geometry: mergeGeometries([...wallRuns.map((r) => prism(strip(r, 0.4), 0, 1.7)), ...posts.map((p) => prism(post(p, 0.45), 0, 2.5))]) },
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
  soft(buildingRings, colours.shade, 7, 0.6);
});
// The shade under the whole campus
export const paintUnder = (colours) => paint(0.6, ({ soft }) => soft([edge.ring], colours.shade, 34));

export const top3d = new ShapeGeometry(new Shape(edge.ring.slice(0, -1).map(([x, y]) => new Vector2(x, y)))).rotateX(-Math.PI / 2).translate(0, 0.03, 0);
const at = top3d.attributes.position;
top3d.setAttribute("uv", new Float32BufferAttribute(Array.from({ length: at.count }, (_, i) => [(at.getX(i) - left + EDGE) / size[0], (-at.getZ(i) - bottom + EDGE) / size[1]]).flat(), 2));
export const under = { size, at: [(left + right) / 2, -(bottom + top) / 2] };
