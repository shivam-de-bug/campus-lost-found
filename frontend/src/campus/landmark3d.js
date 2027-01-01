// The IIITD sign in 3D: tall letters on a round stepped planter, after the project owner's photograph.
// Sizes and heights, in metres, are estimates.
import { Color, CylinderGeometry, EdgesGeometry, ExtrudeGeometry, Float32BufferAttribute, Matrix4, Path, Shape, Vector3 } from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { sign } from "./landscape";

const [X, Y] = sign.at, { tiers, step, kerb } = sign, TOP = 0.2 + tiers.length * step;
const disc = (r, low, high, sides = 40) => new CylinderGeometry(r, r, high - low, sides).toNonIndexed().translate(X, (low + high) / 2, -Y);

// The letters as they look from the front, measured in the photograph: across from the middle, and up from the planter
const HIGH = 5.6, UNIT = HIGH / 350;
const shape = (points) => new Shape().setFromPoints(points.map(([x, y]) => ({ x: (x - 825) * UNIT, y: (1040 - y) * UNIT })));
const box = (x0, x1) => shape([[x0, 1040], [x1, 1040], [x1, 685], [x0, 685]]);
const curve = (rx, ry, from, to) => Array.from({ length: 21 }, (_, i) => { const w = ((from + ((to - from) * i) / 20) * Math.PI) / 180; return [1002 + rx * Math.cos(w), 866 - ry * Math.sin(w)]; });
const letters = [
  [box(483, 570), "#747d8a", "#747d8a"], [box(590, 677), "#666e7b", "#666e7b"], [box(711, 798), "#454b52", "#454b52"],
  [shape([[833, 1040], [920, 1040], [920, 760], [992, 760], [992, 685], [833, 685]]), "#2f3439", "#2f3439"],
  [shape([...curve(166, 174, 80, -90), [946, 1040], [946, 970], ...curve(84, 104, -90, 78)]), "#2b9fd0", "#22a892"], // the D has no upright
];
// From the plane of the letters onto the campus: across, up and towards the reader
const out = new Vector3(sign.facing[0], 0, -sign.facing[1]), up = new Vector3(0, 1, 0);
const stand = new Matrix4().makeBasis(up.clone().cross(out), up, out).setPosition(X, TOP, -Y);
const words = letters.map(([s, low, high]) => {
  const g = new ExtrudeGeometry(s, { depth: 0.5, bevelEnabled: false }).translate(0, 0, -0.25), at = g.attributes.position, [a, b] = [new Color(low), new Color(high)];
  g.setAttribute("color", new Float32BufferAttribute(Array.from({ length: at.count }, (_, i) => a.clone().lerp(b, Math.min(1, Math.max(0, at.getY(i) / HIGH))).toArray()).flat(), 3));
  return g.applyMatrix4(stand);
});

// The plants: where each one is, [x, y] on the campus and the height above the ground of the sign. `landscape3d.js` draws them.
const ring = (r, count, size, high) => Array.from({ length: count }, (_, i) => {
  const w = (i * 2 * Math.PI) / count, far = r + 0.18 * Math.sin(i * 2.4), s = size * (1 + 0.25 * Math.sin(i * 1.7));
  return { at: [X + far * Math.cos(w), Y + far * Math.sin(w)], r: s, high, tone: (i * 0.37) % 0.7, turn: i * 2.4 };
});
// A flat ring around the middle
function band(r, wide, low, high) {
  const shape = new Shape().absarc(0, 0, r, 0, Math.PI * 2);
  shape.holes.push(new Path().absarc(0, 0, r - wide, 0, Math.PI * 2));
  return new ExtrudeGeometry(shape, { depth: high - low, bevelEnabled: false, curveSegments: 24 }).rotateX(-Math.PI / 2).translate(X, low, -Y);
}

const make = (colour, geometry, lines) => ({ colour, geometry, edges: lines && new EdgesGeometry(geometry, 30) });
export const landmark = [
  make("redstone", mergeGeometries([
    ...tiers.map((r, i) => disc(r, 0.2, 0.2 + (i + 1) * step - 0.08)),
    band(kerb, 0.35, 0.2, 0.55),
  ])),
  make("cream", mergeGeometries(tiers.map((r, i) => band(r + 0.05, 0.16, 0.2 + (i + 1) * step - 0.1, 0.2 + (i + 1) * step)))), // pale edges of the steps
  make("garden", mergeGeometries([disc(kerb - 0.35, 0.2, 0.3), disc(tiers.at(-1) - 0.25, TOP - 0.05, TOP + 0.05)])),
  make("sign", mergeGeometries(words), true),
];
const edge = (tiers[0] + kerb - 0.35) / 2;
export const signPlants = { bushes: [...ring(tiers.at(-1) - 0.7, 34, 0.42, TOP + 0.2), ...ring(edge, 46, 0.38, 0.5)], marigolds: [...ring(edge + 0.1, 62, 0.19, 0.85), ...ring(tiers.at(-1) - 0.6, 20, 0.16, TOP + 0.55)] };
// `turn` is the turn of the map from which the letters are read from the front
export const signSpot = { at: sign.at, high: TOP + HIGH + 2.6, turn: Math.atan2(sign.facing[0], -sign.facing[1]) };
