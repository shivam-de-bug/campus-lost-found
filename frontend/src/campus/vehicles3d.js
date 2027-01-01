// Small models of vehicles and people, which look along x. White parts take the colour of each one (`PAINTS`).
import { BoxGeometry, BufferGeometry, Color, CylinderGeometry, Float32BufferAttribute, IcosahedronGeometry, LatheGeometry, Matrix4, Object3D, Quaternion, TorusGeometry, Vector2, Vector3 } from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { ELBOW, HIP, KNEE, SHOULDER } from "./gait";
import { levelAt } from "./levels";
import { part, takenBays } from "./parking";

const OWN = "#ffffff", DARK = "#23262b", GLASS = "#3c5563", METAL = "#9aa1a8", SKIN = "#a9714d", HAIR = "#1d1512", JEANS = "#35435f", SHOE = "#3b3d42";
export function painted(geometry, colour) {
  const g = geometry.index ? geometry.toNonIndexed() : geometry, c = new Color(colour);
  g.deleteAttribute("uv");
  g.setAttribute("color", new Float32BufferAttribute(Array.from({ length: g.attributes.position.count }, () => [c.r, c.g, c.b]).flat(), 3));
  return g;
}
const box = (colour, [long, high, wide], [x, y, z] = [0, 0, 0]) => painted(new BoxGeometry(long, high, wide).translate(x, y, z), colour);
const ball = (colour, r, x, y, z, [a, b, c] = [1, 1, 1]) => painted(new IcosahedronGeometry(r, 1).scale(a, b, c).translate(x, y, z), colour);
const limb = (colour, from, to, r) => {
  const a = new Vector3(...from), b = new Vector3(...to), way = b.clone().sub(a), long = way.length();
  return painted(new CylinderGeometry(r * 0.9, r, long, 6).applyQuaternion(new Quaternion().setFromUnitVectors(new Vector3(0, 1, 0), way.normalize())).translate(...a.add(b).multiplyScalar(0.5).toArray()), colour);
};
const wheel = (x, z, r, wide) => [painted(new CylinderGeometry(r, r, wide, 12).rotateX(Math.PI / 2).translate(x, r, z), DARK), painted(new CylinderGeometry(r * 0.5, r * 0.5, wide + 0.03, 8).rotateX(Math.PI / 2).translate(x, r, z), METAL)];
const tyre = (x, r) => painted(new TorusGeometry(r, 0.055, 5, 14).translate(x, r + 0.04, 0), DARK);
// A block with slanted front and back, `from` and `to` at the bottom and at the top
function wedge(colour, [x0, x1, y0], [x2, x3, y1], wide, narrow = wide) {
  const w = wide / 2, n = narrow / 2, low = [[x0, y0, -w], [x1, y0, -w], [x1, y0, w], [x0, y0, w]], top = [[x2, y1, -n], [x3, y1, -n], [x3, y1, n], [x2, y1, n]];
  const quads = [[top[3], top[2], top[1], top[0]], ...[0, 1, 2, 3].map((i) => [low[(i + 1) % 4], low[i], top[i], top[(i + 1) % 4]])], g = new BufferGeometry();
  g.setAttribute("position", new Float32BufferAttribute(quads.flatMap(([a, b, c, d]) => [a, b, c, a, c, d].flat()), 3));
  g.computeVertexNormals();
  return painted(g, colour);
}
const car = mergeGeometries([
  box(OWN, [3.9, 0.55, 1.7], [0, 0.62, 0]), wedge(GLASS, [-1.5, 1.05, 0.89], [-1.05, 0.4, 1.4], 1.6, 1.34), box(OWN, [1.5, 0.07, 1.36], [-0.33, 1.43, 0]),
  ...[-1.22, 1.22].flatMap((x) => [-0.76, 0.76].flatMap((z) => wheel(x, z, 0.33, 0.22))),
  ...[-0.6, 0.6].flatMap((z) => [box("#fff3c4", [0.06, 0.16, 0.34], [1.95, 0.7, z]), box("#c8302a", [0.06, 0.16, 0.3], [-1.95, 0.72, z])]), box(DARK, [3.96, 0.12, 1.72], [0, 0.36, 0]),
]);
const GREEN = "#1f8a4c", YELLOW = "#f6c32c";
const auto = mergeGeometries([ // the green and yellow three-wheeler
  box(GREEN, [1.5, 0.6, 1.3], [-0.45, 0.62, 0]), wedge(GREEN, [0.2, 1.25, 0.34], [0.3, 1.02, 0.98], 1.15, 0.9), wedge(GLASS, [0.72, 1, 0.98], [0.62, 0.74, 1.55], 1, 1),
  box(YELLOW, [1.95, 0.16, 1.32], [-0.25, 1.68, 0]), box(YELLOW, [0.1, 0.8, 1.28], [-1.17, 1.25, 0]), ...[-0.6, 0.6].flatMap((z) => [box(DARK, [0.06, 0.75, 0.06], [-0.3, 1.25, z]), box(DARK, [0.06, 0.75, 0.06], [0.66, 1.25, z * 0.85])]),
  box(DARK, [0.5, 0.5, 1.1], [-0.8, 1.1, 0]), ...wheel(-0.75, -0.6, 0.27, 0.14), ...wheel(-0.75, 0.6, 0.27, 0.14), ...wheel(0.98, 0, 0.27, 0.14),
  box("#8a7a5c", [0.3, 0.5, 0.42], [0.15, 1.1, 0]), ball(SKIN, 0.13, 0.17, 1.47, 0),
]);
const standingBike = [tyre(-0.68, 0.3), tyre(0.68, 0.3), box(DARK, [0.5, 0.34, 0.24], [0, 0.48, 0]), ball(OWN, 0.24, 0.2, 0.84, 0, [1.35, 0.7, 0.7]), box(DARK, [0.75, 0.12, 0.28], [-0.38, 0.84, 0]), limb(METAL, [0.68, 0.34, 0], [0.45, 1.05, 0], 0.05), limb(METAL, [0.45, 1.05, -0.34], [0.45, 1.05, 0.34], 0.035), box(OWN, [0.4, 0.14, 0.2], [-0.72, 0.76, 0]), ball("#fff3c4", 0.1, 0.6, 0.95, 0)];
const rider = (x, seat, hands, feet, helmet) => [
  limb(OWN, [x, seat, 0], [x + 0.16, seat + 0.55, 0], 0.17), ball(helmet || SKIN, helmet ? 0.17 : 0.135, x + 0.22, seat + 0.78, 0), ...(helmet ? [] : [ball(HAIR, 0.14, x + 0.19, seat + 0.83, 0, [1, 0.8, 1])]),
  ...[-1, 1].flatMap((s) => [limb(OWN, [x + 0.14, seat + 0.48, s * 0.18], [hands[0], hands[1], s * 0.28], 0.055), limb(JEANS, [x, seat + 0.02, s * 0.11], [x + 0.38, seat - 0.12, s * 0.17], 0.085), limb(JEANS, [x + 0.38, seat - 0.12, s * 0.17], [feet, 0.28, s * 0.17], 0.07)]),
];
const standingCycle = [tyre(-0.56, 0.32), tyre(0.56, 0.32), ...[[[-0.56, 0.36, 0], [-0.18, 0.85, 0]], [[-0.18, 0.85, 0], [0.4, 0.82, 0]], [[0.4, 0.82, 0], [0, 0.36, 0]], [[0, 0.36, 0], [-0.56, 0.36, 0]], [[0, 0.36, 0], [-0.18, 0.95, 0]], [[0.56, 0.36, 0], [0.38, 1, 0]]].map(([a, b]) => limb(OWN, a, b, 0.035)), box(DARK, [0.26, 0.07, 0.16], [-0.2, 0.97, 0]), limb(METAL, [0.38, 1, -0.26], [0.38, 1, 0.26], 0.03)];
// Somebody on foot, standing. `gait.js` moves the limbs: each part is marked with what it is and its side.
const mark = (kind, side, list) => list.map((g) => { g.setAttribute("piece", new Float32BufferAttribute(Array.from({ length: g.attributes.position.count }, () => [kind, side]).flat(), 2)); return g; });
const round = (colour, points, wide, deep) => painted(new LatheGeometry(points.map(([r, y]) => new Vector2(r, y)), 12).scale(deep, 1, wide), colour);
const body = [
  round(OWN, [[0, 0.9], [0.155, 0.92], [0.15, 1.08], [0.18, 1.3], [0.16, 1.41], [0.07, 1.47], [0, 1.47]], 1.12, 0.78), round(JEANS, [[0, 0.84], [0.13, 0.86], [0.155, 0.95], [0, 0.96]], 1.1, 0.82),
  limb(SKIN, [0, 1.42, 0], [0.02, 1.54, 0], 0.055), ball(SKIN, 0.125, 0.035, 1.64, 0, [0.95, 1.12, 0.9]), ball(HAIR, 0.135, 0.005, 1.685, 0, [1, 0.9, 0.98]), ball(SKIN, 0.03, 0.16, 1.63, 0),
];
const leg = (s) => [
  ...mark(1, s, [limb(JEANS, [0.01, HIP - 0.5 + 0.06, s * 0.085], [0, HIP, s * 0.085], 0.083), ball(JEANS, 0.07, 0.01, KNEE, s * 0.085)]),
  ...mark(2, s, [limb(JEANS, [-0.01, 0.1, s * 0.085], [0.01, KNEE, s * 0.085], 0.058), ball(SHOE, 0.1, 0.045, 0.055, s * 0.085, [1.45, 0.55, 0.62])]),
];
const arm = (s) => [
  ...mark(3, s, [limb(OWN, [0, ELBOW, s * 0.235], [0, SHOULDER - 0.02, s * 0.19], 0.056), ball(OWN, 0.07, 0, SHOULDER - 0.03, s * 0.185)]),
  ...mark(4, s, [limb(SKIN, [0, 0.9, s * 0.25], [0, ELBOW, s * 0.235], 0.04), ball(SKIN, 0.048, 0.005, 0.87, s * 0.25)]),
];
const person = mergeGeometries([...mark(0, 1, [...body, ball("#5b6470", 0.17, -0.19, 1.2, 0, [0.62, 1.25, 0.9])]), ...[1, -1].flatMap((s) => [...leg(s), ...arm(s)])]);
// The bag that the player carries on the back: `x` and `y` are where its bottom touches the back
const BAG = "#2d4a86", LID = "#213a6e", STRAP = "#e8c26a";
const backpack = (x, y) => [
  box(BAG, [0.2, 0.42, 0.36], [x - 0.11, y + 0.22, 0]), painted(new CylinderGeometry(0.11, 0.11, 0.35, 10).rotateX(Math.PI / 2).translate(x - 0.11, y + 0.43, 0), LID),
  box(LID, [0.07, 0.2, 0.26], [x - 0.24, y + 0.13, 0]), box(STRAP, [0.02, 0.03, 0.2], [x - 0.28, y + 0.19, 0]),
  ...[-1, 1].flatMap((s) => [limb(STRAP, [x + 0.02, y + 0.46, s * 0.12], [x + 0.3, y + 0.4, s * 0.12], 0.025), limb(STRAP, [x + 0.3, y + 0.4, s * 0.12], [x + 0.26, y + 0.08, s * 0.14], 0.022)]),
];
const hero = mergeGeometries([...mark(0, 1, [...body, ...backpack(-0.13, 0.98)]), ...[1, -1].flatMap((s) => [...leg(s), ...arm(s)])]);
// A guard in uniform on a chair behind a desk; they look along x
export const guardModel = mergeGeometries([
  ...mark(0, 1, [limb("#27415f", [-0.05, 0.5, 0], [0, 1.05, 0], 0.19), ball(SKIN, 0.13, 0.04, 1.27, 0, [0.95, 1.1, 0.9]), ball("#1c2f47", 0.15, 0.03, 1.36, 0, [1, 0.55, 1]), box("#1c2f47", [0.14, 0.03, 0.2], [0.17, 1.34, 0]), box("#d9b24a", [0.02, 0.06, 0.06], [0.175, 1.39, 0]),
    ...[-1, 1].flatMap((s) => [limb("#27415f", [0, 1, s * 0.2], [0.2, 0.82, s * 0.26], 0.06), limb(SKIN, [0.2, 0.82, s * 0.26], [0.46, 0.82, s * 0.14], 0.045), limb("#3a3d45", [-0.02, 0.5, s * 0.11], [0.38, 0.48, s * 0.12], 0.085), limb("#3a3d45", [0.38, 0.48, s * 0.12], [0.38, 0.05, s * 0.12], 0.065)]),
    box("#2b2f36", [0.48, 0.07, 0.5], [-0.05, 0.38, 0]), box("#2b2f36", [0.07, 0.6, 0.48], [-0.3, 0.72, 0]), ...[-1, 1].flatMap((x) => [-1, 1].map((z) => limb(METAL, [-0.05 + x * 0.2, 0, z * 0.2], [-0.05 + x * 0.2, 0.38, z * 0.2], 0.025))),
    box("#9a6a3c", [0.6, 0.06, 1.3], [0.72, 0.75, 0]), box("#83562e", [0.05, 0.7, 1.24], [0.98, 0.37, 0]), box("#83562e", [0.5, 0.7, 0.05], [0.74, 0.37, -0.6]), box("#83562e", [0.5, 0.7, 0.05], [0.74, 0.37, 0.6]),
    box("#f7f3e6", [0.26, 0.04, 0.36], [0.68, 0.8, 0.02]), box("#24507a", [0.1, 0.03, 0.14], [0.66, 0.8, 0.42])]),
]);
const CARTON = "#c69763", TAPE = "#e9d3a8";
const carton = (size, [x, y, z]) => [box(CARTON, size, [x, y, z]), box(TAPE, [size[0] + 0.01, size[1] + 0.01, 0.07], [x, y, z])];
// Delivery riders have a large box behind them, those on foot a parcel in front and a bag on the back. No real company.
const deliveryRider = mergeGeometries([...standingBike, ...rider(-0.1, 0.92, [0.45, 1.06], 0.1, "#2b2f36"), box(OWN, [0.62, 0.62, 0.62], [-0.72, 1.22, 0]), box(DARK, [0.64, 0.06, 0.64], [-0.72, 1.36, 0])]);
const courier = mergeGeometries([...mark(0, 1, [...body, box(OWN, [0.3, 0.5, 0.44], [-0.3, 1.2, 0]), ...carton([0.32, 0.28, 0.4], [0.36, 1.1, 0]), ball(OWN, 0.145, 0.025, 1.72, 0, [1.2, 0.6, 1]),
  ...[1, -1].flatMap((s) => [limb(OWN, [0, SHOULDER - 0.02, s * 0.19], [0.06, 1.12, s * 0.25], 0.056), limb(SKIN, [0.06, 1.12, s * 0.25], [0.36, 1.02, s * 0.22], 0.042)])]), ...leg(1), ...leg(-1)]);
// What is carried in the game
export const THINGS = {
  bottle: mergeGeometries([limb("#2f8fd0", [0, 0, 0], [0, 0.55, 0], 0.15), limb(DARK, [0, 0.55, 0], [0, 0.68, 0], 0.08)]),
  bag: mergeGeometries([box("#d1493c", [0.28, 0.6, 0.46], [0, 0.32, 0]), box("#a83328", [0.12, 0.3, 0.36], [0.18, 0.2, 0]), limb(DARK, [0, 0.62, -0.08], [0, 0.72, 0.08], 0.03)]),
  umbrella: mergeGeometries([painted(new CylinderGeometry(0.02, 0.5, 0.26, 8).translate(0, 0.72, 0), "#7c4fc0"), limb(DARK, [0, 0, 0], [0, 0.7, 0], 0.03)]),
  helmet: mergeGeometries([ball("#f0a92b", 0.3, 0, 0.28, 0, [1.1, 0.95, 0.95]), box(GLASS, [0.14, 0.18, 0.44], [0.25, 0.28, 0])]),
  parcel: mergeGeometries(carton([0.6, 0.46, 0.5], [0, 0.23, 0])),
};
export const MODELS = {
  car, auto, motorbike: mergeGeometries([...standingBike, ...rider(-0.28, 0.92, [0.45, 1.06], 0.05, "#2b2f36")]), cycle: mergeGeometries([...standingCycle, ...rider(-0.2, 1, [0.38, 1.02], 0.02)]),
  person, courier, rider: deliveryRider,
};
// The player's own: with the bag on the back where one can see them. `bagAt` is the opening of the bag.
export const PLAYERS = { foot: hero, cycle: mergeGeometries([MODELS.cycle, ...backpack(-0.28, 1.08)]), motorbike: mergeGeometries([MODELS.motorbike, ...backpack(-0.36, 1)]), auto, car };
export const bagAt = { foot: [-0.24, 1.48], cycle: [-0.39, 1.58], motorbike: [-0.47, 1.5] };
// What one sees of it when riding it: without the rider, the driver and the glass
export const COCKPITS = {
  cycle: mergeGeometries(standingCycle), motorbike: mergeGeometries(standingBike),
  auto: mergeGeometries([
    wedge(GREEN, [0.5, 1.25, 0.34], [0.62, 1.02, 0.98], 1.15, 0.95), box(YELLOW, [1.95, 0.12, 1.32], [-0.25, 1.72, 0]), box(DARK, [0.5, 0.05, 0.92], [0.72, 0.99, 0]), ...[-0.55, 0.55].map((z) => limb(DARK, [0.8, 0.95, z], [0.68, 1.68, z], 0.03)),
    limb(METAL, [0.55, 0.6, 0], [0.5, 1.06, 0], 0.03), limb(DARK, [0.5, 1.06, -0.32], [0.5, 1.06, 0.32], 0.028), ...wheel(0.98, 0, 0.27, 0.14),
  ]),
  car: mergeGeometries([
    box(OWN, [1.5, 0.55, 1.7], [1.2, 0.62, 0]), box(OWN, [1.5, 0.05, 1.36], [-0.33, 1.46, 0]), box(DARK, [0.34, 0.12, 1.56], [0.86, 0.91, 0]), ...[-1, 1].map((s) => limb(OWN, [1.02, 0.9, s * 0.78], [0.42, 1.45, s * 0.66], 0.035)),
    painted(new TorusGeometry(0.17, 0.02, 6, 20).rotateY(Math.PI / 2).rotateZ(0.5).translate(0.56, 0.98, 0.33), DARK), limb(DARK, [0.72, 0.9, 0.33], [0.56, 0.98, 0.33], 0.02),
  ]),
};
const colours = (...list) => list.map((c) => new Color(c));
export const PAINTS = {
  car: colours("#f4f4f2", "#f4f4f2", "#c9ced3", "#7d858c", "#b8322b", "#2f5f9e", "#3a3d42", "#8a5a3c"), auto: colours("#ffffff"), motorbike: colours("#c23a2e", "#2f5fa8", "#3c3f45", "#3c3f45", "#d9a02f"),
  cycle: colours("#3f7fc4", "#d8503f", "#3aa37a", "#e6b53c"), person: colours("#e5533d", "#3f7fd0", "#f4f1ea", "#f0b93a", "#57a773", "#8f63c0", "#e88ba6", "#4b5563", "#2aa6a6"),
  rider: colours("#e8702a", "#c9352f", "#2f6fc0", "#1f9a5f", "#7a4bb8"), courier: colours("#e8702a", "#2f6fc0", "#c9352f", "#d9a02f"),
};

// What stands in the bays: most of them are taken, by the same ones every time
const holder = new Object3D();
const stood = takenBays();
const parked = (list, geometry, paints) => ({
  colour: "flower", painted: true, geometry, tints: list.map(({ n }) => paints[Math.floor(part(n + 500) * paints.length)]),
  at: list.map(({ at, turn, n }) => {
    const way = part(n + 90) < 0.6 ? 0 : Math.PI, c = Math.cos(turn) * 1.2, s = Math.sin(turn) * 1.2;
    holder.rotation.order = "YZX"; holder.position.set(at[0], levelAt(at) + 0.12, -at[1]);
    holder.rotation.set(0, turn + way, Math.atan2(levelAt([at[0] + c, at[1] + s]) - levelAt([at[0] - c, at[1] - s]), 2.4) * (way ? -1 : 1)); holder.updateMatrix();
    return new Matrix4().copy(holder.matrix);
  }),
});
const cars = stood.filter((b) => b.kind === "car"), small = stood.filter((b) => b.kind === "bike");
export const parkedVehicles = [
  parked(cars.filter((b) => b.n % 11 !== 4), car, PAINTS.car), parked(cars.filter((b) => b.n % 11 === 4), auto, PAINTS.auto),
  parked(small.filter((b) => b.n % 5 < 3), mergeGeometries(standingBike), PAINTS.motorbike), parked(small.filter((b) => b.n % 5 > 2), mergeGeometries(standingCycle), PAINTS.cycle),
].filter((p) => p.at.length);
