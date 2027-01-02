// Small models of vehicles and people, which look along x. White parts take the colour of each one (`PAINTS`).
import { Color, Float32BufferAttribute, Matrix4, Object3D } from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { coarse } from "./coarse";
import { levelAt } from "./levels";
import { part, takenBays } from "./parking";
import { backpackOf, cartonOf, athletes, courier, hero, riderOf, staff, students } from "./people3d";
import { shapesOf } from "./shapes3d";

export { guardModel } from "./people3d";
export { painted } from "./shapes3d";

const OWN = "#ffffff", DARK = "#23262b", RUBBER = "#1b1c1f", GLASS = "#3f5b69", METAL = "#9aa1a8", CHROME = "#cfd4d8", LIGHT = "#fff3c4", RED = "#c8302a", GREEN = "#1f8a4c", YELLOW = "#f6c32c";
const weak = navigator.hardwareConcurrency <= 4 || navigator.deviceMemory <= 4;
const best = shapesOf(weak ? 0.5 : 0.75), many = shapesOf(weak ? 0.27 : 0.33);
const sides = (make) => [1, -1].flatMap(make);

// Marks the parts of a wheel with its middle and radius, so that `gait.js` can turn it
const rolls = (x, y, r, list) => list.map((g) => { g.setAttribute("wheel", new Float32BufferAttribute(Array.from({ length: g.attributes.position.count }, () => [x, y, r, 0]).flat(), 4)); return g; });
const LAMPS = [LIGHT, RED].map((c) => new Color(c));
// One geometry of all parts. Those in the colour of a lamp shine in the evening.
const joined = (list) => mergeGeometries(list.map((g) => {
  if (g.attributes.wheel) return g;
  const c = g.attributes.color, isLamp = LAMPS.some((l) => Math.abs(l.r - c.getX(0)) + Math.abs(l.g - c.getY(0)) + Math.abs(l.b - c.getZ(0)) < 0.01) ? 1 : 0;
  g.setAttribute("wheel", new Float32BufferAttribute(Array.from({ length: c.count }, () => [0, 0, 0, isLamp]).flat(), 4));
  return g;
}));

// A wheel with its rim, which shows on the side `z` points to
const wheel = (s, x, z, r, wide) => {
  const out = Math.sign(z || 1), face = z + out * wide * 0.5;
  return rolls(x, r, r, [s.ring(RUBBER, r - wide * 0.33, wide * 0.42, [x, r, z], [1, 1, 1.15]), s.disc(DARK, r - wide * 0.42, wide * 0.72, [x, r, z]), s.ring(CHROME, r * 0.58, 0.022, [x, r, face - out * 0.014], [1, 1, 0.7]), ...Array.from({ length: 5 }, (_, i) => { const w = i * 1.2566; return s.limb(CHROME, [x, r, face], [x + Math.cos(w) * r * 0.55, r + Math.sin(w) * r * 0.55, face - out * 0.01], 0.032, 0.024, s.fine > 0.4); }), s.ball(METAL, 0.045, x, r, face, [1, 1, 0.5])]);
};
const carOf = (s) => joined([
  // Body: x, lowest, highest, half width below and above, squareness
  s.hull(OWN, [[-1.99, 0.42, 0.72, 0.6, 0.58, 3.2], [-1.93, 0.34, 0.88, 0.74, 0.7, 4], [-1.7, 0.3, 0.965, 0.83, 0.78, 5], [-1.1, 0.27, 0.97, 0.86, 0.82, 5.5], [0, 0.27, 0.95, 0.87, 0.83, 5.5], [0.85, 0.27, 0.93, 0.86, 0.8, 5.5], [1.45, 0.29, 0.85, 0.84, 0.74, 5], [1.82, 0.32, 0.76, 0.76, 0.66, 4.2], [1.98, 0.38, 0.64, 0.6, 0.54, 3.2]], 3),
  // The windows, and the roof with its pillars over them
  s.hull(GLASS, [[-1.72, 0.86, 0.95, 0.66, 0.6, 4], [-1.3, 0.86, 1.25, 0.74, 0.62, 4.5], [-0.85, 0.86, 1.42, 0.77, 0.62, 4.5], [0, 0.86, 1.445, 0.78, 0.63, 4.5], [0.38, 0.86, 1.36, 0.77, 0.63, 4.5], [0.8, 0.86, 1.1, 0.75, 0.66, 4.5], [1.12, 0.84, 0.92, 0.68, 0.64, 4]], 3),
  s.hull(OWN, [[-1.16, 1.3, 1.345, 0.5, 0.48, 3], [-0.95, 1.36, 1.425, 0.6, 0.55, 3.4], [-0.4, 1.4, 1.475, 0.645, 0.57, 3.6], [0.1, 1.4, 1.46, 0.64, 0.56, 3.6], [0.34, 1.355, 1.395, 0.55, 0.52, 3]], 3),
  ...sides((z) => [s.tube(OWN, [[0.34, 1.37, z * 0.62], [0.68, 1.16, z * 0.685], [1.04, 0.92, z * 0.72]], 0.032, 8), s.tube(OWN, [[-0.28, 1.42, z * 0.638], [-0.3, 1.15, z * 0.735], [-0.31, 0.93, z * 0.79]], 0.03, 6), s.tube(OWN, [[-1.06, 1.37, z * 0.6], [-1.38, 1.18, z * 0.67], [-1.62, 0.95, z * 0.7]], 0.045, 8),
    s.tube(OWN, [[-1.06, 1.37, z * 0.6], [-0.4, 1.425, z * 0.64], [0.34, 1.37, z * 0.62]], 0.03, 8),
    ...[-1.22, 1.22].map((x) => s.disc(RUBBER, 0.405, 0.04, [x, 0.36, z * 0.85])), ...[-1.22, 1.22].flatMap((x) => wheel(s, x, z * 0.79, 0.335, 0.2)),
    s.block(OWN, [0.1, 0.11, 0.17], [0.78, 1.0, z * 0.95], 3.5), s.limb(CHROME, [-0.2, 0.84, z * 0.855], [-0.05, 0.84, z * 0.855], 0.014, 0.014), s.limb(CHROME, [-0.95, 0.84, z * 0.85], [-0.8, 0.84, z * 0.85], 0.014, 0.014),
    s.ball(LIGHT, 0.14, 1.84, 0.645, z * 0.53, [0.75, 0.5, 1.15]), s.ball(RED, 0.12, -1.9, 0.77, z * 0.58, [0.55, 0.62, 1.2]), s.ball("#ffd9a0", 0.055, 1.9, 0.44, z * 0.52, [0.6, 0.8, 1]),
    s.limb(DARK, [-0.82, 0.31, z * 0.855], [0.82, 0.31, z * 0.855], 0.035, 0.035)]),
  s.block(DARK, [0.05, 0.12, 0.72], [1.965, 0.56, 0], 4), s.block(DARK, [0.06, 0.1, 1.1], [1.95, 0.38, 0], 4), s.block(DARK, [0.06, 0.12, 1.1], [-1.965, 0.4, 0], 4), s.box("#f3f1ea", [0.02, 0.1, 0.44], [2.0, 0.46, 0]), s.box("#f3f1ea", [0.02, 0.1, 0.44], [-2.0, 0.6, 0]), s.ball(METAL, 0.05, 1.995, 0.6, 0, [0.4, 1, 1]),
]);
// Letters on the side of a vehicle, from strokes on a field that is 1 high
const STROKES = { I: [[0, 0, 0, 1]], T: [[0, 1, 0.56, 1], [0.28, 0, 0.28, 1]], D: [[0, 0, 0, 1], [0, 1, 0.34, 1], [0.34, 1, 0.54, 0.74], [0.54, 0.74, 0.54, 0.26], [0.54, 0.26, 0.34, 0], [0.34, 0, 0, 0]],
  C: [[0.55, 0.85, 0.36, 1], [0.36, 1, 0.18, 1], [0.18, 1, 0, 0.76], [0, 0.76, 0, 0.24], [0, 0.24, 0.18, 0], [0.18, 0, 0.36, 0], [0.36, 0, 0.55, 0.15]], A: [[0, 0, 0.29, 1], [0.29, 1, 0.58, 0], [0.12, 0.34, 0.46, 0.34]],
  B: [[0, 0, 0, 1], [0, 1, 0.34, 1], [0.34, 1, 0.46, 0.76], [0.46, 0.76, 0.34, 0.53], [0, 0.53, 0.34, 0.53], [0.34, 0.53, 0.52, 0.27], [0.52, 0.27, 0.34, 0], [0.34, 0, 0, 0]] };
function written(s, text, z, high = 0.17) {
  const widths = [...text].map((t) => (t === " " ? 0.45 : t === "I" ? 0.3 : 0.86)), long = (widths.reduce((a, b) => a + b) - 0.3) * high;
  let at = -long / 2;
  return [...text].flatMap((t, i) => { const x0 = at; at += widths[i] * high; return (STROKES[t] || []).map(([a, b, c, d]) => s.limb("#fdfdfb", [(x0 + a * high) * z - 0.15, 0.635 + b * high, z * 0.921], [(x0 + c * high) * z - 0.15, 0.635 + d * high, z * 0.921], 0.014, 0.014)); });
}
// The college's cab: a white 7-seater, longer and higher than a car, with yellow plates. Made up, as no photo of it is at hand.
const cabOf = (s) => joined([
  s.hull(OWN, [[-2.28, 0.44, 0.9, 0.66, 0.64, 3.4], [-2.22, 0.35, 1.02, 0.8, 0.76, 4.5], [-1.95, 0.3, 1.06, 0.88, 0.84, 5.5], [0, 0.28, 1.04, 0.91, 0.87, 5.5], [1.05, 0.28, 1.02, 0.9, 0.85, 5.5], [1.75, 0.3, 0.97, 0.88, 0.8, 5], [2.15, 0.33, 0.88, 0.8, 0.72, 4.2], [2.29, 0.4, 0.74, 0.64, 0.58, 3.2]], 3),
  s.hull(GLASS, [[-2.2, 0.94, 1.1, 0.72, 0.68, 4.5], [-2.02, 0.94, 1.6, 0.78, 0.67, 5], [-1.5, 0.94, 1.7, 0.81, 0.67, 5], [0.3, 0.94, 1.7, 0.82, 0.68, 5], [0.7, 0.94, 1.6, 0.81, 0.68, 4.5], [1.15, 0.94, 1.25, 0.79, 0.7, 4.5], [1.5, 0.92, 1.01, 0.72, 0.68, 4]], 3),
  s.hull(OWN, [[-2.06, 1.56, 1.63, 0.58, 0.54, 3.4], [-1.85, 1.63, 1.72, 0.68, 0.62, 4], [-0.5, 1.66, 1.76, 0.7, 0.62, 4], [0.3, 1.66, 1.74, 0.69, 0.61, 4], [0.64, 1.6, 1.65, 0.6, 0.56, 3]], 3),
  ...sides((z) => [s.tube(OWN, [[0.62, 1.62, z * 0.67], [1.0, 1.37, z * 0.735], [1.42, 1.0, z * 0.76]], 0.034, 8), ...[-0.15, -1.15].map((x) => s.tube(OWN, [[x + 0.02, 1.68, z * 0.69], [x, 1.35, z * 0.785], [x - 0.01, 1.0, z * 0.84]], 0.034, 6)), s.tube(OWN, [[-1.98, 1.6, z * 0.65], [-2.1, 1.35, z * 0.72], [-2.18, 1.02, z * 0.75]], 0.06, 8), s.tube(OWN, [[-1.98, 1.62, z * 0.66], [-0.6, 1.7, z * 0.69], [0.62, 1.62, z * 0.67]], 0.034, 8),
    s.limb(METAL, [-1.7, 1.8, z * 0.58], [0.15, 1.8, z * 0.58], 0.022, 0.022), ...[-1.6, 0.05].map((x) => s.limb(METAL, [x, 1.7, z * 0.58], [x, 1.8, z * 0.58], 0.02, 0.02, false)), // roof rails
    ...[-1.35, 1.35].map((x) => s.disc(RUBBER, 0.42, 0.04, [x, 0.37, z * 0.89])), ...[-1.35, 1.35].flatMap((x) => wheel(s, x, z * 0.82, 0.35, 0.21)),
    s.box("#0f9a7e", [3.3, 0.27, 0.03], [-0.15, 0.72, z * 0.905]), ...written(s, "IIITD CAB", z), s.block(OWN, [0.11, 0.13, 0.18], [1.05, 1.1, z * 1.0], 3.5), ...[-1.05, -0.05].map((x) => s.limb(CHROME, [x, 0.91, z * 0.895], [x + 0.16, 0.91, z * 0.895], 0.014, 0.014)),
    s.ball(LIGHT, 0.15, 2.14, 0.76, z * 0.58, [0.75, 0.55, 1.15]), s.ball(RED, 0.13, -2.2, 0.98, z * 0.66, [0.5, 1.2, 0.7]), s.limb(DARK, [-0.9, 0.32, z * 0.89], [0.9, 0.32, z * 0.89], 0.04, 0.04)]),
  s.block(DARK, [0.06, 0.16, 0.86], [2.27, 0.68, 0], 4), s.block(DARK, [0.07, 0.11, 1.2], [2.25, 0.42, 0], 4), s.block(DARK, [0.07, 0.13, 1.2], [-2.25, 0.43, 0], 4), s.box("#f4c430", [0.02, 0.11, 0.46], [2.31, 0.5, 0]), s.box("#f4c430", [0.02, 0.11, 0.46], [-2.295, 0.68, 0]),
]);
const autoOf = (s) => joined([ // the green and yellow three-wheeler
  s.hull(GREEN, [[-1.3, 0.42, 0.86, 0.56, 0.54, 4], [-1.22, 0.34, 0.95, 0.63, 0.6, 5], [-0.6, 0.31, 0.95, 0.66, 0.62, 5.5], [0.12, 0.31, 0.72, 0.64, 0.6, 5], [0.3, 0.31, 0.52, 0.58, 0.52, 5], [0.62, 0.31, 0.5, 0.5, 0.46, 5]], 3),
  s.hull(GREEN, [[0.58, 0.36, 0.98, 0.5, 0.52, 4.5], [0.78, 0.36, 1.0, 0.5, 0.5, 4], [1.02, 0.42, 0.92, 0.38, 0.38, 3.2], [1.2, 0.52, 0.8, 0.2, 0.2, 2.6]], 3), s.hull(GREEN, [[0.74, 0.4, 0.58, 0.16, 0.12, 3], [1.0, 0.46, 0.66, 0.17, 0.12, 3], [1.26, 0.42, 0.6, 0.15, 0.1, 3], [1.36, 0.36, 0.44, 0.08, 0.06, 3]], 2),
  s.hull(YELLOW, [[-1.3, 1.5, 1.62, 0.5, 0.44, 3], [-1.18, 1.52, 1.76, 0.63, 0.52, 3.6], [-0.4, 1.6, 1.83, 0.67, 0.54, 3.6], [0.4, 1.58, 1.79, 0.63, 0.5, 3.6], [0.74, 1.54, 1.66, 0.5, 0.44, 3]], 3), s.hull(YELLOW, [[-1.31, 0.88, 1.6, 0.52, 0.48, 4], [-1.24, 0.86, 1.68, 0.62, 0.56, 5], [-1.14, 0.86, 1.68, 0.62, 0.56, 5]], 2),
  s.hull(GLASS, [[0.6, 1.5, 1.57, 0.47, 0.45, 4], [0.68, 1.22, 1.5, 0.48, 0.46, 5], [0.8, 0.97, 1.16, 0.48, 0.47, 5], [0.84, 0.95, 0.99, 0.46, 0.46, 4]], 3),
  ...sides((z) => [s.tube(DARK, [[0.6, 1.58, z * 0.52], [0.72, 1.3, z * 0.525], [0.84, 0.97, z * 0.5]], 0.028, 6), s.limb(DARK, [-0.28, 0.9, z * 0.6], [-0.28, 1.62, z * 0.57], 0.024, 0.024, false), s.tube(CHROME, [[-0.28, 1.1, z * 0.61], [-0.7, 1.14, z * 0.63], [-1.12, 1.1, z * 0.62]], 0.018, 6),
    ...wheel(s, -0.78, z * 0.6, 0.275, 0.13), s.ball(RED, 0.06, -1.29, 0.78, z * 0.42, [0.5, 1, 1]), s.tube(DARK, [[0.84, 1.1, z * 0.49], [0.93, 1.16, z * 0.6], [0.92, 1.2, z * 0.64]], 0.01, 5), s.ball(DARK, 0.06, 0.91, 1.25, z * 0.65, [0.3, 1.1, 0.8])]),
  ...wheel(s, 1.03, 0.001, 0.27, 0.12), s.ball(LIGHT, 0.105, 1.16, 0.84, 0, [0.6, 1, 1]), s.ring(CHROME, 0.1, 0.014, [1.18, 0.84, 0], [1, 1, 1], Math.PI / 2), s.box("#f3f1ea", [0.02, 0.1, 0.34], [-1.315, 0.56, 0]),
  s.block("#2c2f34", [0.5, 0.2, 1.06], [-0.8, 1.0, 0], 4), s.block("#2c2f34", [0.15, 0.52, 1.06], [-1.08, 1.26, 0], 4), s.block("#2c2f34", [0.34, 0.16, 0.6], [0.05, 0.73, 0], 4),
  s.limb(METAL, [0.66, 0.9, 0], [0.5, 1.12, 0], 0.025, 0.025, false), s.limb(DARK, [0.5, 1.13, -0.22], [0.5, 1.13, 0.22], 0.02, 0.02), ...riderOf(s, { x: 0.02, seat: 0.8, hands: [0.48, 1.13, 0.17], feet: 0.46, skin: "#8f5d3f" }).map((g) => whiteTo(g, "#a89468")),
]);
// The driver of an auto keeps the colour of the uniform
function whiteTo(g, colour) {
  const c = g.attributes.color, own = new Color(colour);
  for (let i = 0; i < c.count; i += 1) if (Math.min(c.getX(i), c.getY(i), c.getZ(i)) > 0.99) c.setXYZ(i, own.r, own.g, own.b);
  return g;
}
const spokes = (s, x, r, count) => Array.from({ length: count }, (_, i) => { const w = (i * Math.PI) / count; return s.limb(METAL, [x - Math.cos(w) * r, r + 0.045 - Math.sin(w) * r, 0], [x + Math.cos(w) * r, r + 0.045 + Math.sin(w) * r, 0], s.fine > 0.4 ? 0.005 : 0.009, s.fine > 0.4 ? 0.005 : 0.009, false); });
const bikeOf = (s) => [
  ...[-0.68, 0.68].flatMap((x) => rolls(x, 0.345, 0.352, [s.ring(RUBBER, 0.29, 0.062, [x, 0.345, 0]), s.ring(CHROME, 0.225, 0.018, [x, 0.345, 0]), s.disc(METAL, 0.06, 0.13, [x, 0.345, 0]), s.disc(CHROME, 0.115, 0.02, [x, 0.345, 0.05]), ...spokes(s, x, 0.225, 5).map((g) => g.translate(0, 0.075, 0))])),
  s.hull(OWN, [[-0.16, 0.8, 0.9, 0.07, 0.05, 2.6], [-0.05, 0.76, 0.97, 0.13, 0.1, 2.8], [0.16, 0.74, 1.01, 0.165, 0.13, 2.8], [0.32, 0.76, 0.98, 0.15, 0.11, 2.6], [0.42, 0.82, 0.92, 0.08, 0.06, 2.4]], 3), // tank
  s.hull("#2c2f34", [[-0.78, 0.86, 0.93, 0.06, 0.05, 3], [-0.66, 0.84, 0.95, 0.12, 0.11, 3.4], [-0.4, 0.8, 0.9, 0.135, 0.125, 3.6], [-0.18, 0.78, 0.88, 0.11, 0.1, 3.4], [-0.1, 0.8, 0.86, 0.07, 0.06, 3]], 3), // seat
  s.hull(OWN, [[-0.9, 0.84, 0.89, 0.03, 0.03, 3], [-0.76, 0.72, 0.87, 0.075, 0.08, 3], [-0.5, 0.64, 0.83, 0.1, 0.11, 3], [-0.24, 0.62, 0.8, 0.1, 0.1, 3]], 2), s.ball(RED, 0.045, -0.9, 0.84, 0, [0.6, 0.8, 1.3]),
  s.block("#3a3d43", [0.34, 0.26, 0.24], [0.08, 0.44, 0], 4), ...[0, 1, 2, 3].map((i) => s.block(METAL, [0.23, 0.02, 0.24], [0.1, 0.6 + i * 0.04, 0], 4)), s.disc(CHROME, 0.085, 0.27, [0.03, 0.43, 0]), // engine
  s.tube(CHROME, [[0.2, 0.62, 0.08], [0.34, 0.5, 0.11], [0.2, 0.27, 0.14], [-0.2, 0.26, 0.16], [-0.5, 0.33, 0.17]], 0.026, 14), s.limb(CHROME, [-0.42, 0.315, 0.17], [-0.88, 0.45, 0.18], 0.042, 0.05),
  s.tube(DARK, [[0.46, 0.92, 0], [0.36, 0.66, 0], [0.26, 0.34, 0], [-0.1, 0.3, 0], [-0.2, 0.62, 0]], 0.026, 12), ...sides((z) => [s.limb(DARK, [-0.1, 0.36, z * 0.07], [-0.68, 0.345, z * 0.09], 0.022, 0.02), s.limb(METAL, [-0.68, 0.36, z * 0.1], [-0.46, 0.74, z * 0.1], 0.022, 0.026), s.limb(CHROME, [0.68, 0.345, z * 0.085], [0.47, 0.98, z * 0.085], 0.024, 0.028), s.limb(DARK, [-0.02, 0.28, z * 0.1], [-0.02, 0.28, z * 0.24], 0.016, 0.016),
    s.tube(METAL, [[0.45, 1.02, z * 0.05], [0.44, 1.08, z * 0.18], [0.38, 1.07, z * 0.36]], 0.0145, 8), s.limb(DARK, [0.41, 1.075, z * 0.27], [0.38, 1.07, z * 0.37], 0.02, 0.02), s.limb(METAL, [0.43, 1.08, z * 0.24], [0.43, 1.22, z * 0.31], 0.007, 0.007), s.ball(DARK, 0.05, 0.43, 1.25, z * 0.32, [0.3, 0.75, 1.1]), s.ball("#f2a33a", 0.026, 0.52, 0.94, z * 0.15)]),
  s.hull(OWN, [[0.4, 0.66, 0.69, 0.05, 0.04, 3], [0.52, 0.7, 0.745, 0.07, 0.05, 3], [0.7, 0.71, 0.755, 0.07, 0.05, 3], [0.88, 0.64, 0.685, 0.065, 0.045, 3], [0.97, 0.56, 0.58, 0.04, 0.03, 3]], 2), s.ball(DARK, 0.11, 0.53, 0.96, 0, [0.85, 1, 1]), s.ball(LIGHT, 0.092, 0.565, 0.96, 0, [0.8, 1, 1]), s.box("#f3f1ea", [0.015, 0.09, 0.18], [-0.945, 0.7, 0]),
];
const cycleOf = (s) => [
  ...[-0.56, 0.56].flatMap((x) => rolls(x, 0.365, 0.349, [s.ring(RUBBER, 0.325, 0.024, [x, 0.365, 0]), s.ring(CHROME, 0.3, 0.012, [x, 0.365, 0]), s.disc(METAL, 0.028, 0.09, [x, 0.365, 0], 12), ...spokes(s, x, 0.3, 7).map((g) => g.translate(0, 0.02, 0))])),
  ...[[[-0.18, 0.86, 0], [0.4, 0.83, 0]], [[0.415, 0.78, 0], [0, 0.34, 0]], [[0, 0.34, 0], [-0.2, 0.93, 0]], [[0.4, 0.9, 0], [0.425, 0.74, 0]]].map(([a, b]) => s.limb(OWN, a, b, 0.023, 0.023)),
  ...sides((z) => [s.limb(OWN, [0, 0.34, z * 0.03], [-0.56, 0.365, z * 0.045], 0.0125, 0.0125), s.limb(OWN, [-0.18, 0.84, z * 0.03], [-0.56, 0.365, z * 0.045], 0.0125, 0.0125), s.tube(OWN, [[0.425, 0.74, z * 0.03], [0.47, 0.6, z * 0.045], [0.56, 0.365, z * 0.05]], 0.0135, 8), s.tube(METAL, [[0.385, 0.99, 0], [0.4, 1.02, z * 0.14], [0.36, 1.02, z * 0.28]], 0.012, 8), s.limb(DARK, [0.37, 1.02, z * 0.2], [0.355, 1.02, z * 0.29], 0.0175, 0.0175),
    ...rolls(0, 0.34, 0.84, [s.limb(METAL, [0, 0.34, z * 0.07], [z * 0.08, 0.34 - z * 0.13, z * 0.09], 0.011, 0.01), s.block(DARK, [0.09, 0.025, 0.08], [z * 0.085, 0.34 - z * 0.14, z * 0.13], 3)])]), // the pedals turn slower than the wheels
  s.limb(METAL, [0.385, 1, 0], [0.4, 0.9, 0], 0.018, 0.018), s.hull("#2c2f34", [[-0.36, 0.95, 1.0, 0.03, 0.03, 2.6], [-0.3, 0.935, 1.01, 0.085, 0.08, 2.8], [-0.18, 0.94, 1.0, 0.05, 0.045, 2.6], [-0.06, 0.95, 0.985, 0.02, 0.018, 2.4]], 3), s.ring(METAL, 0.085, 0.009, [0, 0.34, 0.05]), s.tube(DARK, [[0, 0.425, 0.05], [-0.28, 0.4, 0.05], [-0.56, 0.395, 0.05]], 0.006, 4), s.tube(DARK, [[0, 0.255, 0.05], [-0.28, 0.29, 0.05], [-0.56, 0.335, 0.05]], 0.006, 4),
  s.ball(LIGHT, 0.034, 0.45, 0.93, 0, [0.8, 1, 1]), s.ball(RED, 0.024, -0.235, 0.84, 0), s.hull(DARK, [[-0.98, 0.47, 0.49, 0.03, 0.02, 3], [-0.86, 0.645, 0.665, 0.035, 0.025, 3], [-0.56, 0.735, 0.755, 0.035, 0.025, 3], [-0.28, 0.655, 0.675, 0.03, 0.02, 3]], 2),
];
// The last parts of a rider are the left side and the right one, seven each, with the thigh, the shin and the shoe at the end
function pedals(list, seat) {
  list.slice(-14).forEach((g, i) => {
    if (i % 7 < 4) return;
    const p = g.attributes.position, knee = seat - 0.13, side = i < 7 ? -1 : 1;
    g.setAttribute("wheel", new Float32BufferAttribute(Array.from({ length: p.count }, (_, n) => { const y = p.getY(n), much = y > knee ? ((seat - y) / 0.13) * 0.55 : 0.55 + ((knee - y) / (knee - 0.3)) * 0.45; return [Math.min(1, Math.max(0, much)), side, 0, -1]; }).flat(), 4));
  });
  return list;
}
const onBike = (s, x = -0.28) => riderOf(s, { x, seat: 0.95, hands: [0.4, 1.08, 0.31], feet: 0.02, helmet: "#2b2f36" }), onCycle = (s) => pedals(riderOf(s, { x: -0.22, seat: 1.02, hands: [0.37, 1.045, 0.25], feet: 0.04, sleeve: false }), 1.02);
// Delivery riders have a large box behind them
const deliveryRider = (s) => joined([...bikeOf(s), ...onBike(s, -0.16), s.block(OWN, [0.6, 0.6, 0.6], [-0.78, 1.25, 0], 9), s.box(DARK, [0.615, 0.05, 0.615], [-0.78, 1.4, 0]), s.block("#efeee9", [0.02, 0.16, 0.34], [-1.085, 1.2, 0], 6)]);
// The machine that sweeps the roads: a small one to sit on, with two round brushes in front that turn as it goes
const brush = (s, x, z, r) => { const parts = [s.turned("#c98a2e", [[r * 0.9, 0.02], [r, 0.02], [r * 0.62, 0.14], [r * 0.5, 0.2]], [1, 1], [x, z]), s.turned(DARK, [[r * 0.56, 0.18], [r * 0.5, 0.25], [0.02, 0.27]], [1, 1], [x, z]), ...Array.from({ length: 8 }, (_, i) => { const w = (i * Math.PI) / 4; return s.limb("#7c4a1d", [x + Math.cos(w) * r * 0.55, 0.15, z + Math.sin(w) * r * 0.55], [x + Math.cos(w) * r, 0.03, z + Math.sin(w) * r], 0.02, 0.014, false); })]; return parts.map((g) => { g.setAttribute("wheel", new Float32BufferAttribute(Array.from({ length: g.attributes.position.count }, () => [x, z, -0.1, 0]).flat(), 4)); return g; }); };
const sweeperOf = (s) => joined([
  s.hull(OWN, [[-1.3, 0.34, 0.9, 0.5, 0.46, 4], [-1.2, 0.27, 1.08, 0.6, 0.56, 5], [-0.5, 0.27, 1.12, 0.62, 0.57, 5], [-0.36, 0.27, 0.6, 0.62, 0.6, 5], [0.45, 0.27, 0.55, 0.6, 0.58, 5], [0.95, 0.27, 0.55, 0.52, 0.5, 4]], 3),
  s.hull("#2f8a57", [[-1.315, 0.5, 0.72, 0.51, 0.49, 4], [-1.19, 0.46, 0.74, 0.612, 0.6, 5], [-0.52, 0.46, 0.74, 0.632, 0.615, 5]], 2), // the box for what is swept up
  s.hull(OWN, [[0.62, 0.5, 0.98, 0.3, 0.26, 4], [0.8, 0.5, 1.08, 0.34, 0.28, 4], [0.95, 0.45, 0.94, 0.3, 0.24, 4]], 3), s.limb(DARK, [0.72, 1.0, 0], [0.52, 1.2, 0], 0.025, 0.025, false), s.ring(DARK, 0.15, 0.016, [0.5, 1.21, 0], [1, 1, 1], 0),
  s.block(DARK, [0.42, 0.12, 0.48], [-0.1, 0.78, 0], 4), s.block(DARK, [0.1, 0.5, 0.46], [-0.33, 1.05, 0], 4),
  ...riderOf(s, { x: -0.1, seat: 0.9, hands: [0.48, 1.2, 0.14], feet: 0.56, skin: "#8f5d3f", sleeve: false }).map((g) => whiteTo(g, "#e8842c")),
  ...sides((z) => [...wheel(s, -0.8, z * 0.52, 0.24, 0.15), ...wheel(s, 0.45, z * 0.5, 0.2, 0.13), s.limb(DARK, [-0.55, 1.1, z * 0.5], [-0.5, 2.02, z * 0.5], 0.022, 0.022, false), s.limb(DARK, [0.86, 1.0, z * 0.26], [0.62, 2.02, z * 0.5], 0.022, 0.022, false),
    s.limb(METAL, [0.95, 0.45, z * 0.35], [1.15, 0.3, z * 0.5], 0.035, 0.03), ...brush(s, 1.2, z * 0.46, 0.4), s.ball(LIGHT, 0.07, 0.95, 0.74, z * 0.2, [0.6, 1, 1]), s.ball(RED, 0.05, -1.3, 0.84, z * 0.4, [0.5, 1, 1.2])]),
  s.block("#f4f4f2", [1.42, 0.07, 1.16], [0.05, 2.05, 0], 5), s.turned("#f2a33a", [[0.075, 2.08], [0.075, 2.17], [0.04, 2.21], [0.01, 2.215]], [1, 1], [-0.4, 0]),
]);
// The tricycle that the sweepers pull along: one wheel in front, two behind, and an open box for the leaves
const trikeOf = (s) => joined([
  ...[[0.72, 0, 0.3], [-0.5, 0.43, 0.3], [-0.5, -0.43, 0.3]].flatMap(([x, z, r]) => rolls(x, r, r, [s.ring(RUBBER, r - 0.025, 0.026, [x, r, z]), s.ring(CHROME, r - 0.05, 0.012, [x, r, z]), s.disc(METAL, 0.035, 0.08, [x, r, z], 10), ...spokes(s, x, r - 0.05, 5).map((g) => g.translate(0, -0.045, z))])),
  ...sides((z) => [s.limb(OWN, [0.72, 0.3, z * 0.05], [0.6, 0.72, z * 0.045], 0.014, 0.014), s.tube(METAL, [[0.58, 1.06, 0], [0.58, 1.08, z * 0.2], [0.52, 1.08, z * 0.37]], 0.014, 8), s.limb(DARK, [0.54, 1.08, z * 0.28], [0.52, 1.08, z * 0.38], 0.02, 0.02), s.limb(OWN, [0.05, 0.42, z * 0.3], [-1, 0.42, z * 0.3], 0.02, 0.02),
    s.box(OWN, [1.0, 0.44, 0.03], [-0.5, 0.72, z * 0.37]), s.box("#1d6b41", [1.02, 0.035, 0.05], [-0.5, 0.95, z * 0.37])]),
  s.limb(OWN, [0.6, 0.72, 0], [0.58, 1.07, 0], 0.02, 0.02), s.tube(OWN, [[0.6, 0.76, 0], [0.3, 0.52, 0], [0.05, 0.42, 0]], 0.022, 8), s.limb(METAL, [-0.5, 0.3, -0.43], [-0.5, 0.3, 0.43], 0.016, 0.016), s.limb(METAL, [-0.5, 0.3, 0], [-0.5, 0.48, 0], 0.03, 0.03),
  ...[0, -1].map((x) => s.box(OWN, [0.03, 0.44, 0.76], [x, 0.72, 0])), ...[0, -1].map((x) => s.box("#1d6b41", [0.05, 0.035, 0.78], [x, 0.95, 0])), s.box(DARK, [1, 0.04, 0.74], [-0.5, 0.5, 0]),
  ...[[-0.25, 0.1], [-0.55, -0.12], [-0.78, 0.12], [-0.45, 0.16]].map(([x, z], i) => s.ball(["#a8792f", "#8a5f2a", "#b58a35", "#7d7a33"][i], 0.24, x, 0.74, z, [1, 0.6, 0.85])),
]);
// What is carried in the game
export const THINGS = {
  bottle: mergeGeometries([best.turned("#2f8fd0", [[0.02, 0], [0.14, 0.01], [0.15, 0.06], [0.15, 0.42], [0.13, 0.52], [0.07, 0.58], [0.065, 0.6]]), best.turned(DARK, [[0.08, 0.58], [0.085, 0.6], [0.085, 0.69], [0.02, 0.71]]), best.turned("#bfe0f3", [[0.1515, 0.2], [0.1515, 0.34]], [1, 1], [0, 0], 1)]),
  bag: mergeGeometries([best.block("#d1493c", [0.28, 0.6, 0.46], [0, 0.32, 0], 4), best.block("#a83328", [0.12, 0.3, 0.36], [0.16, 0.2, 0], 4), best.tube(DARK, [[0, 0.6, -0.08], [0, 0.72, -0.04], [0, 0.72, 0.04], [0, 0.6, 0.08]], 0.02)]),
  umbrella: mergeGeometries([best.turned("#7c4fc0", [[0.5, 0.58], [0.42, 0.7], [0.25, 0.81], [0.02, 0.86]]), best.tube(DARK, [[0, 0.9, 0], [0, 0.5, 0], [0, 0.08, 0], [0.05, 0, 0], [0.1, 0.07, 0]], 0.018)]),
  helmet: mergeGeometries([best.ball("#f0a92b", 0.3, 0, 0.28, 0, [1.1, 0.95, 0.95]), best.ball(GLASS, 0.27, 0.09, 0.27, 0, [0.98, 0.5, 0.98])]),
  parcel: mergeGeometries(cartonOf(best, [0.6, 0.46, 0.5], [0, 0.23, 0])),
};
const car = carOf(many), auto = autoOf(many);
export const MODELS = {
  car, cab: cabOf(many), auto, sweeper: sweeperOf(many), trike: trikeOf(many), motorbike: joined([...bikeOf(many), ...onBike(many)]), cycle: joined([...cycleOf(many), ...onCycle(many)]), courier, rider: deliveryRider(many), ...Object.fromEntries(students.map((g, i) => [`person ${i}`, g])), ...Object.fromEntries(athletes.map((g, i) => [`sport ${i}`, g])), ...Object.fromEntries(staff.map((g, i) => [`staff ${i}`, g])),
};
// The player's own: with the bag on the back where one can see them. `bagAt` is the opening of the bag.
export const PLAYERS = { foot: hero, cycle: joined([...cycleOf(best), ...onCycle(best), ...backpackOf(best, -0.3, 1.1)]), motorbike: joined([...bikeOf(best), ...onBike(best), ...backpackOf(best, -0.38, 1.02)]), auto: autoOf(best), car: carOf(best) };
export const bagAt = { foot: [-0.24, 1.48], cycle: [-0.39, 1.58], motorbike: [-0.47, 1.5] };
const colours = (...list) => list.map((c) => new Color(c));
export const PAINTS = {
  car: colours("#f4f4f2", "#f4f4f2", "#c9ced3", "#7d858c", "#b8322b", "#2f5f9e", "#3a3d42", "#8a5a3c"), cab: colours("#ffffff"), auto: colours("#ffffff"), sweeper: colours("#f2c230"), trike: colours("#2f8a57"), motorbike: colours("#c23a2e", "#2f5fa8", "#3c3f45", "#3c3f45", "#d9a02f"),
  cycle: colours("#3f7fc4", "#d8503f", "#3aa37a", "#e6b53c"), person: colours("#e5533d", "#3f7fd0", "#f4f1ea", "#f0b93a", "#57a773", "#8f63c0", "#e88ba6", "#4b5563", "#2aa6a6"),
  rider: colours("#e8702a", "#c9352f", "#2f6fc0", "#1f9a5f", "#7a4bb8"), courier: colours("#e8702a", "#2f6fc0", "#c9352f", "#d9a02f"),
};

// What stands in the bays: most of them are taken, by the same ones every time
const holder = new Object3D();
const stood = takenBays();
const parked = (list, geometry, paints) => { geometry.userData.far = coarse(geometry, 0.15); return {
  colour: "flower", painted: true, geometry, tints: list.map(({ n }) => paints[Math.floor(part(n + 500) * paints.length)]),
  at: list.map(({ at, turn, n }) => {
    const way = part(n + 90) < 0.6 ? 0 : Math.PI, c = Math.cos(turn) * 1.2, s = Math.sin(turn) * 1.2;
    holder.rotation.order = "YZX"; holder.position.set(at[0], levelAt(at) + 0.12, -at[1]);
    holder.rotation.set(0, turn + way, Math.atan2(levelAt([at[0] + c, at[1] + s]) - levelAt([at[0] - c, at[1] - s]), 2.4) * (way ? -1 : 1)); holder.updateMatrix();
    return new Matrix4().copy(holder.matrix);
  }),
}; };
const cars = stood.filter((b) => b.kind === "car"), small = stood.filter((b) => b.kind === "bike");
export const parkedVehicles = [
  parked(cars.filter((b) => b.n % 11 !== 4), car, PAINTS.car), parked(cars.filter((b) => b.n % 11 === 4), auto, PAINTS.auto),
  parked(small.filter((b) => b.n % 5 < 3), joined(bikeOf(many)), PAINTS.motorbike), parked(small.filter((b) => b.n % 5 > 2), joined(cycleOf(many)), PAINTS.cycle),
].filter((p) => p.at.length);
