// People: students in several looks, couriers, riders and the guard. They look along x and stand on y = 0.
// `gait.js` moves the limbs, so every part is marked with what it is and its side. White parts take the colour of each one.
import { Color, Float32BufferAttribute, SphereGeometry } from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { ELBOW, HIP, KNEE, SHOULDER } from "./gait";
import { painted, shapesOf } from "./shapes3d";

const OWN = "#ffffff", DARK = "#23262b", METAL = "#9aa1a8", JEANS = "#3a4a6b", SOLE = "#e9e6df", EYE = "#f6f3ee", HAIR = "#1d1512";
const SKINS = ["#b57f58", "#c9956c", "#8f5d3f", "#a9714d"];
export const mark = (kind, side, list) => list.map((g) => { g.setAttribute("piece", new Float32BufferAttribute(Array.from({ length: g.attributes.position.count }, () => [kind, side]).flat(), 2)); return g; });

// The head: narrower at the chin, with a face. `y` is its middle.
export function headOf(s, skin, { x = 0.02, y = 1.655, hair = "short", lips = "#9c5347" } = {}) {
  const { fine } = s, seg = (v, least) => Math.max(least, Math.round(v * fine));
  const skull = new SphereGeometry(0.112, seg(24, 10), seg(18, 8)), p = skull.attributes.position;
  for (let i = 0; i < p.count; i += 1) { const down = Math.max(0, -p.getY(i) / 0.112), jaw = 1 - 0.3 * down * down; p.setXYZ(i, p.getX(i) * (p.getX(i) > 0 ? 0.98 : 1.08) * (1 - 0.1 * down * down), p.getY(i) * 1.24, p.getZ(i) * 0.9 * jaw); }
  skull.computeVertexNormals();
  const cap = (r, from, tilt, [a, b, c] = [1, 1, 1]) => painted(new SphereGeometry(r, seg(22, 9), seg(12, 5), 0, 7, 0, from).scale(a, b, c).rotateZ(tilt).translate(x - 0.006, y + 0.012, 0), HAIR);
  const out = [painted(skull.translate(x, y, 0), skin), s.ball(skin, 0.017, x + 0.113, y - 0.018, 0, [0.95, 1.35, 0.95]), ...[1, -1].map((z) => s.ball(skin, 0.024, x - 0.008, y - 0.008, z * 0.101, [0.7, 1.25, 0.5]))];
  if (fine > 0.35) out.push(...[1, -1].flatMap((z) => [s.ball(EYE, 0.0165, x + 0.093, y + 0.014, z * 0.04, [0.6, 0.85, 1.15]), s.ball("#2b1a12", 0.0095, x + 0.102, y + 0.013, z * 0.039, [0.5, 1, 1]), s.limb(HAIR, [x + 0.103, y + 0.041, z * 0.022], [x + 0.093, y + 0.043, z * 0.058], 0.0048, 0.0035)]), s.ball(lips, 0.021, x + 0.0985, y - 0.066, 0, [0.35, 0.3, 1]));
  if (!hair) return out;
  out.push(cap(0.121, 1.62, 0.5, [1.04, 1.2, 0.95]));
  if (hair === "short" && fine > 0.5) out.push(s.ball(HAIR, 0.05, x + 0.05, y + 0.118, 0, [0.9, 0.5, 1.2]), s.ball(HAIR, 0.1, x + 0.022, y + 0.092, 0.012, [0.95, 0.52, 0.98], 0.1), s.ball(HAIR, 0.05, x + 0.074, y + 0.103, 0.03, [0.9, 0.55, 1]), s.ball(HAIR, 0.046, x + 0.076, y + 0.1, -0.028, [0.9, 0.55, 1]));
  if (hair === "short" && fine <= 0.5) out.push(s.ball(HAIR, 0.1, x + 0.028, y + 0.094, 0, [0.95, 0.5, 0.98]));
  if (hair === "curly") for (const [a, b, c] of [[0.06, 0.1, 0.03], [0.055, 0.1, -0.04], [0, 0.13, 0.05], [0, 0.135, -0.035], [-0.07, 0.1, 0.045], [-0.07, 0.1, -0.045], [-0.105, 0.03, 0.03], [-0.105, 0.03, -0.035], [-0.02, 0.08, 0.09], [-0.02, 0.08, -0.09]]) out.push(s.ball(HAIR, 0.048, x + a, y + b, c));
  if (hair === "long") out.push(s.ball(HAIR, 0.112, x - 0.066, y - 0.1, 0, [0.62, 1.85, 1.02]), s.ball(HAIR, 0.09, x - 0.075, y - 0.25, 0, [0.5, 1.15, 1.05]), ...[1, -1].map((z) => s.ball(HAIR, 0.05, x + 0.01, y - 0.06, z * 0.097, [0.8, 2.1, 0.42])));
  if (hair === "tail") out.push(s.ball(HAIR, 0.05, x - 0.13, y + 0.055, 0), s.tube(HAIR, [[x - 0.14, y + 0.06, 0], [x - 0.205, y + 0.01, 0], [x - 0.2, y - 0.11, 0], [x - 0.175, y - 0.2, 0]], 0.032), s.ball(HAIR, 0.033, x - 0.175, y - 0.2, 0, [0.8, 1.5, 0.8]));
  if (hair === "bun") out.push(s.ball(HAIR, 0.058, x - 0.115, y + 0.1, 0));
  return out;
}
const helmetOf = (s, x, y, colour = DARK) => [s.ball(colour, 0.162, x, y + 0.02, 0, [1.06, 1.04, 0.96]), s.ball("#6d8796", 0.14, x + 0.052, y + 0.012, 0, [0.96, 0.52, 1.0]), s.ball(colour, 0.1, x + 0.075, y - 0.105, 0, [1, 0.5, 1.1])];

// Body, arms and legs. `top`: tee, kurta, hoodie or shirt; `sleeve`: how far it goes down the arm.
const neck = (s, skin) => s.limb(skin, [-0.005, 1.42, 0], [0.008, 1.56, 0], 0.05, 0.046, false);
const TOPS = {
  tee: (s) => [s.turned(OWN, [[0.02, 0.885], [0.158, 0.89], [0.152, 1.02], [0.157, 1.17], [0.172, 1.3], [0.16, 1.39], [0.095, 1.445], [0.056, 1.468]], [1.16, 0.74]), s.ring("#d9d6cf", 0.055, 0.0085, [0.002, 1.462, 0], [0.95, 1, 1.05], 0)],
  hoodie: (s) => [s.turned(OWN, [[0.02, 0.87], [0.165, 0.88], [0.172, 0.95], [0.168, 1.15], [0.182, 1.3], [0.17, 1.4], [0.1, 1.455], [0.06, 1.475]], [1.16, 0.8]), s.ball(OWN, 0.1, -0.085, 1.455, 0, [0.75, 0.62, 1.2], 0.5), ...[1, -1].map((z) => s.limb("#efeee9", [0.118, 1.42, z * 0.035], [0.136, 1.28, z * 0.04], 0.006, 0.005))],
  kurta: (s) => [s.turned(OWN, [[0.02, 0.6], [0.205, 0.605], [0.185, 0.78], [0.158, 0.95], [0.143, 1.1], [0.158, 1.28], [0.148, 1.385], [0.09, 1.44], [0.056, 1.462]], [1.08, 0.78]), s.turned("#e2b65a", [[0.2055, 0.606], [0.2035, 0.635]], [1.084, 0.784], [0, 0], 1), s.limb("#e2b65a", [0.085, 1.43, 0], [0.122, 1.25, 0], 0.009, 0.007)],
};
TOPS.shirt = (s) => [...TOPS.tee(s), ...[1, -1].map((z) => s.ball(OWN, 0.045, 0.05, 1.458, z * 0.045, [1, 0.35, 0.8], -0.5))];
const hips = (s, colour) => s.turned(colour, [[0.02, 0.8], [0.118, 0.815], [0.148, 0.87], [0.142, 0.93], [0.1, 0.97]], [1.12, 0.78]);
const legOf = (s, side, { trousers = JEANS, shoe = "#33363d", slim = 1, shin = trousers }) => [
  ...mark(1, side, [s.turned(trousers, [[0.02, KNEE - 0.045], [0.056, KNEE - 0.02], [0.063 * slim, KNEE + 0.05], [0.076 * slim, 0.68], [0.086, 0.82], [0.07, HIP - 0.01]], [1, 1.06], [0, side * 0.082])]),
  ...mark(2, side, [s.turned(shin, [[0.045 * slim, 0.085], [0.052 * slim, 0.1], [0.057 * slim, 0.28], [0.063 * slim, 0.4], [0.058 * slim, KNEE], [0.02, KNEE + 0.05]], [1, 1.06], [0, side * 0.082]),
    s.hull(SOLE, [[-0.085, 0.004, 0.034, 0.03, 0.03, 3], [-0.06, 0, 0.036, 0.046, 0.046, 4], [0.05, 0, 0.036, 0.05, 0.05, 4], [0.13, 0.002, 0.034, 0.045, 0.045, 4], [0.172, 0.008, 0.032, 0.022, 0.022, 3]], 2, [0, 0, side * 0.086]),
    s.hull(shoe, [[-0.08, 0.03, 0.085, 0.026, 0.02, 3], [-0.055, 0.028, 0.118, 0.042, 0.036, 3], [0.02, 0.028, 0.115, 0.045, 0.034, 3], [0.085, 0.028, 0.082, 0.045, 0.034, 3], [0.14, 0.028, 0.064, 0.036, 0.026, 3], [0.166, 0.03, 0.048, 0.016, 0.012, 3]], 2, [0, 0, side * 0.086])]),
];
const handAt = (s, skin, x, y, z, side) => [s.ball(skin, 0.036, x, y, z, [0.95, 1.5, 0.62]), s.limb(skin, [x + 0.018, y + 0.02, z - side * 0.008], [x + 0.042, y - 0.022, z - side * 0.014], 0.0125, 0.01)];
const armOf = (s, side, skin, sleeve) => {
  const at = (y) => side * (0.192 + ((SHOULDER - y) / (SHOULDER - ELBOW)) * 0.04);
  return [
    ...mark(3, side, [s.ball(OWN, 0.066, 0, SHOULDER - 0.03, side * 0.182, [0.95, 1, 0.95]), ...(sleeve > 0.99 ? [s.limb(OWN, [0, SHOULDER - 0.04, at(SHOULDER - 0.04)], [0, ELBOW, at(ELBOW)], 0.058, 0.05)]
      : [s.limb(OWN, [0, SHOULDER - 0.04, at(SHOULDER - 0.04)], [0, SHOULDER - 0.17, at(SHOULDER - 0.17)], 0.06, 0.061, false), s.limb(skin, [0, SHOULDER - 0.12, at(SHOULDER - 0.12)], [0, ELBOW, at(ELBOW)], 0.043, 0.039)])]),
    ...mark(4, side, [s.limb(sleeve > 1 ? OWN : skin, [0, ELBOW, at(ELBOW)], [0.004, 0.93, side * 0.243], sleeve > 1 ? 0.05 : 0.039, sleeve > 1 ? 0.043 : 0.028), ...(sleeve > 1 ? [s.limb(skin, [0.004, 0.935, side * 0.243], [0.004, 0.9, side * 0.244], 0.027, 0.027)] : []), ...handAt(s, skin, 0.006, 0.868, side * 0.245, side)]),
  ];
};
const LOOKS = [
  { top: "tee", sleeve: 0.5, hair: "short", bag: "#5b6470" },
  { top: "kurta", sleeve: 1, hair: "long", trousers: "#ded7c8", shoe: "#8a5a3c", slim: 0.84, lips: "#b0524c", sling: "#8a5a3c" },
  { top: "hoodie", sleeve: 2, hair: "curly", trousers: "#2c2f36", shoe: "#d9dcdf" },
  { top: "shirt", sleeve: 1, hair: "tail", trousers: "#5a6d8f", slim: 0.88, lips: "#b0524c", bag: "#c2574b" },
];
const bodyOf = (s, skin, { top, hair, lips, trousers = JEANS }) => [...headOf(s, skin, { hair, lips }), neck(s, skin), ...TOPS[top](s), hips(s, trousers)];

// The bag on the back: `x` and `y` are where its bottom touches the back
const BAG = "#2f4f93", LID = "#223d74", STRAP = "#e8c26a";
export const backpackOf = (s, x, y, [bag, lid] = [BAG, LID]) => [
  s.block(bag, [0.19, 0.46, 0.33], [x - 0.1, y + 0.25, 0], 4), s.block(lid, [0.07, 0.19, 0.25], [x - 0.205, y + 0.15, 0], 4), s.limb(STRAP, [x - 0.243, y + 0.215, -0.085], [x - 0.243, y + 0.215, 0.085], 0.008, 0.008),
  s.tube(lid, [[x - 0.1, y + 0.47, -0.05], [x - 0.1, y + 0.53, -0.03], [x - 0.1, y + 0.53, 0.03], [x - 0.1, y + 0.47, 0.05]], 0.012, 8), s.tube(STRAP, [[x - 0.02, y + 0.43, -0.155], [x - 0.11, y + 0.47, -0.155], [x - 0.185, y + 0.4, -0.15], [x - 0.19, y + 0.3, -0.15]], 0.006, 10),
  ...[-1, 1].map((z) => s.tube(STRAP, [[x + 0.0, y + 0.42, z * 0.1], [x + 0.08, y + 0.5, z * 0.11], [x + 0.19, y + 0.475, z * 0.115], [x + 0.262, y + 0.36, z * 0.115], [x + 0.25, y + 0.2, z * 0.135], [x + 0.1, y + 0.08, z * 0.18], [x - 0.02, y + 0.07, z * 0.15]], 0.0165, 18)),
];
const limbsOf = (s, skin, look) => [1, -1].flatMap((side) => [...legOf(s, side, look), ...armOf(s, side, skin, look.sleeve)]);
const studentOf = (s, n) => {
  const look = LOOKS[n], skin = SKINS[n];
  return mergeGeometries([...mark(0, 1, [...bodyOf(s, skin, look), ...(look.bag ? [s.block(look.bag, [0.15, 0.38, 0.28], [-0.2, 1.2, 0], 4), ...[-1, 1].map((z) => s.tube(look.bag, [[-0.12, 1.38, z * 0.1], [-0.02, 1.47, z * 0.11], [0.1, 1.4, z * 0.115], [0.125, 1.2, z * 0.125], [0.02, 1.07, z * 0.19]], 0.014, 10))] : []),
    ...(look.sling ? [s.block(look.sling, [0.2, 0.17, 0.07], [0, 0.9, 0.215], 4), s.tube(look.sling, [[0, 0.98, 0.215], [0.11, 1.22, 0.09], [0.06, 1.44, -0.09], [-0.1, 1.36, -0.05], [-0.13, 1.15, 0.1], [0, 0.98, 0.215]], 0.01, 18)] : [])]), ...limbsOf(s, skin, look)]);
};
const weak = navigator.hardwareConcurrency <= 4 || navigator.deviceMemory <= 4;
const best = shapesOf(weak ? 0.6 : 1), many = shapesOf(weak ? 0.3 : 0.38);
export const students = LOOKS.map((_, n) => studentOf(many, n));
// Those who play: in shorts, without a bag
const PLAY = [{ top: "tee", sleeve: 0.5, hair: "short", trousers: "#22324f", shin: SKINS[0], slim: 0.95, shoe: "#e9ecef" }, { top: "tee", sleeve: 0.5, hair: "tail", trousers: "#2b2f36", shin: SKINS[1], slim: 0.9, shoe: "#d9473a", lips: "#b0524c" }];
// The staff of the Facility Management Services: an orange shirt with FMS on the back, and a cap
const VEST = "#e8842c", LETTERS = [[[0, 0, 0, 2], [0, 2, 1, 2], [0, 1, 0.8, 1]], [[1.6, 0, 1.6, 2], [1.6, 2, 2.2, 1], [2.2, 1, 2.8, 2], [2.8, 2, 2.8, 0]], [[3.4, 0, 4.4, 0], [4.4, 0, 4.4, 1], [4.4, 1, 3.4, 1], [3.4, 1, 3.4, 2], [3.4, 2, 4.4, 2]]].flat();
const WORK = [{ top: "tee", sleeve: 0.5, hair: "short", trousers: "#38424f", shoe: "#3b2f28" }, { top: "tee", sleeve: 0.5, hair: "bun", trousers: "#2f4a63", shoe: "#6b4a35", lips: "#9c4f47" }];
// A young plant in its little heap of earth, as the gardeners set it
export const sapling = mergeGeometries([many.ball("#6b4a30", 0.13, 0, 0.015, 0, [1, 0.4, 1]), many.limb("#4f7d35", [0, 0.03, 0], [0.01, 0.24, 0], 0.011, 0.008), ...Array.from({ length: 7 }, (_, i) => { const w = i * 2.4, y = 0.1 + i * 0.022; return many.ball(i % 2 ? "#5b9a3c" : "#72b34a", 0.055, Math.cos(w) * 0.075, y, Math.sin(w) * 0.075, [1.25, 0.35, 0.8], 0.3); }), ...[[0.01, 0.27, 0], [0.06, 0.22, 0.05], [-0.05, 0.23, -0.05]].map(([x, y, z]) => many.ball(OWN, 0.038, x, y, z, [1, 0.7, 1]))]);
const vested = (list, vest = VEST) => list.map((g) => { const c = g.attributes.color, own = new Color(vest); for (let i = 0; i < c.count; i += 1) if (Math.min(c.getX(i), c.getY(i), c.getZ(i)) > 0.99) c.setXYZ(i, own.r, own.g, own.b); return g; });
export const staff = WORK.map((look, n) => mergeGeometries([...vested([...mark(0, 1, bodyOf(many, SKINS[n + 2], look)), ...limbsOf(many, SKINS[n + 2], look)]), ...mark(0, 1, [
  many.ball("#2f5d46", 0.136, 0.006, 1.735, 0, [1.08, 0.8, 1]), many.ball("#2f5d46", 0.085, 0.135, 1.74, 0, [1, 0.16, 1.05]),
  // The letters are read from behind, so from left to right is from -z to +z
  ...LETTERS.map(([a, b, c, d]) => many.limb("#fffaf0", [-0.139, 1.2 + b * 0.045, (a - 2.2) * 0.045], [-0.139, 1.2 + d * 0.045, (c - 2.2) * 0.045], 0.0095, 0.0095, false)),
])]));
// A guard on duty: a blue uniform, a cap with a badge, a belt and a baton. The one who sits is further below.
const DUTY = { top: "shirt", sleeve: 0.5, hair: "short", trousers: "#262f3d", shoe: "#15171a" }, NAVY = "#1c2f47", BRASS = "#d9b24a";
staff.push(mergeGeometries([...vested([...mark(0, 1, bodyOf(many, SKINS[2], DUTY)), ...limbsOf(many, SKINS[2], DUTY)], "#4f7fb0"), ...mark(0, 1, [
  many.ball(NAVY, 0.138, 0.004, 1.75, 0, [1.06, 0.62, 1]), many.ball(NAVY, 0.09, 0.125, 1.725, 0, [1, 0.16, 1.05]), many.ball(BRASS, 0.022, 0.138, 1.77, 0, [0.5, 1, 1]), many.limb(BRASS, [0.118, 1.31, 0.07], [0.12, 1.28, 0.07], 0.018, 0.014),
  many.turned("#15171a", [[0.155, 0.9], [0.158, 0.945]], [1.15, 0.76]), many.limb("#3b2a1e", [-0.02, 0.9, 0.185], [-0.06, 0.45, 0.2], 0.018, 0.018), ...[1, -1].map((z) => many.ball(NAVY, 0.03, 0, 1.452, z * 0.15, [1.3, 0.35, 1.5])),
])]));
export const athletes = PLAY.map((look, n) => mergeGeometries([...mark(0, 1, bodyOf(many, SKINS[n], look)), ...limbsOf(many, SKINS[n], look)]));
const HERO = { top: "tee", sleeve: 0.5, hair: "short", shoe: "#d9473a" };
export const hero = mergeGeometries([...mark(0, 1, [...bodyOf(best, SKINS[0], HERO), ...backpackOf(best, -0.1, 0.97)]), ...limbsOf(best, SKINS[0], HERO)]);

// Somebody who rides: where they sit, where their hands are, and where their feet stand
export function riderOf(s, { x, seat, hands, feet, helmet, skin = SKINS[0], sleeve = true }) {
  const neckAt = [x + 0.17, seat + 0.56], lean = 0.28;
  const torso = TOPS[sleeve ? "hoodie" : "tee"](s).map((g) => g.translate(0, -0.9, 0).rotateZ(-lean).translate(x, seat, 0));
  const head = [...headOf(s, skin, { x: neckAt[0] + 0.045, y: seat + 0.755, hair: helmet ? null : "short" }), ...(helmet ? helmetOf(s, neckAt[0] + 0.04, seat + 0.755, helmet) : []), s.limb(skin, [neckAt[0] - 0.01, neckAt[1] - 0.04, 0], [neckAt[0] + 0.03, seat + 0.67, 0], 0.05, 0.046, false)];
  return [...torso, ...head, s.turned(JEANS, [[0.02, seat - 0.08], [0.135, seat - 0.06], [0.155, seat + 0.01], [0.1, seat + 0.09]], [1.1, 0.95], [x, 0]), ...[-1, 1].flatMap((side) => {
    const shoulder = [x + 0.13, seat + 0.47, side * 0.18], hand = [hands[0], hands[1], side * (hands[2] ?? 0.28)], elbow = [(shoulder[0] + hand[0]) / 2 - 0.03, (shoulder[1] + hand[1]) / 2 - 0.1, side * 0.29], knee = [x + 0.4, seat - 0.13, side * 0.16], foot = [feet, 0.3, side * 0.17];
    return [s.ball(OWN, 0.066, ...shoulder), s.limb(OWN, shoulder, elbow, 0.055, 0.048), s.limb(sleeve ? OWN : skin, elbow, [hand[0] - 0.05, hand[1] + 0.01, hand[2]], sleeve ? 0.048 : 0.038, 0.032), s.ball(sleeve ? "#3b3f47" : skin, 0.042, hand[0] - 0.005, hand[1] + 0.012, hand[2], [1.05, 0.8, 1.1]),
      s.limb(JEANS, [x + 0.02, seat + 0.01, side * 0.09], knee, 0.09, 0.07), s.limb(JEANS, knee, foot, 0.068, 0.05), s.hull("#33363d", [[-0.1, 0.0, 0.07, 0.03, 0.025, 3], [-0.06, 0, 0.1, 0.045, 0.035, 3], [0.06, 0, 0.07, 0.045, 0.035, 3], [0.15, 0, 0.045, 0.025, 0.018, 3]], 1, [foot[0] + 0.02, foot[1] - 0.08, foot[2]])];
  })];
}

// A courier on foot holds a parcel in front and has a bag on the back. No real company.
const CARTON = "#c69763", TAPE = "#e9d3a8";
export const cartonOf = (s, size, [x, y, z]) => [s.box(CARTON, size, [x, y, z]), s.box(TAPE, [size[0] + 0.01, size[1] + 0.01, 0.07], [x, y, z])];
const COURIER = { top: "tee", hair: "short", trousers: "#2c2f36" };
export const courier = mergeGeometries([...mark(0, 1, [...bodyOf(many, SKINS[3], COURIER), many.block(OWN, [0.3, 0.5, 0.44], [-0.29, 1.2, 0], 7), ...cartonOf(many, [0.32, 0.26, 0.4], [0.36, 1.1, 0]), many.ball(OWN, 0.136, 0.006, 1.735, 0, [1.08, 0.8, 1]), many.ball(OWN, 0.085, 0.135, 1.74, 0, [1, 0.16, 1.05]),
  ...[1, -1].flatMap((side) => [many.ball(OWN, 0.066, 0, SHOULDER - 0.03, side * 0.182), many.limb(OWN, [0, SHOULDER - 0.04, side * 0.19], [0.06, 1.12, side * 0.25], 0.058, 0.05), many.limb(SKINS[3], [0.06, 1.12, side * 0.25], [0.33, 1.03, side * 0.22], 0.041, 0.03), ...handAt(many, SKINS[3], 0.37, 1.02, side * 0.215, side)])]), ...legOf(many, 1, COURIER), ...legOf(many, -1, COURIER)]);

// A guard in uniform on a chair behind a desk
const s = many, BLUE = "#2b4a70", CAP = "#1c2f47";
export const guardModel = mergeGeometries(mark(0, 1, [
  ...headOf(s, SKINS[2], { x: 0.03, y: 1.3, hair: "short" }), s.limb(SKINS[2], [0, 1.08, 0], [0.02, 1.2, 0], 0.052, 0.048, false), s.turned(BLUE, [[0.02, 0.44], [0.16, 0.45], [0.16, 0.7], [0.178, 0.92], [0.165, 1.02], [0.095, 1.08], [0.055, 1.1]], [1.16, 0.78]),
  s.limb("#d9b24a", [0.11, 0.98, 0.06], [0.113, 0.95, 0.06], 0.018, 0.014), s.ball(CAP, 0.136, 0.018, 1.395, 0, [1.05, 0.62, 1]), s.ball(CAP, 0.09, 0.135, 1.375, 0, [1, 0.16, 1.05]), s.ball("#d9b24a", 0.022, 0.15, 1.42, 0, [0.5, 1, 1]),
  ...[-1, 1].flatMap((z) => [s.ball(BLUE, 0.068, 0, 1.02, z * 0.19), s.limb(BLUE, [0, 1, z * 0.2], [0.2, 0.84, z * 0.26], 0.06, 0.05), s.limb(SKINS[2], [0.2, 0.84, z * 0.26], [0.42, 0.825, z * 0.15], 0.042, 0.032), s.ball(SKINS[2], 0.04, 0.47, 0.82, z * 0.14, [1.4, 0.6, 1]),
    s.limb("#3a3d45", [-0.02, 0.5, z * 0.1], [0.38, 0.48, z * 0.12], 0.088, 0.07), s.limb("#3a3d45", [0.38, 0.48, z * 0.12], [0.38, 0.1, z * 0.12], 0.066, 0.05), s.ball("#1d1f24", 0.07, 0.43, 0.05, z * 0.12, [1.6, 0.7, 0.72])]),
  s.block("#2b2f36", [0.48, 0.08, 0.5], [-0.05, 0.38, 0], 5), s.block("#2b2f36", [0.08, 0.6, 0.48], [-0.3, 0.74, 0], 5), ...[-1, 1].flatMap((x) => [-1, 1].map((z) => s.limb(METAL, [-0.05 + x * 0.2, 0, z * 0.2], [-0.05 + x * 0.2, 0.38, z * 0.2], 0.02, 0.02, false))),
  s.block("#a9743f", [0.62, 0.055, 1.32], [0.72, 0.75, 0], 12), s.box("#8b5d33", [0.04, 0.7, 1.24], [0.98, 0.37, 0]), ...[-0.6, 0.6].map((z) => s.box("#8b5d33", [0.5, 0.7, 0.04], [0.74, 0.37, z])), s.box("#f7f3e6", [0.26, 0.025, 0.36], [0.68, 0.79, 0.02]), s.limb("#24507a", [0.6, 0.81, 0.2], [0.74, 0.81, 0.24], 0.008, 0.005), s.block("#24507a", [0.1, 0.03, 0.14], [0.66, 0.795, 0.42], 5),
]));

// Students who sit at a table or on a bench, with a cup in one hand. The seat is 0.46 m high
export const seated = [0, 1, 2, 3].map((i) => {
  const look = LOOKS[i], skin = SKINS[i], pants = look.trousers || JEANS, isLong = look.sleeve > 1;
  const body = bodyOf(s, skin, { ...look, top: look.top === "kurta" ? "tee" : look.top }).map((g) => g.translate(0, -0.4, 0));
  return mergeGeometries(mark(0, 1, [...body, ...[-1, 1].flatMap((z) => {
    const elbow = z > 0 ? [0.1, 0.78, 0.27] : [0.04, 0.75, -0.26], hand = z > 0 ? [0.3, 0.93, 0.12] : [0.3, 0.63, -0.13];
    return [s.ball(OWN, 0.066, 0, 0.97, z * 0.182), s.limb(OWN, [0, 0.96, z * 0.19], elbow, 0.058, 0.05), s.limb(isLong ? OWN : skin, elbow, hand, isLong ? 0.05 : 0.04, 0.032), s.ball(skin, 0.04, ...hand),
      s.limb(pants, [0, 0.5, z * 0.09], [0.4, 0.49, z * 0.12], 0.088, 0.07), s.limb(pants, [0.4, 0.49, z * 0.12], [0.42, 0.1, z * 0.13], 0.066, 0.048), s.hull(look.shoe || "#33363d", [[-0.08, 0, 0.09, 0.035, 0.03, 3], [0.06, 0, 0.08, 0.045, 0.035, 3], [0.17, 0, 0.045, 0.025, 0.018, 3]], 1, [0.43, 0.01, z * 0.13])];
  }), s.turned("#c8202b", [[0.033, 0], [0.045, 0.12]], [1, 1], [0.345, 0.12], 1).translate(0, 0.9, 0), s.turned("#fbf7ee", [[0.047, 0.12], [0.047, 0.135], [0.001, 0.136]], [1, 1], [0.345, 0.12], 1).translate(0, 0.9, 0)]));
});
