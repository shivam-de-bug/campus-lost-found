// What the player has in front of them on each ride: a front of its own for the cycle, the motorbike, the auto and the car.
// In the metres of the models (x ahead, y up, z to the right). `steer` turns around its own middle, `dial` has a needle.
import { BoxGeometry, CatmullRomCurve3, CylinderGeometry, SphereGeometry, TorusGeometry, TubeGeometry, Vector3 } from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { painted } from "./vehicles3d";

const BODY = "#10b981", DEEP = "#0c9a6b", DARK = "#1f2226", SOFT = "#343940", PANEL = "#4a5058", METAL = "#aeb5bc", GLASS = "#a9c6d4", CREAM = "#f4efe0", RED = "#d8392f", AMBER = "#f5a524", SKIN = "#a9714d", KNUCKLE = "#9b6544", GLOVE = "#2b2f36", GREEN = "#1f8a4c", YELLOW = "#f6c32c";
const SIDES = [-1, 1];
const box = (colour, size, [x, y, z], tilt = 0) => painted(new BoxGeometry(...size).rotateZ(tilt).translate(x, y, z), colour);
const ball = (colour, r, [x, y, z], [a, b, c] = [1, 1, 1]) => painted(new SphereGeometry(r, 18, 12).scale(a, b, c).translate(x, y, z), colour);
const tube = (colour, points, r, long = 24) => painted(new TubeGeometry(points.length > 2 ? new CatmullRomCurve3(points.map((p) => new Vector3(...p))) : new CatmullRomCurve3([points[0], points[0].map((v, i) => (v + points[1][i]) / 2), points[1]].map((p) => new Vector3(...p))), long, r, 10), colour);
const across = (colour, r, long, [x, y, z], [a, b] = [1, 1]) => painted(new CylinderGeometry(r, r, long, 20).rotateX(Math.PI / 2).scale(a, b, 1).translate(x, y, z), colour); // a roller from left to right
// Round and flat, its face turned to the rider: `lean` is how far its axis leans back from upright
const plate = (colour, r, deep, [x, y, z], lean, lift = 0) => painted(new CylinderGeometry(r, r, deep, 28).translate(0, lift, 0).rotateZ(lean).translate(x, y, z), colour);
export const SWEEP = 2.2; // the needle goes from here on the left to the same on the right
const needle = (r) => mergeGeometries([painted(new BoxGeometry(r * 0.95, 0.004, r * 0.09).translate(r * 0.33, 0.034, 0), RED), painted(new CylinderGeometry(r * 0.13, r * 0.13, 0.012, 12).translate(0, 0.033, 0), DARK)]);
// `still` is a needle that stays where it is, such as the one for the fuel
const gauge = (r, at, lean, still) => [
  ...(still === undefined ? [] : [needle(r).rotateY(still).rotateZ(lean).translate(...at)]),
  plate(DARK, r * 1.16, 0.05, at, lean), plate(CREAM, r, 0.052, at, lean, 0.002),
  ...Array.from({ length: 9 }, (_, i) => { const a = SWEEP * (1 - i / 4); return painted(new BoxGeometry(r * 0.2, 0.004, r * 0.06).translate(r * 0.78, 0.029, 0).rotateY(a).rotateZ(lean).translate(...at), i > 6 ? RED : DARK); }),
];
// A hand closed around a grip that runs from left to right
const fist = (colour, knuckle, [x, y, z], s) => [
  ball(colour, 0.046, [x - 0.008, y + 0.008, z], [1, 0.82, 1.05]), ...[-1.5, -0.5, 0.5, 1.5].map((n) => ball(knuckle, 0.019, [x + 0.03, y + 0.014, z + n * 0.022], [1.15, 1, 0.95])),
  tube(knuckle, [[x - 0.02, y - 0.004, z - s * 0.03], [x + 0.004, y - 0.014, z - s * 0.058]], 0.015, 6),
];
const grips = (x, y, from, to) => SIDES.map((s) => across(DARK, 0.021, to - from, [x, y, (s * (from + to)) / 2]));
const lever = (x, y, s, near, far) => tube(METAL, [[x + 0.01, y, s * near], [x + 0.06, y - 0.004, s * (near + 0.04)], [x + 0.07, y - 0.008, s * far]], 0.007, 10);
const mirror = (from, [x, y, z]) => [tube(DARK, [from, [x, y, z]], 0.008, 8), plate(DARK, 0.066, 0.02, [x, y + 0.02, z], 1.45), plate(GLASS, 0.056, 0.024, [x, y + 0.02, z], 1.45)];

/* The cycle: a thin bar with a bell, and a wire basket with what a student carries */
const WIRE = "#c9ced3", FRONT = [0.1, 0.42, -0.2, 0.05, 0.18]; // the basket: back, front, bottom, top, half its width
const [bx0, bx1, by0, by1, bz] = FRONT;
const rim = (y, r, k = 1) => [[bx0, bx1, -bz * k, -bz * k], [bx0, bx1, bz * k, bz * k], [bx0, bx0, -bz * k, bz * k], [bx1, bx1, -bz * k, bz * k]].map(([a, b, c, d]) => tube(WIRE, [[a, y, c], [b, y, d]], r, 4));
const basket = [
  ...rim(by1, 0.008), ...rim((by0 + by1) / 2, 0.004, 0.95), ...rim(by0, 0.006, 0.88),
  ...[0, 1, 2, 3, 4].flatMap((n) => { const x = bx0 + ((bx1 - bx0) * n) / 4; return SIDES.map((s) => tube(WIRE, [[x, by0, s * bz * 0.88], [x, by1, s * bz]], 0.0035, 4)); }),
  ...[-2, -1, 0, 1, 2].flatMap((n) => [bx0, bx1].map((x) => tube(WIRE, [[x, by0, n * bz * 0.38], [x, by1, n * bz * 0.42]], 0.0035, 4))),
  box("#2f6fb0", [0.24, 0.22, 0.035], [0.27, -0.06, 0.075]), box(CREAM, [0.232, 0.222, 0.022], [0.272, -0.056, 0.076]), box("#c4553d", [0.23, 0.19, 0.03], [0.27, -0.08, 0.115]),
  painted(new CylinderGeometry(0.036, 0.036, 0.2, 14).translate(0.24, -0.07, -0.08), "#3a8fd0"), painted(new CylinderGeometry(0.02, 0.024, 0.04, 12).translate(0.24, 0.05, -0.08), DARK),
];
const cycle = {
  elbows: [-0.38, 1.1, 0.36], hands: [-0.145, 0.032, 0.27], skin: true,
  body: [tube(BODY, [[-0.6, 0.84, 0], [0.38, 0.9, 0]], 0.02, 6), painted(new CylinderGeometry(0.026, 0.026, 0.16, 14).translate(0.4, 0.92, 0), BODY)],
  steer: { at: [0.4, 1, 0], lean: 0.25, most: 0.5, parts: [
    tube(METAL, [[-0.17, 0.03, -0.34], [-0.1, 0.035, -0.2], [-0.01, 0.03, -0.08], [-0.01, 0.03, 0.08], [-0.1, 0.035, 0.2], [-0.17, 0.03, 0.34]], 0.013, 40), painted(new CylinderGeometry(0.016, 0.016, 0.16, 12).translate(0, -0.04, 0), METAL), ball(METAL, 0.026, [-0.005, 0.03, 0]),
    ...SIDES.flatMap((s) => [tube(DARK, [[-0.176, 0.03, s * 0.35], [-0.128, 0.034, s * 0.23]], 0.02, 6), tube(METAL, [[-0.1, 0.022, s * 0.2], [-0.07, 0.01, s * 0.25], [-0.09, 0.006, s * 0.33]], 0.006, 10), tube(DARK, [[-0.07, 0.03, s * 0.18], [0.03, 0.12, s * 0.1], [0.08, 0.03, s * 0.03], [0.03, -0.1, 0]], 0.0045, 20), ...fist(SKIN, KNUCKLE, [-0.145, 0.032, s * 0.27], s)]),
    painted(new SphereGeometry(0.032, 18, 10, 0, 7, 0, Math.PI / 2).translate(-0.045, 0.045, -0.13), METAL), painted(new CylinderGeometry(0.034, 0.03, 0.012, 18).translate(-0.045, 0.042, -0.13), DARK), ball(RED, 0.007, [-0.045, 0.079, -0.13]),
    ...basket, painted(new TorusGeometry(0.33, 0.02, 8, 40).translate(0.2, -0.64, 0), DARK), painted(new TorusGeometry(0.3, 0.008, 6, 40).translate(0.2, -0.64, 0), METAL), ...SIDES.map((s) => tube(BODY, [[0.02, -0.14, s * 0.05], [0.2, -0.64, s * 0.05]], 0.013, 6)),
  ] },
};

/* The motorbike: a wide bar with two dials, mirrors and the lamp, and the tank between the knees */
const SPEED_LEAN = 1.05;
const motorbike = {
  elbows: [-0.36, 1.13, 0.46], hands: [-0.085, 0.046, 0.33], skin: false,
  body: [
    ball(BODY, 0.24, [-0.02, 0.87, 0], [1.55, 0.72, 0.78]), box(DARK, [0.3, 0.02, 0.05], [0, 1.041, 0]), ...SIDES.map((s) => tube(CREAM, [[-0.28, 0.95, s * 0.12], [0, 0.995, s * 0.135], [0.24, 0.94, s * 0.1]], 0.008, 16)),
    plate(METAL, 0.042, 0.02, [0.02, 1.052, 0], 0), plate(DARK, 0.016, 0.026, [0.02, 1.052, 0], 0), box(DARK, [0.5, 0.1, 0.27], [-0.55, 0.88, 0]),
  ],
  steer: { at: [0.42, 1.07, 0], lean: 0.35, most: 0.38, parts: [
    tube(METAL, [[-0.1, 0.045, -0.4], [-0.07, 0.05, -0.24], [0, 0.02, -0.09], [0, 0.02, 0.09], [-0.07, 0.05, 0.24], [-0.1, 0.045, 0.4]], 0.016, 40), ...grips(-0.088, 0.046, 0.255, 0.4), box(SOFT, [0.1, 0.03, 0.24], [0.01, 0, 0]),
    ...SIDES.flatMap((s) => [lever(-0.09, 0.046, s, 0.23, 0.4), box(DARK, [0.045, 0.045, 0.05], [-0.07, 0.052, s * 0.225]), ball(s > 0 ? RED : AMBER, 0.008, [-0.094, 0.064, s * 0.222]), ...mirror([-0.05, 0.07, s * 0.24], [0.02, 0.24, s * 0.36]), ball(AMBER, 0.026, [0.14, -0.01, s * 0.2], [1.2, 1, 1]), tube(DARK, [[0.14, -0.01, s * 0.08], [0.14, -0.01, s * 0.19]], 0.008, 4), ...fist(GLOVE, DARK, [-0.085, 0.046, s * 0.33], s), tube(METAL, [[0.06, 0, s * 0.1], [0.26, -0.6, s * 0.1]], 0.02, 6)]),
    ...gauge(0.056, [0.075, 0.075, 0.068], SPEED_LEAN), ...gauge(0.056, [0.075, 0.075, -0.068], SPEED_LEAN, -0.9), ...[-1, 0, 1].map((n) => ball([GREEN, AMBER, "#3a8fd0"][n + 1], 0.006, [0.045, 0.03, n * 0.02])),
    ball(DARK, 0.1, [0.19, -0.02, 0], [0.9, 1, 1]), painted(new TorusGeometry(0.095, 0.012, 8, 28).rotateY(Math.PI / 2).translate(0.24, -0.02, 0), METAL),
    painted(new TorusGeometry(0.36, 0.045, 10, 36, 1.9).rotateZ(0.5).scale(1, 1, 1.7).translate(0.28, -0.72, 0), BODY),
  ] },
  dial: { at: [0.075, 0.075, 0.068], lean: SPEED_LEAN, r: 0.056, turns: true },
};

/* The auto: a scooter's bar behind a flat windscreen, with the fare meter, and marigolds along the top */
const garland = Array.from({ length: 29 }, (_, n) => { const k = n / 28, sag = Math.abs(Math.sin(k * Math.PI * 2)); return ball(n % 2 ? "#f08a1c" : "#f7b928", 0.019 + (n % 3) * 0.002, [0.655, 1.565 - sag * 0.055, -0.48 + k * 0.96]); });
const auto = {
  elbows: [0, 0.98, 0.43], hands: [-0.02, 0.02, 0.27], skin: true,
  body: [
    box(GREEN, [0.06, 0.5, 1.04], [0.9, 0.76, 0]), across(GREEN, 0.1, 1.06, [0.85, 0.97, 0], [1.5, 0.45]), box(DARK, [0.24, 0.02, 0.94], [0.8, 1.018, 0]), box(SOFT, [0.05, 0.34, 0.9], [0.72, 0.82, 0]), box(DARK, [0.05, 0.5, 1], [0.78, 0.48, 0]), box(DARK, [1.5, 0.05, 1.1], [0.1, 0.25, 0]),
    ...SIDES.flatMap((s) => [tube(DARK, [[0.88, 0.98, s * 0.51], [0.69, 1.61, s * 0.51]], 0.022, 6), tube(GREEN, [[0.4, 1, s * 0.6], [0.86, 0.98, s * 0.53]], 0.03, 6), tube(METAL, [[-0.3, 1.64, s * 0.56], [-0.3, 0.8, s * 0.6]], 0.016, 6), ...mirror([0.82, 1.17, s * 0.53], [0.83, 1.25, s * 0.68])]),
    across(DARK, 0.022, 1.04, [0.69, 1.61, 0]), across(DARK, 0.014, 1.02, [0.875, 0.99, 0]), box(YELLOW, [1.9, 0.06, 1.34], [-0.2, 1.74, 0]), box("#2c2f34", [1.84, 0.02, 1.26], [-0.2, 1.7, 0]), box(YELLOW, [0.03, 0.1, 1.34], [0.76, 1.69, 0]), ...[-0.35, 0, 0.35].map((z) => box(SOFT, [1.8, 0.025, 0.03], [-0.2, 1.685, z])),
    tube(DARK, [[0.69, 1.6, -0.06], [0.73, 1.45, -0.02], [0.8, 1.24, 0.1]], 0.007, 10), tube(DARK, [[0.752, 1.38, 0.03], [0.845, 1.1, 0.14]], 0.01, 6), ...garland,
    // The fare meter, with a number that means nothing
    box(DARK, [0.1, 0.13, 0.19], [0.75, 1.1, -0.32]), box("#090b0d", [0.01, 0.07, 0.15], [0.697, 1.115, -0.32]), ...[-0.045, 0, 0.045].flatMap((z) => [0.022, 0, -0.022].map((y) => box(RED, [0.006, 0.005, 0.022], [0.692, 1.115 + y, -0.32 + z]))), ...[-0.045, 0, 0.045].flatMap((z) => SIDES.map((s) => box(RED, [0.006, 0.042, 0.004], [0.692, 1.115, -0.32 + z + s * 0.012]))), box(AMBER, [0.012, 0.014, 0.1], [0.697, 1.055, -0.32]),
    ball(CREAM, 0.026, [0.78, 1.045, 0.34]), ball("#c4553d", 0.034, [0.78, 1.03, 0.34], [1, 0.5, 1]), ...gauge(0.062, [0.74, 1.1, 0.02], 1.1),
  ],
  steer: { at: [0.5, 1.06, 0], lean: 0.3, most: 0.5, parts: [
    ball(GREEN, 0.1, [0.015, 0.01, 0], [0.75, 0.55, 1.9]), across(METAL, 0.014, 0.66, [-0.018, 0.02, 0]), ...grips(-0.02, 0.02, 0.2, 0.34), painted(new CylinderGeometry(0.035, 0.045, 0.6, 14).translate(0.02, -0.33, 0), SOFT), ball(CREAM, 0.03, [0.09, 0.02, 0], [0.5, 1, 1.4]),
    ...SIDES.flatMap((s) => [lever(-0.02, 0.02, s, 0.18, 0.34), ball(s > 0 ? RED : AMBER, 0.01, [-0.045, 0.045, s * 0.15]), ...fist(SKIN, KNUCKLE, [-0.02, 0.02, s * 0.27], s)]),
  ] },
  dial: { at: [0.74, 1.1, 0.02], lean: 1.1, r: 0.062 },
};

/* The car: the driver sits on the right, as on Indian roads */
const R = 0.185, HOLD = 0.3, SEAT = 0.33;
const ring = (colour, r, thin) => painted(new TorusGeometry(r, thin, 12, 48).rotateX(Math.PI / 2), colour);
const car = {
  elbows: [-0.08, 0.93, 0.3], hands: [R * Math.sin(HOLD), 0, R * Math.cos(HOLD)], middle: SEAT, skin: true,
  body: [
    // The bonnet, the edge of the windscreen and the wipers
    box(BODY, [0.98, 0.05, 1.6], [1.5, 0.872, 0], -0.05), ...SIDES.flatMap((s) => [tube(DEEP, [[1.1, 0.915, s * 0.42], [1.5, 0.9, s * 0.38], [1.95, 0.868, s * 0.3]], 0.012, 12), ball(BODY, 0.1, [1.5, 0.84, s * 0.74], [4.6, 0.9, 1])]), box(DARK, [0.09, 0.03, 1.56], [1.04, 0.9, 0]),
    tube(DARK, [[1.03, 0.925, -0.55], [1, 0.95, 0.02]], 0.008, 6), tube(DARK, [[1.03, 0.925, 0.12], [1, 0.95, 0.66]], 0.008, 6),
    // The dashboard with its hood, screen, vents and a strip of wood
    across(DARK, 0.16, 1.6, [0.87, 0.86, 0], [1.25, 0.5]), box(SOFT, [0.08, 0.32, 1.58], [0.72, 0.74, 0], 0.12), box(DARK, [0.06, 0.5, 1.58], [0.78, 0.4, 0]), box(DARK, [1.9, 0.05, 1.6], [-0.1, 0.2, 0]), box("#b98a5c", [0.012, 0.022, 1.5], [0.69, 0.845, 0]), box(DARK, [0.006, 0.006, 0.5], [0.69, 0.76, -0.45]),
    across(DARK, 0.1, 0.46, [0.78, 0.96, SEAT], [1.15, 0.75]), across(SOFT, 0.088, 0.44, [0.755, 0.955, SEAT], [1, 0.72]),
    box(DARK, [0.03, 0.16, 0.28], [0.69, 0.99, -0.1], 0.15), box("#12303d", [0.008, 0.13, 0.25], [0.673, 0.992, -0.1], 0.15), box("#3fb98f", [0.004, 0.012, 0.2], [0.668, 0.985, -0.1], 0.15), box("#3fb98f", [0.004, 0.11, 0.012], [0.668, 0.99, -0.05], 0.15), ball(AMBER, 0.008, [0.666, 0.987, -0.05]),
    ...[-0.68, -0.34, 0.68].flatMap((z) => [box(DARK, [0.012, 0.055, 0.14], [0.683, 0.895, z]), ...[-0.014, 0, 0.014].map((y) => box(PANEL, [0.014, 0.004, 0.125], [0.681, 0.895 + y, z]))]), ...[-0.18, -0.1, -0.02].map((z) => plate(PANEL, 0.02, 0.03, [0.675, 0.8, z], 1.5)),
    ...gauge(0.058, [0.7, 0.985, SEAT - 0.072], 1.2, -0.9), ...gauge(0.058, [0.7, 0.985, SEAT + 0.072], 1.2),
    // Around the windows, with the mirrors
    ...SIDES.flatMap((s) => [tube(SOFT, [[1.05, 0.9, s * 0.79], [0.74, 1.17, s * 0.74], [0.42, 1.42, s * 0.67]], 0.032, 12), box(SOFT, [1.9, 0.07, 0.08], [0, 0.9, s * 0.8]), box(PANEL, [1.9, 0.4, 0.04], [0, 0.68, s * 0.8]), tube(SOFT, [[-0.25, 0.92, s * 0.79], [-0.3, 1.43, s * 0.67]], 0.035, 6), ball(BODY, 0.085, [0.8, 1, s * 0.96], [0.65, 0.8, 1.15]), ball(GLASS, 0.07, [0.768, 1, s * 0.955], [0.45, 0.78, 1.12])]),
    box("#d8d3c7", [1.5, 0.03, 1.36], [-0.33, 1.45, 0]), across(SOFT, 0.026, 1.36, [0.42, 1.425, 0]), ...SIDES.map((s) => box("#c9c3b5", [0.15, 0.014, 0.44], [0.33, 1.412, s * 0.35], 0.1)),
    tube(DARK, [[0.42, 1.42, 0], [0.38, 1.36, 0]], 0.008, 4), ball(DARK, 0.042, [0.37, 1.335, 0], [0.4, 1, 3.1]), ball(GLASS, 0.036, [0.359, 1.335, 0], [0.35, 1, 3.2]),
  ],
  steer: { at: [0.47, 0.975, SEAT], lean: 1.02, most: 1.15, parts: [
    ring(DARK, R, 0.0155), painted(new CylinderGeometry(0.056, 0.062, 0.035, 24).translate(0, -0.008, 0), SOFT), plate(METAL, 0.018, 0.006, [0, 0.012, 0], 0), ...[Math.PI / 2, -Math.PI / 2, Math.PI].map((a) => painted(new BoxGeometry(R - 0.05, 0.014, 0.034).translate((R + 0.05) / 2, -0.006, 0).rotateY(a), PANEL)), painted(new CylinderGeometry(0.03, 0.03, 0.22, 14).translate(0, -0.13, 0), DARK),
    ...SIDES.flatMap((s) => { const a = s * (Math.PI / 2 - HOLD); return [ball(SKIN, 0.042, [R * Math.cos(a), 0.008, R * Math.sin(a)], [1.1, 0.85, 0.95]), ...[-1.5, -0.5, 0.5, 1.5].map((n) => ball(KNUCKLE, 0.017, [(R + 0.022) * Math.cos(a + n * 0.11), 0.016, (R + 0.022) * Math.sin(a + n * 0.11)]))]; }),
  ] },
  dial: { at: [0.7, 0.985, SEAT + 0.072], lean: 1.2, r: 0.058 },
};

export const COCKPITS = Object.fromEntries(Object.entries({ cycle, motorbike, auto, car }).map(([ride, { body, steer, dial, ...more }]) => [ride, {
  ...more, body: mergeGeometries(body), steer: { ...steer, parts: mergeGeometries(steer.parts) }, dial: dial && { ...dial, needle: needle(dial.r) },
}]));
// From the elbow (0) to the wrist (1) along y, in a short sleeve or in a jacket
const arm = (isBare) => mergeGeometries([
  painted(new CylinderGeometry(isBare ? 0.03 : 0.046, isBare ? 0.046 : 0.062, 1, 14).translate(0, 0.5, 0), isBare ? SKIN : "#2f6b57"),
  ...(isBare ? [painted(new CylinderGeometry(0.058, 0.066, 0.3, 14).translate(0, 0.1, 0), BODY)] : [painted(new CylinderGeometry(0.05, 0.052, 0.12, 14).translate(0, 0.93, 0), GLOVE)]),
]);
export const ARMS = { bare: arm(true), jacket: arm(false) };
