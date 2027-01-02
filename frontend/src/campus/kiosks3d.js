// The Nescafe kiosks and the tapri as 3D models, after the project owner's two photographs. Sizes are estimates; the packets and
// posters carry no real brands but the name of the kiosk itself.
// Each is built standing at zero: x to the right along its front, y up, z out of the front edge of its roof.
import { BufferGeometry, CanvasTexture, CircleGeometry, Color, Float32BufferAttribute, Matrix4, PlaneGeometry, SRGBColorSpace, Vector3 } from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { BACK, EAVE } from "./buildings3d";
import { coarse } from "./coarse";
import { kiosks } from "./kiosks";
import { baseOf, levelAt } from "./levels";
import { seated, students } from "./people3d";
import { heightOf, placeById } from "./places";
import { painted, shapesOf } from "./shapes3d";

const weak = navigator.hardwareConcurrency <= 4 || navigator.deviceMemory <= 4;
const fine = shapesOf(weak ? 0.45 : 0.7), plain = shapesOf(0.3);
const WOOD = ["#7a452a", "#6d3b23", "#82492d"], DARK = "#1f2226", METAL = "#a9b0b6", WHITE = "#f6f3ec", RED = "#c8202b", CREAM = "#eadfba", STEEL = "#5c3a31";
const BAGS = ["#e08a1f", "#3f7fd0", "#4ba446", "#c8302a", "#f0c02f", "#8a4fb0"];

// Flat faces of one colour, each with three or four corners that turn left as seen from outside
const faces = (colour, list) => {
  const g = new BufferGeometry();
  g.setAttribute("position", new Float32BufferAttribute(list.flatMap((c) => c.slice(2).flatMap((q, i) => [...c[0], ...c[i + 1], ...q])), 3));
  g.computeVertexNormals();
  return painted(g, colour);
};
const jar = (colour, lid, x, y, z, r = 0.07, h = 0.2) => [plain.turned(colour, [[0.01, y], [r, y + 0.01], [r, y + h]], [1, 1], [x, z], 1), plain.turned(lid, [[r * 0.85, y + h], [r * 0.85, y + h + 0.04], [0.001, y + h + 0.045]], [1, 1], [x, z], 1)];
const packet = (colour, x, y, z, side = 0) => { const g = [plain.block(colour, [0.2, 0.27, 0.07], [0, 0, 0], 4), plain.box(WHITE, [0.15, 0.07, 0.076], [0, 0.02, 0])]; return g.map((p) => (side ? p.rotateY(side) : p).translate(x, y, z)); };
// A palm in a pot: fronds that bend over, with leaflets on both sides
function palm(x, z, pot = DARK) {
  const leaf = [];
  for (let n = 0; n < 9; n += 1) {
    const w = n * 2.4, far = 0.55 + (n % 3) * 0.12, top = 1.15 + (n % 4) * 0.14, c = Math.cos(w), s = Math.sin(w), at = (k) => [x + c * far * k, 0.38 + (top - 0.38) * Math.sin(k * 2.1), z + s * far * k];
    for (let i = 2; i < 10; i += 1) for (const e of [-1, 1]) {
      const a = at(i / 10), b = at((i + 0.5) / 10), long = 0.24 * Math.sin((i / 10.5) * 3.1) + 0.05, tip = [b[0] + c * 0.08 - s * e * long, b[1] - 0.06, b[2] + s * 0.08 + c * e * long];
      leaf.push([a, b, tip], [a, tip, b]);
    }
  }
  return [fine.turned(pot, [[0.01, 0], [0.16, 0.01], [0.21, 0.32], [0.23, 0.33], [0.23, 0.38], [0.19, 0.38], [0.18, 0.33], [0.01, 0.33]], [1, 1], [x, z], 1), plain.limb("#7a6a3f", [x, 0.3, z], [x, 0.62, z], 0.035, 0.02, false), faces("#5b9440", leaf)];
}
const plate = (x, y, z, food) => [plain.disc(WHITE, 0.11, 0.015, [0, 0, 0], 20).rotateX(Math.PI / 2).translate(x, y + 0.01, z), plain.block(food, [0.12, 0.05, 0.08], [x, y + 0.04, z], 3)];
const cup = (x, y, z) => [plain.turned(RED, [[0.034, y], [0.046, y + 0.12]], [1, 1], [x, z], 1), plain.turned("#6b4226", [[0.044, y + 0.112], [0.001, y + 0.113]], [1, 1], [x, z], 1)];
const stool = (x, z) => [fine.turned(RED, [[0.01, 0.4], [0.17, 0.41], [0.175, 0.45], [0.01, 0.46]], [1, 1], [x, z], 1), plain.limb(METAL, [x, 0.02, z], [x, 0.41, z], 0.03, 0.03, false), plain.turned(METAL, [[0.16, 0], [0.15, 0.025], [0.01, 0.04]], [1, 1], [x, z], 1)];
const table = (x, z, r, h) => [fine.turned("#8a5433", [[0.01, h - 0.05], [r, h - 0.05], [r, h], [0.01, h]], [1, 1], [x, z], 1), plain.limb(DARK, [x, 0.02, z], [x, h - 0.04, z], 0.04, 0.04, false), plain.turned(DARK, [[r * 0.6, 0], [r * 0.55, 0.03], [0.01, 0.05]], [1, 1], [x, z], 1)];
const bench = (way) => [...[-0.15, 0, 0.15].map((z) => fine.box("#a8713f", [1.95, 0.05, 0.13], [0, 0.44, z])), ...[-0.75, 0.75].flatMap((x) => [fine.box(DARK, [0.06, 0.42, 0.06], [x, 0.21, -0.15]), fine.box(DARK, [0.06, 0.42, 0.06], [x, 0.21, 0.15]), fine.box(DARK, [0.06, 0.05, 0.36], [x, 0.39, 0])])].map((g) => g.rotateY(-way));

// One picture with all the writing: [left, top, width, height] of each part
const SIZE = 1024, PARTS = { name: [0, 0, 1024, 236], badge: [0, 250, 380, 380], wall: [400, 250, 300, 560], poster: [720, 250, 290, 280], menu: [720, 545, 290, 265], card: [0, 650, 200, 160] };
const uvOf = (g, name) => { const [x, y, w, h] = PARTS[name], uv = g.attributes.uv; for (let i = 0; i < uv.count; i += 1) uv.setXY(i, (x + uv.getX(i) * w) / SIZE, 1 - (y + (1 - uv.getY(i)) * h) / SIZE); return g; };
const sign = (name, wide, high, [x, y, z], turn = 0) => uvOf(new PlaneGeometry(wide, high), name).rotateY(turn).translate(x, y, z);

function nescafe({ half, deep }, drop, top) {
  const solid = [], lit = [], signs = [], back = -(deep - BACK), wide = half - 0.85, isNarrow = half < 4, [l, r] = [-wide + 0.45, isNarrow ? wide - 1.25 : wide * 0.3], front = -BACK, inner = Math.max(back, front - 4.1), floor = 0.24;
  const put = (...a) => solid.push(...a.flat());
  put(fine.box("#a9a59c", [half * 2, drop + 0.12, deep], [0, 0.12 - (drop + 0.12) / 2, -deep / 2]), fine.box("#8f8b83", [half * 2 - 0.9, 0.14, deep - 1], [0, 0.17, -deep / 2]));
  // Walls of upright boards, open at the counter
  const boards = (from, to, low, high, at, along) => { const n = Math.max(1, Math.round((to - from) / 0.34)), one = (to - from) / n; for (let i = 0; i < n; i += 1) { const m = from + (i + 0.5) * one; put(along ? fine.box(WOOD[(i * 2 + 1) % 3], [0.1, high - low, one - 0.015], [at, (low + high) / 2, m]) : fine.box(WOOD[(i * 2 + 1) % 3], [one - 0.015, high - low, 0.1], [m, (low + high) / 2, at])); } };
  boards(-wide, l, floor, EAVE, front); boards(r, wide, floor, EAVE, front); boards(l, r, floor, 0.46, front); boards(-wide, wide, floor, EAVE, back);
  boards(back, front, floor, EAVE, -wide, true); boards(back, front, floor, EAVE, wide, true);
  // Inside: a light back wall with shelves, a counter with pastries behind glass, the coffee machine
  lit.push(fine.box("#d9c39a", [wide * 2 - 0.2, EAVE - floor, 0.04], [0, (EAVE + floor) / 2, inner + 0.08])); put(fine.box("#6f675b", [wide * 2 - 0.1, 0.04, front - inner - 0.1], [0, floor + 0.02, (front + inner) / 2]));
  for (const y of [1.2, 1.62, 2.04]) { put(fine.box(WOOD[1], [r - l, 0.04, 0.3], [(l + r) / 2, y, inner + 0.25])); for (let x = l + 0.15, n = 0; x < r - 0.1; x += 0.19, n += 1) lit.push(...jar(BAGS[(n * 3 + Math.round(y * 5)) % 6], WHITE, x, y + 0.02, inner + 0.25, 0.06, 0.19)); }
  const mid = (l + r) / 2, long = r - l;
  for (const x of [l, mid, r]) put(fine.box(DARK, [0.08, EAVE - 0.46, 0.14], [x, (EAVE + 0.46) / 2, front]));
  for (const y of [0.48, 1.26, 1.86, 2.52]) put(fine.box(DARK, [long, y === 1.26 ? 0.07 : 0.06, y === 1.26 ? 0.7 : 0.14], [mid, y, y === 1.26 ? front - 0.22 : front]));
  put(fine.box(DARK, [long, EAVE - 2.52, 0.1], [mid, (EAVE + 2.52) / 2, front]));
  lit.push(fine.box("#e9eef0", [long - 0.1, 0.72, 0.03], [mid, 0.87, front - 0.55]));
  for (const y of [0.52, 0.76, 1]) { put(fine.box("#cfd8dc", [long - 0.1, 0.02, 0.42], [mid, y, front - 0.3])); for (let x = l + 0.18, n = 0; x < r - 0.12; x += 0.2, n += 1) lit.push(plain.block(["#c98a45", "#a85f2c", "#e3b76a", "#7a4127", "#e9d9c0", "#d0473c"][(n * 5 + Math.round(y * 9)) % 6], [0.14, 0.08, 0.13], [x, y + 0.05, front - 0.2], 3)); }
  for (let x = l + 0.14, n = 0; x < r - 0.1; x += 0.17, n += 1) { const c = ["#f0c02f", "#c8302a", "#7a4127", "#f0c02f", "#e08a1f"][n % 5]; lit.push(...jar(c, RED, x, 1.9, front - 0.18, 0.055, 0.17), ...jar(c, WHITE, x, 2.18, front - 0.18, 0.055, 0.17)); }
  put(fine.box("#39516b", [long, 0.02, 0.3], [mid, 2.16, front - 0.2]));
  put(fine.block("#c9ced2", [0.55, 0.38, 0.4], [r - 0.45, 1.49, front - 0.35], 9), fine.box(RED, [0.56, 0.1, 0.41], [r - 0.45, 1.63, front - 0.35]), fine.box(DARK, [0.34, 0.14, 0.06], [r - 0.45, 1.44, front - 0.14]));
  for (const x of [l + 0.3, l + 0.42, l + 0.36]) put(plain.turned(WHITE, [[0.035, 1.3], [0.05, 1.56]], [1, 1], [x, front - 0.3], 1));
  // The roof: dark ribbed sheets over a white ceiling with lamps
  const e = EAVE + 0.06, m = Math.min(half, deep / 2), isWide = half * 2 >= deep, A = [-half, e, 0], B = [half, e, 0], C = [half, e, -deep], D = [-half, e, -deep], P = isWide ? [m - half, top, -m] : [0, top, -m], Q = isWide ? [half - m, top, -m] : [0, top, m - deep];
  put(faces("#343a41", isWide ? [[A, B, Q, P], [B, C, Q], [C, D, P, Q], [D, A, P]] : [[A, B, P], [B, C, Q, P], [C, D, Q], [D, A, P, Q]]), fine.box("#f3f0e8", [half * 2 - 0.1, 0.05, deep - 0.1], [0, EAVE, -deep / 2]));
  for (const z of [0, -deep]) put(fine.box(DARK, [half * 2, 0.12, 0.05], [0, e - 0.02, z]));
  for (const x of [-half, half]) put(fine.box(DARK, [0.05, 0.12, deep], [x, e - 0.02, -deep / 2]));
  for (let x = -half + 0.12; x < half; x += 0.27) { const f = Math.min(1, (half - Math.abs(x)) / m); for (const s of [1, -1]) put(plain.limb("#434a52", [x, e + 0.02, s > 0 ? 0 : -deep], [x, e + (top - e) * f + 0.02, s > 0 ? -m * f : -deep + m * f], 0.028, 0.028, false)); }
  for (let z = 0.14; z < deep; z += 0.27) { const f = Math.min(1, Math.min(z, deep - z) / m); for (const s of [1, -1]) put(plain.limb("#434a52", [s * half, e + 0.02, -z], [s * (half - m * f), e + (top - e) * f + 0.02, -z], 0.028, 0.028, false)); }
  put(fine.limb(DARK, P, Q, 0.06, 0.06)); for (const [a, b] of [[A, P], [isWide ? D : B, P], [isWide ? B : D, Q], [C, Q]]) put(plain.limb(DARK, a, b, 0.05, 0.05, false));
  for (let i = 0; i < 6; i += 1) lit.push(plain.box("#fff3d0", [0.16, 0.02, 0.16], [-half + 1 + (i * (half * 2 - 2)) / 5, EAVE - 0.035, -0.45]));
  for (let z = -1.8; z > 1 - deep; z -= 1.4) for (const x of [-half + 0.42, half - 0.42]) lit.push(plain.box("#fff3d0", [0.16, 0.02, 0.16], [x, EAVE - 0.035, z]));
  const title = isNarrow ? 0 : mid - 0.3;
  // Name over the counter, the round sign, and the painted wall on the right
  put(fine.box("#14161a", [2.9, 0.68, 0.1], [title, 3.16, 0.02]), fine.box(DARK, [3.3, 0.05, 0.3], [title, 3.56, -0.08])); signs.push(sign("name", 2.86, 0.66, [title, 3.16, 0.08]));
  for (const x of [-1.2, 0.6]) put(plain.limb(DARK, [title + 0.3 + x, 3.1, 0], [title + 0.3 + x, 3.1, -0.6], 0.03, 0.03, false));
  const disc = r + (isNarrow ? 0.64 : 0.68); put(fine.disc("#dfe6f2", 0.5, 0.08, [disc, 1.95, front + 0.1], 32)); signs.push(uvOf(new CircleGeometry(0.48, 32), "badge").translate(disc, 1.95, front + 0.146));
  if (!isNarrow) { put(fine.box(DARK, [0.62, 0.9, 0.04], [wide - 0.5, 1.75, front + 0.07])); signs.push(sign("menu", 0.56, 0.84, [wide - 0.5, 1.75, front + 0.096])); }
  put(fine.box("#2b2e30", [0.05, 2.3, 1.7], [wide + 0.07, 1.5, front - 1.1])); signs.push(sign("wall", 1.6, 2.24, [wide + 0.1, 1.5, front - 1.1], Math.PI / 2));
  put(fine.box("#4c2a19", [0.06, 2.02, 0.95], [-wide - 0.06, floor + 1.01, -deep / 2]), fine.ball(METAL, 0.035, -wide - 0.11, 1.25, -deep / 2 + 0.36), fine.box("#a9a59c", [0.7, 0.12, 1.3], [-wide - 0.4, 0.18, -deep / 2])); // the back door
  // Marigolds along the edge of the roof, palms and a board with posters
  for (let i = 0; i < 6; i += 1) for (let n = 0; n < 15; n += 1) { const q = n / 15, x = -half + ((i + q) * half * 2) / 6; put(plain.ball(n % 3 ? "#ef8a1d" : "#f6c12c", 0.062, x, e - 0.05 - 1.45 * q * (1 - q), 0.07)); }
  const post = isNarrow ? -half + 0.6 : -half + 0.95, out = isNarrow ? 2.45 : 0.75;
  put(...palm(-half + 0.3, 0.45), ...palm(half - 0.55, 0.4), ...[-0.5, 0.5].flatMap((x) => [fine.box(DARK, [0.05, 1.75, 0.05], [post + x, 0.9, out]), fine.box(DARK, [0.05, 0.05, 0.55], [post + x, 0.05, out])]), fine.box(DARK, [1.05, 1.1, 0.04], [post, 1.2, out]));
  signs.push(sign("poster", 0.96, 1, [post, 1.2, out + 0.025]), sign("poster", 0.96, 1, [post, 1.2, out - 0.025], Math.PI));
  return { solid, lit, signs, sellers: [[l + long * 0.3, 0], [l + long * 0.78, 1]].map(([x, n]) => ({ n, spot: [x, front - 1], high: floor + 0.04, way: -Math.PI / 2 })) };
}

function tapri({ half, deep }, drop) {
  const solid = [], lit = [], signs = [], front = -0.3, tall = 2.5, [l, r] = [-half + 1.05, half - 0.75], mid = (l + r) / 2, long = r - l;
  const put = (...a) => solid.push(...a.flat());
  put(fine.box("#a3a098", [half * 2, drop + 0.12, deep], [0, 0.12 - (drop + 0.12) / 2, -deep / 2]), fine.box("#b3b0a8", [half * 2, 0.16, 0.55], [0, 0.07, 0.25]));
  // Cream walls around a room that is open to the front, with the shutter rolled up
  for (const [x0, x1] of [[-half, l], [r, half]]) put(fine.box(CREAM, [x1 - x0, tall, 0.14], [(x0 + x1) / 2, tall / 2, front]));
  for (const x of [-half + 0.07, half - 0.07]) put(fine.box(CREAM, [0.14, tall, deep - 0.4], [x, tall / 2, (front - deep) / 2]));
  put(fine.box(CREAM, [half * 2, tall, 0.14], [0, tall / 2, -deep + 0.1]), fine.box("#8b8578", [long + 1.5, 0.03, deep - 0.6], [0, 0.135, (front - deep) / 2]));
  lit.push(fine.box("#4a3c33", [half * 2 - 0.3, tall - 0.2, 0.04], [0, tall / 2, -deep + 0.2]));
  for (const x of [l, r]) put(fine.box(STEEL, [0.13, tall, 0.2], [x, tall / 2, front + 0.03]));
  for (let i = 0; i < 6; i += 1) put(fine.box(i % 2 ? "#4d312a" : STEEL, [long, 0.085, 0.1 + (i % 2) * 0.03], [mid, tall - 0.05 - i * 0.085, front + 0.05]));
  put(fine.limb(STEEL, [l, tall - 0.02, front + 0.1], [r, tall - 0.02, front + 0.1], 0.13, 0.13, false));
  // A roof of ribbed sheets that reaches over the step
  const slope = (z) => 2.72 - (0.55 - z) * 0.035, sheet = (y, colour) => faces(colour, [[[-half - 0.1, slope(0.55) + y, 0.55], [half + 0.1, slope(0.55) + y, 0.55], [half + 0.1, slope(-deep) + y, -deep - 0.1], [-half - 0.1, slope(-deep) + y, -deep - 0.1]]]);
  put(sheet(0.03, "#8f979c"), fine.box("#767e84", [half * 2 + 0.2, 0.05, deep + 0.6], [0, 0, 0]).rotateX(-0.035).translate(0, slope((0.55 - deep) / 2) - 0.02, (0.45 - deep) / 2));
  for (let x = -half; x <= half; x += 0.24) put(plain.limb("#a5adb2", [x, slope(0.55) + 0.03, 0.55], [x, slope(-deep) + 0.03, -deep - 0.1], 0.03, 0.03, false));
  for (const x of [-half + 0.1, half - 0.1]) put(plain.limb(STEEL, [x, 2.1, front + 0.1], [x, slope(0.5) - 0.05, 0.48], 0.025, 0.025, false));
  // Shelves full of packets inside
  for (const y of [0.75, 1.2, 1.65]) { put(fine.box("#6b4a33", [long + 1, 0.04, 0.35], [mid, y, -deep + 0.45])); for (let x = l - 0.3, n = 0; x < r + 0.3; x += 0.23, n += 1) lit.push(...packet(BAGS[(n * 2 + Math.round(y * 7)) % 6], x, y + 0.17, -deep + 0.42)); }
  // The wooden counter with the kettle, and the white one on wheels with its jars
  put(fine.box("#a9713f", [1.15, 0.84, 0.6], [l + 0.68, 0.56, front + 0.02]), fine.box(WHITE, [1.3, 0.05, 0.72], [l + 0.68, 1, front + 0.04]), fine.box(DARK, [0.36, 0.08, 0.34], [l + 1, 1.06, front]), fine.turned(METAL, [[0.02, 1.1], [0.14, 1.11], [0.15, 1.2], [0.1, 1.32], [0.03, 1.34]], [1, 1], [l + 1, front], 1), fine.limb(METAL, [l + 1.1, 1.16, front], [l + 1.27, 1.3, front], 0.025, 0.018, false), fine.tube(DARK, [[l + 0.9, 1.3, front], [l + 1, 1.44, front], [l + 1.1, 1.3, front]], 0.014, 8), ...jar("#e8a53a", RED, l + 0.3, 1.03, front + 0.05, 0.08, 0.2), ...jar("#c98a45", RED, l + 0.5, 1.03, front + 0.12, 0.08, 0.2));
  put(fine.box(WHITE, [0.2, 0.26, 0.02], [l + 0.72, 1.16, front + 0.24])); signs.push(sign("card", 0.19, 0.24, [l + 0.72, 1.16, front + 0.252]));
  const cart = r - 1.05, wide = 1.65, face = front + 0.42;
  put(fine.box(WHITE, [wide, 0.88, 0.7], [cart, 0.7, front + 0.06]), fine.box("#eceae4", [wide + 0.06, 0.04, 0.76], [cart, 1.16, front + 0.06]));
  for (const [y, h] of [[0.36, 0.05], [0.47, 0.1], [0.58, 0.03]]) put(fine.box(RED, [wide + 0.01, h, 0.71], [cart, y, front + 0.06]));
  for (let i = 0; i < 5; i += 1) put(fine.box(RED, [0.24 - i * 0.015, 0.028, 0.012], [cart, 0.98 - i * 0.05, face]));
  for (const x of [-0.7, 0.7]) for (const z of [-0.2, 0.3]) put(fine.disc(RED, 0.085, 0.05, [cart + x, 0.2, front + z], 16), fine.disc(WHITE, 0.04, 0.056, [cart + x, 0.2, front + z], 12));
  for (let i = 0; i < 9; i += 1) put(...jar(["#8fbf3f", "#e08a1f", "#c8302a", "#f0c02f", "#7a4127"][i % 5], [RED, DARK, "#3f9a4a"][i % 3], cart - 0.7 + i * 0.175, 1.18, front + 0.16 + (i % 2) * 0.1, 0.07, 0.23));
  // Strings of packets on both sides, and one more row hanging inside
  for (let c = 0; c < 4; c += 1) for (let n = 0; n < 6; n += 1) put(...packet(c === 1 ? (n % 2 ? "#3f7fd0" : "#5b9be0") : ["#e07a22", "", "#4ba446", "#c8302a"][c], -half + 0.17 + c * 0.225, 2.02 - n * 0.29 + (c % 2) * 0.06, front + 0.13));
  for (let c = 0; c < 2; c += 1) for (let n = 0; n < 4; n += 1) put(...packet(c ? "#e08a1f" : "#3552a8", r + 0.24 + c * 0.24, 1.98 - n * 0.29, front + 0.13));
  for (let n = 0; n < 7; n += 1) lit.push(...packet(BAGS[(n * 5 + 1) % 6], r - 1.55 + n * 0.22, 1.86, front - 0.55));
  for (const x of [-half + 0.5, r + 0.36]) put(plain.limb(DARK, [x - 0.42, 2.2, front + 0.12], [x + 0.42, 2.2, front + 0.12], 0.008, 0.008, false));
  // Small lamps on a wire below the shutter
  for (let i = 0; i < 4; i += 1) { const a = l + (i * long) / 4, at = (q) => [a + (q * long) / 4, 2.03 - 0.9 * q * (1 - q), front + 0.19]; put(plain.tube("#cfc8b6", [0, 0.25, 0.5, 0.75, 1].map(at), 0.007, 20)); for (let n = 0; n < 6; n += 1) lit.push(plain.ball("#ffe9a8", 0.022, ...at((n + 0.5) / 6))); }
  put(...palm(-half + 0.35, 0.72, "#6fb0cc").map((g) => g.scale(0.85, 0.75, 0.85).translate(-0.4, 0.02, 0.1)));
  return { solid, lit, signs, sellers: [{ n: 0, spot: [cart - 0.1, front - 0.75], high: 0.15, way: -Math.PI / 2 }] };
}

const all = { solid: [], lit: [], signs: [] }, people = [0, 1, 2, 3].map(() => []), sellers = [[], []], SIZE_UP = new Vector3(1.06, 1.06, 1.06);
const PAINTS = ["#3f7fd0", "#f0b93a", "#57a773", "#e88ba6", "#f4f1ea", "#8f63c0", "#e5533d", "#2aa6a6"].map((c) => new Color(c));
let seat = 0;
for (const k of kiosks) {
  const place = placeById.get(k.id), base = baseOf(place), ring = place.ring, isTapri = k.id === "tapri", [x, y] = k.mid;
  const drop = base - Math.min(...ring.slice(1).flatMap((b, i) => [0, 0.25, 0.5, 0.75].map((t) => levelAt([ring[i][0] + (b[0] - ring[i][0]) * t, ring[i][1] + (b[1] - ring[i][1]) * t])))) + 0.4;
  const own = isTapri ? tapri(k, drop) : nescafe(k, drop, heightOf(place)), stand = new Matrix4().makeRotationY(k.turn).setPosition(x, base, -y);
  const highAt = (u, v) => levelAt(k.at(u, v)) - base + 0.11, lay = (list, u, v) => own.solid.push(...list.map((g) => g.translate(0, highAt(u, v), 0)));
  const sit = (u, v, look, high = 0) => { const [a, b] = k.at(u, v), n = seat % 4; people[n].push({ at: new Matrix4().makeRotationY(k.turn - look).scale(SIZE_UP).setPosition(a, base + highAt(u, v) + high, -b), tint: PAINTS[(seat * 3) % PAINTS.length] }); seat += 1; };
  k.tables.forEach(([u, v], i) => {
    lay([...table(u, v, 0.42, 0.74), ...plate(u - 0.08, 0.74, v + 0.14, ["#d9a04a", "#b5652a", "#e3c07a"][i % 3]), ...cup(u + 0.2, 0.74, v - 0.1), ...packet("#f0c02f", 0, 0, 0).map((g) => g.rotateX(-1.5).translate(u + 0.12, 0.79, v + 0.2))], u, v);
    for (let n = 0; n < 3; n += 1) { const w = i * 1.3 + 0.5 + (n * 2 * Math.PI) / 3, p = [u + Math.cos(w) * 0.78, v + Math.sin(w) * 0.78]; lay(stool(...p), ...p); if (n < 2 || i === 1) sit(...p, w + Math.PI); }
  });
  k.high.forEach(([u, v]) => lay([...table(u, v, 0.33, 1.08), ...plate(u, 1.08, v - 0.1, "#c98a45"), ...cup(u + 0.05, 1.08, v + 0.15)], u, v));
  k.benches.forEach(({ spot: [u, v], way, guests }) => { lay(bench(way).map((g) => g.translate(u, 0, v)), u, v); guests.forEach((g) => sit(u + Math.cos(way) * g, v + Math.sin(way) * g, way === 0 ? -Math.PI / 2 : 0)); });
  for (const s of own.sellers) { const [a, b] = k.at(...s.spot); sellers[s.n].push({ at: new Matrix4().makeRotationY(k.turn - Math.PI / 2).setPosition(a, base + s.high, -b), tint: PAINTS[isTapri ? 4 : 6] }); }
  for (const name of Object.keys(all)) { const g = mergeGeometries(own[name].map((p) => (p.index ? p.toNonIndexed() : p))).applyMatrix4(stand); all[name].push({ id: k.id, geometry: g }); }
}
export const kioskParts = all;
const group = (geometry, list) => { geometry.userData.far = coarse(geometry, 0.1); return { colour: "flower", geometry, at: list.map((p) => p.at), tints: list.map((p) => p.tint) }; };
export const kioskPeople = [...seated.map((g, i) => [g, people[i]]), [students[0], sellers[0]], [students[3], sellers[1]]].filter(([, list]) => list.length).map(([g, list]) => group(g.clone(), list));

export function paintSigns() {
  const canvas = document.createElement("canvas"), pen = canvas.getContext("2d"), box = (name, colour) => { const [x, y, w, h] = PARTS[name]; pen.fillStyle = colour; pen.fillRect(x, y, w, h); return [x, y, w, h]; };
  canvas.width = canvas.height = SIZE;
  const write = (text, x, y, size, colour, { weight = 700, face = "Inter, system-ui, sans-serif", wide } = {}) => { pen.fillStyle = colour; pen.font = `${weight} ${size}px ${face}`; pen.fillText(text, x, y, wide); };
  // The name in white with a line over it and a red accent
  const name = (x, y, size) => { write("NESCAFÉ", x, y, size, "#ffffff", { weight: 800, face: "'Trebuchet MS', Inter, sans-serif" }); const long = pen.measureText("NESCAFÉ").width; pen.fillRect(x - long * 0.36, y - size * 0.56, long * 0.72, size * 0.07); pen.fillStyle = "#d8202c"; pen.beginPath(); pen.ellipse(x + long * 0.45, y - size * 0.52, size * 0.06, size * 0.17, 0.45, 0, 7); pen.fill(); };
  const mug = (x, y, r, colour = "#c8202b") => { pen.fillStyle = colour; pen.beginPath(); pen.moveTo(x - r, y - r); pen.lineTo(x + r, y - r); pen.lineTo(x + r * 0.72, y + r * 1.1); pen.lineTo(x - r * 0.72, y + r * 1.1); pen.fill(); pen.fillStyle = "#5b3420"; pen.beginPath(); pen.ellipse(x, y - r, r, r * 0.26, 0, 0, 7); pen.fill(); pen.strokeStyle = "#ffffffaa"; pen.lineWidth = r * 0.1; for (const s of [-0.35, 0.35]) { pen.beginPath(); pen.moveTo(x + r * s, y - r * 1.4); pen.quadraticCurveTo(x + r * (s + 0.3), y - r * 1.8, x + r * s, y - r * 2.2); pen.stroke(); } };
  pen.textAlign = "center"; pen.textBaseline = "middle";
  let [x, y, w, h] = box("name", "#14161a"); name(x + w / 2, y + h / 2 + 14, 176);
  [x, y, w] = box("badge", "#7f9cc9"); name(x + w / 2, y + 122, 62); write("Freshly brewed", x + w / 2, y + 205, 40, "#ffffff"); write("coffee", x + w / 2, y + 252, 40, "#ffffff"); mug(x + w / 2, y + 325, 18, "#ffffff");
  [x, y, w] = box("wall", "#2b2e30"); name(x + w / 2, y + 62, 52); for (const [i, t] of ["Let's meet", "over coffee"].entries()) write(t, x + w / 2, y + 170 + i * 50, 44, "#ffffff", { weight: 400, face: "'Segoe Script', 'Brush Script MT', cursive", wide: w - 30 });
  for (const [a, b, r, c] of [[80, 370, 34, "#d9b48a"], [165, 340, 30, "#b5713c"], [225, 400, 36, "#efe0c8"], [110, 460, 36, "#8a4b28"], [200, 490, 32, "#d9904a"]]) { pen.fillStyle = "#f4efe6"; pen.beginPath(); pen.arc(x + a, y + b, r, 0, 7); pen.fill(); pen.fillStyle = c; pen.beginPath(); pen.arc(x + a, y + b, r * 0.78, 0, 7); pen.fill(); }
  [x, y, w, h] = box("poster", "#1f6fb5"); write("Coffee and tea", x + w / 2, y + 30, 32, "#ffffff"); mug(x + 90, y + 105, 24); mug(x + 200, y + 105, 24, "#7a4127"); pen.fillStyle = "#f4c52b"; pen.fillRect(x, y + h / 2 + 8, w, h / 2 - 8); write("Hot snacks", x + w / 2, y + 185, 36, "#b3202a"); for (const [i, c] of ["#c8302a", "#4ba446", "#d9802a", "#c8302a", "#7a4127"].entries()) { pen.fillStyle = c; pen.beginPath(); pen.arc(x + 45 + i * 50, y + 240, 17, 0, 7); pen.fill(); }
  [x, y, w] = box("menu", "#1b1d1f"); write("Menu", x + w / 2, y + 34, 38, "#f4c52b"); ["Coffee", "Cold coffee", "Tea", "Maggi", "Sandwich"].forEach((t, i) => write(t, x + w / 2, y + 84 + i * 38, 29, "#f6f3ec", { weight: 500 }));
  [x, y, w] = box("card", "#fbfaf6"); write("Chai", x + w / 2, y + 50, 48, "#7a4127"); write("Snacks", x + w / 2, y + 110, 40, "#c8302a", { wide: w - 20 });
  const texture = new CanvasTexture(canvas);
  texture.colorSpace = SRGBColorSpace; texture.anisotropy = 8;
  return texture;
}
