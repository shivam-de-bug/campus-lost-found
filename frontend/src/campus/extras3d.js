// The entry of the Girls Hostel with its stairs and guard, and the rack with a bronze plate for every batch.
// Both after the project owner's words and picture; sizes are estimates.
import { BoxGeometry, BufferGeometry, CanvasTexture, CylinderGeometry, Float32BufferAttribute, Matrix4, Quaternion, SRGBColorSpace, Vector3 } from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { levelAt } from "./levels";
import { chargers } from "./parking";
import { prism } from "./solids";
import { entryTop } from "./surface";
import { guardModel } from "./vehicles3d";
import { hostelEntry, rack } from "./yards";

const parts = new Map();
const add = (colour, geometry) => {
  const g = geometry.index ? geometry.toNonIndexed() : geometry;
  g.deleteAttribute("uv");
  parts.set(colour, [...(parts.get(colour) || []), g]);
};
const point = ([x, y], high) => new Vector3(x, high, -y);
const bar = (colour, a, b, r) => {
  const way = b.clone().sub(a), long = way.length();
  add(colour, new CylinderGeometry(r, r, long, 6).applyQuaternion(new Quaternion().setFromUnitVectors(new Vector3(0, 1, 0), way.normalize())).translate((a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2));
};

export const guards = [];
if (hostelEntry) {
  const { at, foot, landing, wide, long, turn } = hostelEntry, { high, low } = entryTop, under = low - 1.2;
  const plate = (s0, s1, o0, o1) => [at(s0, o0), at(s1, o0), at(s1, o1), at(s0, o1)];
  const STEPS = 20, tread = (landing - foot) / STEPS, rise = (high - low) / STEPS;
  add("step", prism(plate(-0.7, foot, 0.02, wide), under, low));
  for (let i = 0; i < STEPS; i += 1) add("step", prism(plate(foot + i * tread, foot + (i + 1) * tread, 0.02, wide), under, low + (i + 1) * rise));
  add("step", prism(plate(landing, long, 0.02, wide), under, high));
  add("concrete", prism(plate(landing, long + 0.25, wide, wide + 0.25), under, high + 0.3)); add("concrete", prism(plate(long, long + 0.25, 1.3, wide), under, high + 0.3)); // open beside the hostel, towards the stairs behind it
  const upAt = (s) => low + (high - low) * Math.min(1, Math.max(0, (s - foot) / (landing - foot)));
  for (let i = 0; i < STEPS; i += 1) add("concrete", prism(plate(foot + i * tread, foot + (i + 1) * tread, wide, wide + 0.25), under, low + (i + 1) * rise + 0.3)); // the wall beside the steps
  const posts = [foot, foot + 2, foot + 4, landing, landing + 2, long].map((s) => [at(s, wide + 0.12), upAt(s) + 0.25]).concat([[at(long + 0.12, 1.4), high + 0.25]]);
  posts.forEach(([p, h], i) => { bar("frame", point(p, h), point(p, h + 0.95), 0.05); if (i) for (const k of [0.5, 0.95]) bar("frame", point(posts[i - 1][0], posts[i - 1][1] + k), point(p, h + k), 0.045); });
  // The guard sits behind a desk and looks at whoever comes up
  const [x, y] = at(long - 0.75, 1.5);
  guards.push({ geometry: guardModel, at: [new Matrix4().makeRotationY(turn + Math.PI).setPosition(x, high, -y)] });
}

// Every summer another batch of B.Tech. passes out, four years after it came, and its plate is added. The first came in 2008.
const FIRST = 2008, ACROSS = 5;
export const lastBatch = (now = new Date()) => now.getFullYear() - (now.getMonth() >= 6 ? 4 : 5);
const batches = Array.from({ length: Math.max(0, lastBatch() - FIRST + 1) }, (_, i) => FIRST + i), ROWS = Math.max(4, Math.ceil(batches.length / ACROSS));
const WIDE = 1.38, LONG = 0.98; // of a plate with the space beside it
const plateAt = rack && (() => {
  const ground = levelAt(rack.middle) + 0.1, tall = ROWS * LONG + 0.5, lean = 0.78; // radians from level
  // `u` across, `k` metres up along the leaning rack, `off` out of it
  return (u, k, off = 0) => { const v = 1.35 - k * Math.cos(lean) + off * Math.sin(lean), [x, y] = rack.at(u, v); return { p: new Vector3(x, ground + 0.45 + k * Math.sin(lean) + off * Math.cos(lean), -y), tall, ground }; };
})();
if (rack) {
  const { tall, ground } = plateAt(0, 0), half = (ACROSS * WIDE) / 2 + 0.12, foot = (p) => new Vector3(p.x, ground - 0.3, p.z);
  for (const u of [-half, half]) {
    const [low, high] = [plateAt(u, 0).p, plateAt(u, tall).p];
    bar("entry", low, high, 0.075); bar("entry", foot(low), low, 0.075); bar("entry", foot(high), high, 0.075);
    const mid = plateAt(u, tall * 0.55).p; bar("entry", foot(mid), mid, 0.06);
    for (const p of [low, high, mid]) add("entry", new BoxGeometry(0.34, 0.06, 0.34).translate(p.x, ground + 0.03, p.z));
  }
  for (let r = 0; r <= ROWS * 2; r += 1) { const k = 0.25 + (r * LONG) / 2; bar("entry", plateAt(-half, k).p, plateAt(half, k).p, r % 2 ? 0.035 : 0.05); }
  bar("entry", plateAt(-half, tall).p, plateAt(half, tall).p, 0.075);
}
// The charging points for electric cars: a cabinet with a screen, a lightning mark, a green lamp and its cable
for (const { at: [x, y], turn } of chargers) {
  const ground = levelAt([x, y]) + 0.1, c = Math.cos(turn), s = Math.sin(turn), to = (u, w, h) => new Vector3(x + u * c - w * s, ground + h, -(y + u * s + w * c));
  const block = (colour, [deep, high, wide], [u, h, w]) => add(colour, new BoxGeometry(deep, high, wide).translate(u, h, -w).rotateY(turn).translate(x, ground, -y));
  block("concrete", [0.7, 0.18, 0.9], [0, 0.07, 0]); block("trim", [0.36, 1.75, 0.62], [0, 1.03, 0]); block("entry", [0.38, 0.2, 0.64], [0, 1.8, 0]); block("entry", [0.38, 0.1, 0.64], [0, 0.3, 0]);
  block("ink", [0.02, 0.34, 0.42], [0.19, 1.45, 0]); block("charging", [0.02, 0.26, 0.34], [0.2, 1.45, 0]);
  const bolt = [[0.06, 1.16], [-0.1, 0.84], [-0.01, 0.84], [-0.06, 0.58], [0.1, 0.92], [0.01, 0.92]].map(([w, h]) => to(0.2, w, h));
  const mark = new BufferGeometry().setFromPoints([0, 1, 2, 0, 2, 5, 2, 3, 4, 2, 4, 5].map((i) => bolt[i])); mark.computeVertexNormals(); add("accent", mark);
  const cable = [[0.1, 0.33, 1.3], [0.16, 0.42, 0.8], [0.2, 0.44, 0.42], [0.26, 0.38, 0.5], [0.24, 0.35, 0.95]].map((p) => to(...p));
  cable.slice(1).forEach((p, i) => bar("ink", cable[i], p, 0.03)); block("ink", [0.12, 0.26, 0.09], [0.16, 1.05, 0.36]);
}
export const extras = [...parts].map(([colour, list]) => ({ colour, geometry: mergeGeometries(list) }));

// The plates: an oval of bronze each, with its own part of one picture that holds all the writing
const EDGES = 28;
export const plates = rack && batches.length > 0 && (() => {
  const at = [], uv = [], rim = [];
  batches.forEach((_, i) => {
    const c = i % ACROSS, row = Math.floor(i / ACROSS), u = (c - (ACROSS - 1) / 2) * WIDE, k = 0.25 + (ROWS - row - 0.5) * LONG;
    const spot = (w, off, size = 1) => plateAt(u + Math.cos(w) * 0.64 * size, k + Math.sin(w) * 0.465 * size, off).p;
    const own = (w) => [(c + 0.5 + Math.cos(w) * 0.5) / ACROSS, 1 - (row + 0.5 - Math.sin(w) * 0.5) / ROWS];
    for (let n = 0; n < EDGES; n += 1) {
      const a = (n * 2 * Math.PI) / EDGES, b = ((n + 1) * 2 * Math.PI) / EDGES;
      at.push(plateAt(u, k, 0.16).p, spot(a, 0.16), spot(b, 0.16)); uv.push((c + 0.5) / ACROSS, 1 - (row + 0.5) / ROWS, ...own(a), ...own(b));
      rim.push(spot(a, 0.05), spot(b, 0.05), spot(b, 0.16), spot(a, 0.05), spot(b, 0.16), spot(a, 0.16));
    }
  });
  const face = new BufferGeometry().setFromPoints(at), side = new BufferGeometry().setFromPoints(rim);
  face.setAttribute("uv", new Float32BufferAttribute(uv, 2));
  face.computeVertexNormals(); side.computeVertexNormals();
  return { face, side };
})();
export function paintPlates() {
  const W = 320, H = 232, canvas = document.createElement("canvas"), pen = canvas.getContext("2d");
  canvas.width = W * ACROSS; canvas.height = H * ROWS;
  pen.fillStyle = "#6f4a26"; pen.fillRect(0, 0, canvas.width, canvas.height);
  batches.forEach((year, i) => {
    const x = ((i % ACROSS) + 0.5) * W, y = (Math.floor(i / ACROSS) + 0.5) * H, glow = pen.createRadialGradient(x - 40, y - 40, 10, x, y, 170);
    glow.addColorStop(0, "#9a6c3a"); glow.addColorStop(1, "#63401f");
    pen.fillStyle = glow; pen.fillRect(x - W / 2, y - H / 2, W, H);
    pen.strokeStyle = "#c4935a"; pen.lineWidth = 9; pen.beginPath(); pen.ellipse(x, y, W / 2 - 7, H / 2 - 7, 0, 0, Math.PI * 2); pen.stroke();
    pen.fillStyle = pen.strokeStyle = "#f6dca6";
    for (const n of [0, 1, 2]) pen.fillRect(x - 60 + n * 23, y - 78, 17, 52); // the letters IIITD
    pen.fillRect(x + 9, y - 78, 42, 11); pen.fillRect(x + 9, y - 67, 15, 41);
    pen.lineWidth = 13; pen.beginPath(); pen.moveTo(x + 32, y - 33); pen.ellipse(x + 38, y - 52, 20, 19.5, 0, Math.PI / 2, -Math.PI / 2.6, true); pen.stroke();
    pen.textAlign = "center"; pen.textBaseline = "middle"; pen.font = "700 31px Georgia, 'Times New Roman', serif"; pen.fillText("B.TECH", x, y + 1);
    pen.font = "700 37px Georgia, 'Times New Roman', serif"; pen.fillText(`CLASS OF ${year}`, x, y + 42, W - 44);
  });
  const texture = new CanvasTexture(canvas);
  texture.colorSpace = SRGBColorSpace; texture.anisotropy = 8;
  return texture;
}
