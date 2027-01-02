// Leaves for the 3D map: every crown, bush and hedge is a plain dark core with pictures of leaves around it. The pictures
// always face the one who looks, so a plant looks full from all sides with few triangles. All pictures are drawn here, once.
import { BufferGeometry, CustomBlending, DataTexture, DoubleSide, Float32BufferAttribute, IcosahedronGeometry, LinearFilter, LinearMipmapLinearFilter, OneFactor, OneMinusSrcAlphaFactor, SRGBColorSpace, Vector3 } from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";

const weak = navigator.hardwareConcurrency <= 4 || navigator.deviceMemory <= 4;
let seed = 11;
const random = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };

// --- The pictures: grey, because the plant gives the colour ---
const COLS = 4, ROWS = 2, CELL = { broad: 0, fine: 1, blossom: 2, frond: 3, dense: 4, flower: 5, plain: 6 };
const grey = (v) => { const c = Math.round(Math.min(1, v) * 255); return `rgb(${c} ${c} ${c})`; };
function leafShape(pen, x, y, way, long, wide, light) {
  pen.save(); pen.translate(x, y); pen.rotate(way);
  pen.fillStyle = grey(light);
  pen.beginPath(); pen.moveTo(0, 0); pen.bezierCurveTo(long * 0.2, -wide, long * 0.75, -wide * 0.9, long, 0); pen.bezierCurveTo(long * 0.75, wide * 0.9, long * 0.2, wide, 0, 0); pen.fill(); // with a round tip
  pen.strokeStyle = grey(light * 0.97); pen.lineWidth = Math.max(0.6, wide * 0.12);
  pen.beginPath(); pen.moveTo(long * 0.08, 0); pen.lineTo(long * 0.86, 0); pen.stroke();
  pen.restore();
}
// Leaves from the middle outwards, the lighter ones on top
const clump = (pen, s, count, long, wide) => {
  for (let i = 0; i < count; i += 1) {
    const k = i / count, w = random() * 6.283, r = s * 0.34 * Math.sqrt(random()) * (1.05 - k * 0.25);
    leafShape(pen, s / 2 + Math.cos(w) * r, s / 2 + Math.sin(w) * r, w + (random() - 0.5) * 1.9, s * long * (0.8 + random() * 0.4), s * wide * (0.8 + random() * 0.4), 0.84 + k * 0.1 + random() * 0.04);
  }
};
const petals = (pen, x, y, r, light, middle) => {
  for (let i = 0; i < 6; i += 1) { const w = (i * 6.283) / 6 + x; pen.fillStyle = grey(light - (i % 2) * 0.08); pen.beginPath(); pen.ellipse(x + Math.cos(w) * r * 0.52, y + Math.sin(w) * r * 0.52, r * 0.52, r * 0.36, w, 0, 6.283); pen.fill(); }
  pen.fillStyle = middle; pen.beginPath(); pen.arc(x, y, r * 0.3, 0, 6.283); pen.fill();
};
const DRAW = {
  broad: (pen, s) => clump(pen, s, 190, 0.115, 0.034),
  fine: (pen, s) => clump(pen, s, 300, 0.09, 0.025),
  blossom: (pen, s) => { for (let i = 0; i < 34; i += 1) { const w = random() * 6.283, r = s * 0.36 * Math.sqrt(random()); petals(pen, s / 2 + Math.cos(w) * r, s / 2 + Math.sin(w) * r, s * 0.085, 0.72 + (i / 34) * 0.28, grey(0.6)); } },
  // A palm leaf: its stem along x, and narrow leaflets on both sides
  frond: (pen, s) => {
    for (const side of [1, -1]) for (let i = 0; i < 26; i += 1) { const k = i / 25; leafShape(pen, s * (0.05 + k * 0.82), s / 2, side * (1.15 - k * 0.75), s * 0.42 * Math.sin(0.5 + k * 2.2), s * 0.034, 0.78 + random() * 0.2); }
    pen.strokeStyle = grey(0.95); pen.lineWidth = s * 0.018; pen.beginPath(); pen.moveTo(0, s / 2); pen.lineTo(s * 0.9, s / 2); pen.stroke();
  },
  dense: (pen, s) => {
    pen.fillStyle = grey(0.8); pen.fillRect(-4, -4, s + 8, s + 8);
    for (let i = 0; i < 760; i += 1) { const k = i / 760, x = random() * s, y = random() * s, w = random() * 6.283, light = 0.82 + k * 0.1 + random() * 0.04; for (const [a, b] of [[0, 0], [s, 0], [-s, 0], [0, s], [0, -s]]) if (x + a > -s * 0.1 && x + a < s * 1.1 && y + b > -s * 0.1 && y + b < s * 1.1) leafShape(pen, x + a, y + b, w, s * 0.075, s * 0.027, light); }
  },
  flower: (pen, s) => petals(pen, s / 2, s / 2, s * 0.44, 1, "#ffd76a"),
  plain: (pen, s) => { pen.fillStyle = "#ffffff"; pen.fillRect(-4, -4, s + 8, s + 8); },
};
let sheet = null;
function pictures() {
  if (sheet) return sheet;
  const s = weak ? 128 : 256, canvas = document.createElement("canvas");
  canvas.width = s * COLS; canvas.height = s * ROWS;
  const pen = canvas.getContext("2d", { willReadFrequently: true });
  for (const [name, n] of Object.entries(CELL)) {
    pen.save(); pen.translate((n % COLS) * s, Math.floor(n / COLS) * s); pen.beginPath(); pen.rect(0, 0, s, s); pen.clip();
    DRAW[name](pen, s); pen.restore();
  }
  // Where nothing is drawn the colour is that of a leaf, or the leaves would get dark edges
  const { data } = pen.getImageData(0, 0, canvas.width, canvas.height);
  for (let i = 0; i < data.length; i += 4) if (data[i + 3] < 24) data[i] = data[i + 1] = data[i + 2] = 190;
  sheet = new DataTexture(new Uint8Array(data.buffer), canvas.width, canvas.height);
  Object.assign(sheet, { colorSpace: SRGBColorSpace, generateMipmaps: true, minFilter: LinearMipmapLinearFilter, magFilter: LinearFilter, anisotropy: 2, needsUpdate: true });
  return sheet;
}

// --- The material ---
export const wind = { value: 0 }; // seconds that the wind has blown
function growLeaves(shader) {
  shader.uniforms.wind = wind;
  shader.vertexShader = shader.vertexShader.replace("void main() {", `attribute vec3 corner; // of a picture, from its middle, and how much the wind moves it
uniform float wind;
void main() {`)
    .replace("#include <begin_vertex>", `#include <begin_vertex>
  float leafSize = 1.0, blow = wind * 1.3;
#ifdef USE_INSTANCING
  leafSize = length(instanceMatrix[0].xyz);
  blow += instanceMatrix[3].x * 0.21 + instanceMatrix[3].z * 0.17;
#endif
  transformed.x += corner.z * (sin(blow) + 0.4 * sin(blow * 2.7 + position.y * 3.0));
  transformed.z += corner.z * 0.6 * cos(blow * 0.8);`)
    .replace("#include <project_vertex>", `#include <project_vertex>
  float sway = corner.z * 1.6 * sin(blow * 2.1 + position.x * 7.0 + position.z * 9.0);
  mvPosition.xy += leafSize * (corner.xy + sway * vec2(-corner.y, corner.x));
  gl_Position = projectionMatrix * mvPosition;`);
  // The light falls on the plant as a whole, whichever side of a picture is seen
  shader.fragmentShader = shader.fragmentShader.replace("#include <normal_fragment_begin>", "float faceDirection = 1.0;\n  vec3 normal = normalize(vNormal);\n  vec3 nonPerturbedNormal = normal;");
}
// The soft edge of a leaf has to mix with what is behind it on the map. Without that the white page behind the map shone through
// every edge, and all plants glittered.
const mixed = { blending: CustomBlending, blendSrcAlpha: OneFactor, blendDstAlpha: OneMinusSrcAlphaFactor };
export const leafy = () => ({ map: pictures(), vertexColors: true, alphaTest: 0.42, alphaToCoverage: true, ...mixed, side: DoubleSide, onBeforeCompile: growLeaves });

// --- The shapes ---
const EDGE = 0.012; // kept free in a picture, so that its neighbours do not show
const uvOf = (cell, x, y) => { const n = CELL[cell]; return [((n % COLS) + EDGE + x * (1 - 2 * EDGE)) / COLS, (Math.floor(n / COLS) + EDGE + y * (1 - 2 * EDGE)) / ROWS]; };
function shape({ at, normal, uv, colour, corner, index }) {
  const g = new BufferGeometry();
  for (const [name, list, size] of [["position", at, 3], ["normal", normal, 3], ["uv", uv, 2], ["color", colour, 3], ["corner", corner, 3]]) g.setAttribute(name, new Float32BufferAttribute(list.flat(), size));
  g.setIndex(index);
  return g;
}
// A picture that faces the camera. `size` is half its side; `tint` [r, g, b] makes it lighter or darker.
export function card(cell, at, size, normal, tint, blows = 0) {
  const w = random() * 6.283, c = Math.cos(w) * size * 1.414, s = Math.sin(w) * size * 1.414;
  return shape({ at: [at, at, at, at], normal: [normal, normal, normal, normal], uv: [[0, 0], [1, 0], [1, 1], [0, 1]].map(([x, y]) => uvOf(cell, x, y)), colour: [tint, tint, tint, tint], corner: [[c, s, blows], [-s, c, blows], [-c, -s, blows], [s, -c, blows]], index: [0, 1, 2, 0, 2, 3] });
}
// Leaves over a solid shape, seen where the pictures leave a gap. Its own light and wind come from `tintAt` and `blowsAt`, by height.
export function covered(geometry, tintAt, blowsAt = () => 0, cell = "dense", scale = 1) {
  const { position, normal } = geometry.attributes, count = position.count, list = (a, i) => [a.getX(i), a.getY(i), a.getZ(i)], part = (v) => { const k = Math.abs(v * scale) % 2; return k > 1 ? 2 - k : k; };
  const at = Array.from({ length: count }, (_, i) => list(position, i)), n = Array.from({ length: count }, (_, i) => list(normal, i));
  return shape({ at, normal: n, colour: at.map((p) => tintAt(p[1])), corner: at.map((p) => [0, 0, blowsAt(p[1])]), index: geometry.index ? [...geometry.index.array] : at.map((_, i) => i),
    uv: at.map(([x, y, z], i) => {
      const to = geometry.index ? n[i] : [0, 1, 2].map((c) => [0, 1, 2].reduce((sum, k) => sum + n[i - (i % 3) + k][c], 0) / 3); // one side for a whole triangle
      return uvOf(cell, part((Math.abs(to[0]) > Math.abs(to[2]) ? z : x) + 0.5), part(y + (Math.abs(to[1]) > 0.7 ? z : 0) + 0.5));
    }) });
}
// From the dark underside to the warm top
const lightOf = (k, more = 1) => [(0.72 + 0.42 * k) * more, (0.78 + 0.34 * k) * more, (0.8 + 0.1 * k) * more];
// A crown of round masses [x, y, z, radius, flatness]; `squash` is how much higher than wide one unit is drawn
export function crownOf(masses, { cell = "broad", cards = 44, size = 0.34, squash = 1.5, blows = 0.02, tint = (k, more) => lightOf(k, more), core = 0.72, only, round = 0 } = {}) {
  const low = Math.min(...masses.map(([, y, , r, f = 1]) => y - (r * f) / squash)), high = Math.max(...masses.map(([, y, , r, f = 1]) => y + (r * f) / squash)), part = (y) => Math.min(1, Math.max(0, (y - low) / (high - low)));
  const whole = masses.reduce((sum, [, , , r]) => sum + r * r, 0), middle = [0, low + (high - low) * 0.35, 0], out = [];
  const count = Math.round(cards * (weak ? 0.6 : 1)), big = size * (weak ? 1.25 : 1);
  const coreOf = ([x, y, z, r, f = 1], detail, big = 0.98) => {
    const g = new IcosahedronGeometry(1, detail), p = g.attributes.position, n = g.attributes.normal;
    for (let i = 0; i < p.count; i += 1) n.setXYZ(i, p.getX(i), p.getY(i), p.getZ(i));
    const one = covered(g.scale(r * big, (r * f * big) / squash, r * big).translate(x, y, z), (h) => tint(part(h) * 0.8, core + 0.2), () => blows);
    for (let i = 0, a = one.attributes.normal, v = new Vector3(); i < a.count; i += 1) { v.fromBufferAttribute(a, i).normalize(); a.setXYZ(i, v.x, v.y, v.z); }
    return one;
  };
  masses.forEach(([x, y, z, r, f = 1], m) => {
    const mine = Math.max(3, Math.round((count * r * r) / whole));
    for (let i = 0; i < mine; i += 1) {
      const up = 1 - ((i + 0.5) / mine) * 1.72, w = i * 2.39996 + m, flat = Math.sqrt(Math.max(0, 1 - up * up)), d = [Math.cos(w) * flat, up, Math.sin(w) * flat];
      const at = [x + d[0] * r * 0.86, y + (d[1] * r * f * 0.86) / squash, z + d[2] * r * 0.86];
      if (only && up < only) continue;
      if (masses.some(([a, b, c, q, e = 1], k) => k !== m && ((at[0] - a) / q) ** 2 + (((at[1] - b) * squash) / (q * e)) ** 2 + ((at[2] - c) / q) ** 2 < 0.5)) continue; // deep in another one
      const n = new Vector3(at[0] - middle[0], (at[1] - middle[1]) * squash, at[2] - middle[2]).normalize().multiplyScalar(0.55).add(new Vector3(...d).multiplyScalar(0.6)).add(new Vector3(0, 0.45, 0)).normalize(); // turned up a little, so that light and shade go softly into each other
      out.push(card(cell, at, big * (0.85 + random() * 0.3) * Math.min(1.1, 0.55 + r * 0.8), n.toArray(), tint(part(at[1]), 0.96 + random() * 0.08), blows * 1.3));
    }
  });
  if (only) return mergeGeometries(out);
  const own = mergeGeometries([...masses.map((m) => coreOf(m, weak ? 0 : round)), ...out]);
  // From far away the same leaves around a simpler core
  if (round && !weak) own.userData.far = mergeGeometries([...masses.map((m) => coreOf(m, 0, 1.08)), ...out]);
  return own;
}
// How high the top of such a crown is at a point, or null beside it
export const topOf = (masses, x, z, squash = 1.5) => masses.reduce((best, [a, b, c, r, f = 1]) => { const k = 1 - ((x - a) / r) ** 2 - ((z - c) / r) ** 2; return k > 0.12 ? Math.max(best ?? -9, b + (Math.sqrt(k) * r * f) / squash) : best; }, null);

// The leaves of a palm: bent strips around the top of the trunk
export function palmOf(count = 11) {
  const out = [], STEPS = 5;
  for (let i = 0; i < count; i += 1) {
    const w = i * 2.39996, c = Math.cos(w), s = Math.sin(w), rise = 0.55 - (i / count) * 0.6, long = 1.25 + random() * 0.2, at = [], normal = [], uv = [], colour = [], corner = [], index = [];
    for (let n = 0; n <= STEPS; n += 1) {
      const k = n / STEPS, far = long * (k - 0.16 * k * k), high = 1 + (rise * k * 1.5 - 1.15 * k * k) * 0.68, half = 0.34;
      for (const side of [-1, 1]) {
        at.push([c * far - s * side * half, high - 0.07, s * far + c * side * half]); normal.push([c * 0.35, 0.93, s * 0.35]); uv.push(uvOf("frond", k, side * 0.5 + 0.5)); colour.push(lightOf(0.45 + 0.45 * k)); corner.push([0, 0, 0.05 * k]);
      }
      if (n) { const a = n * 2; index.push(a - 2, a - 1, a + 1, a - 2, a + 1, a); }
    }
    out.push(shape({ at, normal, uv, colour, corner, index }));
  }
  return mergeGeometries(out);
}

// A stem that gets thinner along [x, y, z, radius], with light on its upper part
export function stemOf(points, sides = 7) {
  const at = [], index = [], normal = [];
  points.forEach(([x, y, z, r], n) => {
    for (let i = 0; i <= sides; i += 1) { const w = (i * 6.283) / sides; at.push([x + Math.cos(w) * r, y, z + Math.sin(w) * r]); normal.push([Math.cos(w), 0.1, Math.sin(w)]); }
    if (n) for (let i = 0; i < sides; i += 1) { const a = (n - 1) * (sides + 1) + i, b = a + sides + 1; index.push(a, b, a + 1, a + 1, b, b + 1); }
  });
  const g = new BufferGeometry();
  g.setAttribute("position", new Float32BufferAttribute(at.flat(), 3)); g.setAttribute("normal", new Float32BufferAttribute(normal.flat(), 3)); g.setIndex(index);
  return g;
}
export { lightOf };
