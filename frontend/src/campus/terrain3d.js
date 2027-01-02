// The ground of the campus as a fine mesh that follows its heights, cut off at the edge of the land
import { BufferGeometry, Float32BufferAttribute, ShapeUtils, Vector2 } from "three";
import { banks } from "./banks";
import { levelAt } from "./levels";
import { edge, isIn } from "./places";

const CELL = 1;
const left = edge.box.left - CELL, bottom = edge.box.bottom - CELL;
const across = Math.ceil((edge.box.right - left) / CELL) + 1, rows = Math.ceil((edge.box.top - bottom) / CELL) + 1, wide = across + 1;
const spotOf = (i, j) => [left + i * CELL, bottom + j * CELL];
const inside = Uint8Array.from({ length: wide * (rows + 1) }, (_, n) => isIn(spotOf(n % wide, Math.floor(n / wide)), edge.ring));
const heights = new Float32Array(inside.length).fill(NaN);
const heightAt = (i, j) => { const n = j * wide + i; if (Number.isNaN(heights[n])) heights[n] = levelAt(spotOf(i, j)); return heights[n]; };

// The ground jumps at the walls of the hostels. The cells there are parted into smaller ones, so that the jump stays inside the wall.
const PART = 4, fine = new Set(), flat = new Set(), finer = new Map();
for (const { jump } of banks) jump.slice(1).forEach((b, k) => {
  const a = jump[k], steps = Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / 0.05);
  for (let n = 0; n <= steps; n += 1) {
    const i = Math.floor((a[0] + ((b[0] - a[0]) * n) / steps - left) / CELL), j = Math.floor((a[1] + ((b[1] - a[1]) * n) / steps - bottom) / CELL);
    fine.add(j * wide + i);
    for (let x = -2; x <= 3; x += 1) for (let y = -2; y <= 3; y += 1) flat.add((j + y) * wide + i + x);
  }
});
const finerAt = (i, j) => { const key = j * wide * PART + i; if (!finer.has(key)) finer.set(key, levelAt([left + (i * CELL) / PART, bottom + (j * CELL) / PART])); return finer.get(key); };

// The height of the mesh itself at a point. Every cell is two flat triangles, parted from its lower left to its upper right corner.
function heightOn([x, y]) {
  let i = Math.floor((x - left) / CELL), j = Math.floor((y - bottom) / CELL), u = (x - left) / CELL - i, v = (y - bottom) / CELL - j, read = heightAt;
  if (fine.has(j * wide + i)) { const [p, q] = [u * PART, v * PART]; i = i * PART + Math.floor(p); j = j * PART + Math.floor(q); u = p % 1; v = q % 1; read = finerAt; }
  const a = read(i, j), c = read(i + 1, j + 1);
  if (v <= u) { const b = read(i + 1, j); return a + (b - a) * u + (c - b) * v; }
  const d = read(i, j + 1);
  return a + (d - a) * v + (c - d) * u;
}
// The part of a shape where side(point) is not below 0
function keep(ring, side) {
  const out = [];
  for (let n = 0; n < ring.length; n += 1) {
    const p = ring[n], q = ring[(n + 1) % ring.length], s = side(p), r = side(q), k = s / (s - r);
    if (s >= 0) out.push(p);
    if (s * r < 0) out.push([p[0] + (q[0] - p[0]) * k, p[1] + (q[1] - p[1]) * k]);
  }
  return out;
}
// A shape inside one cell, in the two halves that are flat
const halves = (ring, i, j) => (fine.has(j * wide + i) ? finerHalves(ring, i, j) : halvesOf(ring, left + i * CELL, bottom + j * CELL));
function finerHalves(ring, i, j) {
  const size = CELL / PART, out = [];
  for (let m = 0; m < PART; m += 1) for (let n = 0; n < PART; n += 1) {
    const x = left + i * CELL + m * size, y = bottom + j * CELL + n * size;
    let part = ring;
    for (const side of [(p) => p[0] - x, (p) => x + size - p[0], (p) => p[1] - y, (p) => y + size - p[1]]) part = keep(part, side);
    if (part.length > 2) out.push(...halvesOf(part, x, y));
  }
  return out;
}
const halvesOf = (ring, x0, y0) => [1, -1].map((way) => keep(ring, ([x, y]) => way * ((x - x0) - (y - y0)))).filter((part) => part.length > 2);

// The cells that the edge of the land goes through
const cut = new Set();
edge.ring.slice(1).forEach((b, k) => {
  const a = edge.ring[k], steps = Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / 0.05);
  for (let n = 0; n <= steps; n += 1) cut.add(Math.floor((a[1] + ((b[1] - a[1]) * n) / steps - bottom) / CELL) * wide + Math.floor((a[0] + ((b[0] - a[0]) * n) / steps - left) / CELL));
});
// The part of the land inside one cell
function clipped(i, j) {
  const [x, y] = spotOf(i, j);
  let ring = edge.ring.slice(1);
  for (const side of [(p) => p[0] - x, (p) => x + CELL - p[0], (p) => p[1] - y, (p) => y + CELL - p[1]]) ring = keep(ring, side);
  return ring;
}

// Most of the campus is even. Where a large tile of cells is one plane, it is drawn with few triangles instead of two for every cell.
const TILE = 4, EVEN = 0.006, evens = new Map(); // metres
function isEven(I, J, size = TILE) {
  const key = `${I} ${J} ${size}`;
  if (!evens.has(key)) evens.set(key, (() => {
    const i = I * size, j = J * size;
    if (i < 1 || j < 1 || i + size > across - 1 || j + size > rows - 1) return false;
    for (let y = j; y < j + size; y += 1) for (let x = i; x < i + size; x += 1) { const n = y * wide + x; if (!inside[n] || cut.has(n) || fine.has(n) || flat.has(n)) return false; }
    const low = heightAt(i, j), dx = (heightAt(i + size, j) - low) / size, dy = (heightAt(i, j + size) - low) / size;
    for (let y = 0; y <= size; y += 1) for (let x = 0; x <= size; x += 1) if (Math.abs(heightAt(i + x, j + y) - low - dx * x - dy * y) > EVEN) return false;
    return true;
  })());
  return evens.get(key);
}

export const top3d = (() => {
  const at = [], normal = [], index = [], known = new Map();
  const tilt = (i, j) => {
    if (flat.has(j * wide + i)) return [0, 1, 0]; // no dark edge along the walls // from the heights around a point, so that the banks look smooth
    const near = (a, b) => heightAt(Math.min(wide - 1, Math.max(0, a)), Math.min(rows, Math.max(0, b)));
    const x = (near(i - 2, j) - near(i + 2, j)) / 4 / CELL, y = (near(i, j - 2) - near(i, j + 2)) / 4 / CELL, long = Math.hypot(x, 1, y);
    return [x / long, 1 / long, -y / long];
  };
  const add = ([x, y], high, way) => { at.push(x, high + 0.03, -y); normal.push(...way); return at.length / 3 - 1; };
  const node = (i, j) => { const n = j * wide + i; if (!known.has(n)) known.set(n, add(spotOf(i, j), heightAt(i, j), tilt(i, j))); return known.get(n); };
  // An even tile: from its middle to every point of its edge, so that it fits the cells around it without a gap
  const fan = (I, J, size) => {
    const i = I * size, j = J * size, middle = node(i + size / 2, j + size / 2), steps = Array.from({ length: size }, (_, n) => n);
    const around = [...steps.map((n) => [i + n, j]), ...steps.map((n) => [i + size, j + n]), ...steps.map((n) => [i + size - n, j + size]), ...steps.map((n) => [i, j + size - n])].map(([a, b]) => node(a, b));
    around.forEach((a, n) => index.push(middle, a, around[(n + 1) % around.length]));
  };
  const half = (n) => Math.floor(n / 2), TWICE = TILE * 2;
  for (let J = 0; J * TILE < rows; J += 1) for (let I = 0; I * TILE < across; I += 1) {
    if (isEven(half(I), half(J), TWICE)) { if (I % 2 === 0 && J % 2 === 0) fan(I / 2, J / 2, TWICE); } else if (isEven(I, J)) fan(I, J, TILE);
  }
  for (let j = 1; j < rows - 1; j += 1) for (let i = 1; i < across - 1; i += 1) {
    if (isEven(Math.floor(i / TILE), Math.floor(j / TILE)) || isEven(Math.floor(i / TWICE), Math.floor(j / TWICE), TWICE)) continue;
    if (cut.has(j * wide + i)) {
      for (const half of halves(clipped(i, j), i, j)) {
        const part = half.map((p) => new Vector2(...p)), own = half.map((p) => add(p, heightOn(p), tilt(i, j)));
        for (const [a, b, c] of ShapeUtils.triangulateShape(part, [])) index.push(...(ShapeUtils.area([part[a], part[b], part[c]]) > 0 ? [a, b, c] : [a, c, b]).map((n) => own[n]));
      }
    } else if (inside[j * wide + i] && fine.has(j * wide + i)) {
      const own = (m, n) => add([left + (i + m / PART) * CELL, bottom + (j + n / PART) * CELL], finerAt(i * PART + m, j * PART + n), [0, 1, 0]);
      for (let m = 0; m < PART; m += 1) for (let n = 0; n < PART; n += 1) { const [a, b, c, d] = [own(m, n), own(m + 1, n), own(m + 1, n + 1), own(m, n + 1)]; index.push(a, b, c, a, c, d); }
    } else if (inside[j * wide + i]) {
      const [a, b, c, d] = [node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)];
      index.push(a, b, c, a, c, d);
    }
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new Float32BufferAttribute(at, 3));
  geometry.setAttribute("normal", new Float32BufferAttribute(normal, 3));
  geometry.setIndex(index);
  return geometry;
})();

// The side of the land below its edge
export function skirt(depth) {
  const at = [], line = ShapeUtils.area(edge.ring.slice(1).map((p) => new Vector2(...p))) > 0 ? edge.ring : [...edge.ring].reverse(); // seen from outside
  const ring = line.slice(1).flatMap((b, n) => {
    const a = line[n], steps = Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / 0.75);
    return Array.from({ length: steps }, (_, i) => [a[0] + ((b[0] - a[0]) * i) / steps, a[1] + ((b[1] - a[1]) * i) / steps]);
  });
  const high = ring.map((p) => heightOn(p) + 0.03);
  ring.forEach(([x, y], n) => {
    const m = (n + 1) % ring.length, [p, q] = ring[m];
    at.push(x, -depth, -y, p, -depth, -q, p, high[m], -q, x, -depth, -y, p, high[m], -q, x, high[n], -y);
  });
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new Float32BufferAttribute(at, 3));
  geometry.computeVertexNormals();
  return geometry;
}

// Lays a flat shape on the ground, cut along the cells of the mesh so that it lies on it everywhere
export function settle(geometry) {
  const from = geometry.index ? geometry.toNonIndexed() : geometry, { position } = from.attributes, out = [];
  const read = (i) => [position.getX(i), -position.getZ(i)];
  const slices = (ring, axis, start, size = CELL) => {
    const on = ring.map((p) => (p[axis] - start) / size), first = Math.floor(Math.min(...on)), last = Math.floor(Math.max(...on));
    if (first === last) return [[first, ring]];
    return Array.from({ length: last - first + 1 }, (_, n) => first + n)
      .map((n) => [n, keep(keep(ring, (p) => p[axis] - start - n * size), (p) => start + (n + 1) * size - p[axis])]).filter(([, part]) => part.length > 2);
  };
  for (let n = 0; n < position.count; n += 3) {
    const high = position.getY(n);
    const lay = (part) => {
      const spots = part.map((p) => [p[0], high + heightOn(p), -p[1]]);
      for (let k = 2; k < spots.length; k += 1) out.push(...spots[0], ...spots[k - 1], ...spots[k]);
    };
    for (const [I, band] of slices([read(n), read(n + 1), read(n + 2)], 0, left, CELL * TILE)) for (const [J, tile] of slices(band, 1, bottom, CELL * TILE)) {
      if (isEven(I, J)) lay(tile);
      else for (const [i, column] of slices(tile, 0, left)) for (const [j, cell] of slices(column, 1, bottom)) halves(cell, i, j).forEach(lay);
    }
  }
  const laid = new BufferGeometry();
  laid.setAttribute("position", new Float32BufferAttribute(out, 3));
  laid.setAttribute("normal", new Float32BufferAttribute(out.map((_, i) => (i % 3 === 1 ? 1 : 0)), 3));
  geometry.dispose();
  return laid;
}
