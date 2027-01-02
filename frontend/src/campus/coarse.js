// The same shape with far fewer triangles, for when it is only a few pixels large. Points of one colour and one part of the
// body that lie within one `cell` (metres) become one point, and triangles without a surface are left out.
import { BufferAttribute, BufferGeometry } from "three";

const SAME = ["color", "piece", "wheel"]; // points that differ in these are never joined
const SPAN = 1024; // cells in each direction
export function coarse(geometry, cell) {
  const index = geometry.index?.array, total = index ? index.length : geometry.attributes.position.count;
  const names = Object.keys(geometry.attributes).filter((n) => !geometry.attributes[n].isInstancedBufferAttribute), all = names.map((n) => geometry.attributes[n]), at = geometry.attributes.position.array;
  const kept = SAME.map((n) => geometry.attributes[n]).filter(Boolean), kinds = new Map(), points = new Map(), of = new Int32Array(total), sums = all.map(() => []), counts = [];
  let last = -1, kind = 0;
  const isLike = (i, j) => kept.every(({ array, itemSize }) => { for (let k = 0; k < itemSize; k += 1) if (array[i * itemSize + k] !== array[j * itemSize + k]) return false; return true; });
  for (let n = 0; n < total; n += 1) {
    const i = index ? index[n] : n;
    if (last < 0 || !isLike(i, last)) {
      const key = kept.map(({ array, itemSize }) => Array.from(array.subarray(i * itemSize, (i + 1) * itemSize), (v) => Math.round(v * 50))).join();
      if (!kinds.has(key)) kinds.set(key, kinds.size);
      kind = kinds.get(key);
    }
    last = i;
    const [x, y, z] = [0, 1, 2].map((k) => Math.round(at[i * 3 + k] / cell) + SPAN / 2), key = ((kind * SPAN + x) * SPAN + y) * SPAN + z;
    let p = points.get(key);
    if (p === undefined) { p = points.size; points.set(key, p); counts.push(0); all.forEach((a, k) => { for (let c = 0; c < a.itemSize; c += 1) sums[k].push(0); }); }
    for (let k = 0; k < all.length; k += 1) { const { array, itemSize } = all[k]; for (let c = 0; c < itemSize; c += 1) sums[k][p * itemSize + c] += array[i * itemSize + c]; }
    counts[p] += 1; of[n] = p;
  }
  const out = new BufferGeometry(), list = [], known = new Set(), many = points.size;
  for (let n = 0; n < total; n += 3) {
    const a = of[n], b = of[n + 1], c = of[n + 2];
    if (a === b || b === c || a === c) continue;
    const low = Math.min(a, b, c), high = Math.max(a, b, c), key = (low * many + a + b + c - low - high) * many + high;
    if (!known.has(key)) { known.add(key); list.push(a, b, c); }
  }
  names.forEach((name, k) => {
    const size = all[k].itemSize, values = Float32Array.from(sums[k], (v, n) => v / counts[Math.floor(n / size)]);
    if (name === "normal") for (let p = 0; p < many; p += 1) { const long = Math.hypot(values[p * 3], values[p * 3 + 1], values[p * 3 + 2]) || 1; for (let c = 0; c < 3; c += 1) values[p * 3 + c] /= long; }
    out.setAttribute(name, new BufferAttribute(values, size));
  });
  return out.setIndex(list);
}
