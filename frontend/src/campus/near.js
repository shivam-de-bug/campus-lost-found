// In the game, and zoomed in, only a part of the campus is on the screen. What lies further away is not
// given to the graphics chip then: of many copies only the near ones, and of large surfaces only the near triangles.
import { BufferAttribute, Vector3 } from "three";

const TILE = 16; // metres
const kept = new Set();
let area = null; // { at: [x, z], r }, or null for the whole campus
export function keepNear(item) { kept.add(item); if (area) item(area); return () => { kept.delete(item); }; }
export function showNear(next) { area = next; kept.forEach((item) => item(next)); }

// The ground that is on the screen: its middle, and how far it reaches
const MARGIN = 26; // metres more, for what is tall and for the way until it is looked up again
const corner = new Vector3(), looking = new Vector3();
export function groundSeen(camera, high) {
  camera.getWorldDirection(looking);
  const ends = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([x, y]) => { corner.set(x, y, 0).unproject(camera); const k = (high - corner.y) / looking.y; return [corner.x + looking.x * k, corner.z + looking.z * k]; });
  const at = [0, 1].map((i) => ends.reduce((sum, e) => sum + e[i], 0) / 4);
  return { at, r: Math.max(...ends.map((e) => Math.hypot(e[0] - at[0], e[1] - at[1]))) + MARGIN };
}

// The copies of an instanced mesh. `mesh.userData.slots` says where each copy is now, or -1.
export function nearCopies(mesh) {
  const count = mesh.count, all = mesh.instanceMatrix.array.slice(0, count * 16), tints = mesh.instanceColor?.array.slice(0, count * 3);
  return (near) => {
    const to = mesh.instanceMatrix.array, colours = mesh.instanceColor?.array;
    if (!near) { to.set(all); if (tints) colours.set(tints); mesh.count = count; mesh.userData.slots = null; } else {
      const slots = (mesh.userData.slots ??= new Int32Array(count)), { at: [x, z], r } = near;
      let n = 0;
      for (let i = 0; i < count; i += 1) {
        const a = all[i * 16 + 12] - x, b = all[i * 16 + 14] - z;
        if (a * a + b * b > r * r) { slots[i] = -1; continue; }
        for (let k = 0; k < 16; k += 1) to[n * 16 + k] = all[i * 16 + k];
        if (tints) for (let k = 0; k < 3; k += 1) colours[n * 3 + k] = tints[i * 3 + k];
        slots[i] = n; n += 1;
      }
      mesh.count = n;
    }
    mesh.visible = mesh.count > 0;
    mesh.instanceMatrix.needsUpdate = true;
    if (tints) mesh.instanceColor.needsUpdate = true;
  };
}

// The triangles of a surface, sorted by the tile of ground they lie on
const sorted = new WeakMap();
function tilesOf(geometry) {
  if (sorted.has(geometry)) return sorted.get(geometry);
  const p = geometry.attributes.position, index = geometry.index?.array, total = index ? index.length : p.count, lists = new Map();
  for (let i = 0; i < total; i += 3) {
    const [a, b, c] = index ? [index[i], index[i + 1], index[i + 2]] : [i, i + 1, i + 2];
    const x = Math.floor((p.getX(a) + p.getX(b) + p.getX(c)) / 3 / TILE), z = Math.floor((p.getZ(a) + p.getZ(b) + p.getZ(c)) / 3 / TILE), key = `${x} ${z}`;
    if (!lists.has(key)) lists.set(key, { x: (x + 0.5) * TILE, z: (z + 0.5) * TILE, list: [] });
    lists.get(key).list.push(a, b, c);
  }
  const all = new Uint32Array(total), tiles = [];
  let from = 0;
  for (const { x, z, list } of lists.values()) { all.set(list, from); tiles.push({ x, z, from, to: from + list.length }); from += list.length; }
  geometry.setIndex(new BufferAttribute(all.slice(), 1));
  sorted.set(geometry, { all, tiles });
  return sorted.get(geometry);
}
export const nearTriangles = (geometry) => (near) => {
  if (!near && !sorted.has(geometry)) return;
  const { all, tiles } = tilesOf(geometry), { index } = geometry;
  let n = all.length;
  if (!near) index.array.set(all); else {
    const { at: [x, z], r } = near, far = r + TILE * 0.75; // a tile reaches this far from its middle
    n = 0;
    for (const t of tiles) if ((t.x - x) ** 2 + (t.z - z) ** 2 < far * far) { index.array.set(all.subarray(t.from, t.to), n); n += t.to - t.from; }
  }
  geometry.setDrawRange(0, n);
  index.needsUpdate = true;
};
