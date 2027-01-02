// The two Nescafe kiosks and the tapri: which way they look, and where tables, benches and guests are around them.
// That people eat and drink there, and the two benches of the tapri, are the project owner's words; the exact spots are estimates.
import { placeById } from "./places";

// `u`: metres along the front, to the right for whoever looks at it. `v`: metres out of the front edge of the roof.
function frameOf(id, side) {
  const ring = placeById.get(id)?.ring;
  if (ring?.length !== 5) return null;
  const [a, b] = [ring[side], ring[side + 1]], c = ring[(side + 2) % 4], long = Math.hypot(b[0] - a[0], b[1] - a[1]), deep = Math.hypot(c[0] - b[0], c[1] - b[1]);
  const n = [(b[0] - c[0]) / deep, (b[1] - c[1]) / deep], t = [-n[1], n[0]], mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
  return { id, half: long / 2, deep, mid, turn: Math.atan2(t[1], t[0]), at: (u, v) => [mid[0] + t[0] * u + n[0] * v, mid[1] + t[1] * u + n[1] * v] };
}
const box = (u0, u1, v0, v1) => [[u0, v0], [u1, v0], [u1, v1], [u0, v1], [u0, v0]];
// Two stand at every high table, one on each side
const pairs = (high) => high.flatMap(([u, v]) => [-1, 1].map((s) => ({ spot: [u + s * 0.72, v], to: [u, v] })));
const make = (id, side, more) => {
  const frame = frameOf(id, side);
  return frame && { ...frame, tables: [], high: [], benches: [], ...more, yards: more.paved.map((r) => box(...r).map((p) => frame.at(...p))), stands: more.stands || pairs(more.high) };
};
export const kiosks = [
  make("nescafe", 1, { paved: [[-5, 5, 0, 6.4]], tables: [[-3.1, 4.7], [0.1, 5], [3.3, 4.6]], high: [[-1.7, 2.5], [1.9, 2.5]], counter: [-2.6, -1.3, 0] }),
  make("nescafe-library", 2, { paved: [[-3, 3, 0, 2.7], [-1.2, 3.2, 2.7, 4.5]], tables: [[-0.2, 3.5], [2.1, 3.6]], high: [[-2.1, 1.5], [2.1, 1.5]], counter: [-0.9, 0.3] }),
  // One bench in front and one on its right. `way`: how a bench is turned, and the side its guests look to
  make("tapri", 3, { paved: [[-3, 3, 0, 2], [3, 5.7, -3.5, 0.6]], benches: [{ spot: [-1.35, 1.55], way: 0, guests: [-0.45] }, { spot: [4.1, -1.6], way: Math.PI / 2, guests: [-0.5, 0.45] }], counter: [0.35, 1.3],
    stands: [{ spot: [0.9, 1.45], to: [0.9, 0] }, { spot: [2.5, 1.1], to: [1.2, 0.2] }, { spot: [3.9, 0.3], to: [4.2, -1.4] }] }),
].filter(Boolean);
export const isKiosk = (id) => kiosks.some((k) => k.id === id);
export const kioskYards = kiosks.flatMap((k) => k.yards);
// What one walks around in the game
export const kioskPosts = kiosks.flatMap((k) => [...k.tables.map((p) => ({ at: k.at(...p), r: 0.75 })), ...k.high.map((p) => ({ at: k.at(...p), r: 0.35 })),
  ...k.benches.flatMap(({ spot: [u, v], way }) => [-0.6, 0, 0.6].map((s) => ({ at: k.at(u + Math.cos(way) * s, v + Math.sin(way) * s), r: 0.3 })))]);
// The benches from above, for the flat map
export const kioskBenches = kiosks.flatMap((k) => k.benches.map(({ spot: [u, v], way }) => [-0.95, 0.95].map((s) => k.at(u + Math.cos(way) * s, v + Math.sin(way) * s))));
