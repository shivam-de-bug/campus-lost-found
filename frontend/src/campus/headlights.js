// The light that vehicles throw on the road in the evening
import { AdditiveBlending, BufferGeometry, Float32BufferAttribute } from "three";

const LONG = 11, ROWS = 7, COLS = 8, at = [], colour = [], index = [];
for (let i = 0; i <= ROWS; i += 1) for (let j = 0; j <= COLS; j += 1) {
  const k = i / ROWS, side = (j / COLS) * 2 - 1, soft = Math.cos((side * Math.PI) / 2) ** 1.5;
  at.push(k * LONG, 0, side * (0.55 + 2.5 * k)); colour.push(1, 0.9, 0.66, soft * Math.min(1, k * 8) * (1 - k) ** 1.3 * 0.62);
  if (i && j) { const n = i * (COLS + 1) + j; index.push(n, n - 1, n - COLS - 2, n, n - COLS - 2, n - COLS - 1); }
}
export const beam = new BufferGeometry();
beam.setAttribute("position", new Float32BufferAttribute(at, 3)); beam.setAttribute("color", new Float32BufferAttribute(colour, 4)); beam.setIndex(index);
export const beamLook = { vertexColors: true, transparent: true, depthWrite: false, blending: AdditiveBlending, side: 2, polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4 };
// Where it begins in front of the middle of each kind, and how large it is
export const BEAMS = { car: [1.9, 1], cab: [2.2, 1], auto: [1.2, 0.75], motorbike: [0.7, 0.72], rider: [0.7, 0.72], cycle: [0.55, 0.42], sweeper: [1.5, 0.7] };
