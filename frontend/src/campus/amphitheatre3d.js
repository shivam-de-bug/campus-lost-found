// The amphitheatre in 3D. Where the seats begin and end and where the stage is come from lines the project owner drew
// on the map. Every row curves around the middle of the stage, so that all seats face it. The terraces with stairs between the blocks follow a picture the owner chose. The stage follows the owner's
// photograph: a round stone platform, a curved wall with plants behind it, and rings of grass and paving in front.
// Sizes and heights, in metres, are estimates.
import { EdgesGeometry, ExtrudeGeometry, Shape, Vector2 } from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { SEATS as TIERS } from "./yards";

const CENTRE = [-2, -207]; // the middle of the stage, and of the curves of the seats
const FACING = -78; // degrees from east to the middle of the seats
const HALF = 47; // the seats reach this many degrees to each side
const STAIRS = { at: [-0.6, -0.2, 0.2, 0.6].map((part) => part * HALF), wide: 1.7 };
const STAGE = { at: CENTRE, facing: FACING, r: 8, high: 0.9, wall: [9.1, 9.8], wallHigh: 3.4, wallHalf: 72 };

// Part of a ring around the centre, between two angles in degrees to each side of FACING
function arc(inner, outer, from, to, [x, y] = CENTRE, facing = FACING) {
  const steps = Math.max(2, Math.ceil((to - from) / 5));
  const side = (r) => Array.from({ length: steps + 1 }, (_, i) => {
    const a = ((facing + from + ((to - from) * i) / steps) * Math.PI) / 180;
    return [x + r * Math.cos(a), y + r * Math.sin(a)];
  });
  return [...side(outer), ...side(inner).reverse()];
}

const solid = (shapes, low, high) => new ExtrudeGeometry(
  shapes.map((s) => new Shape(s.map(([x, y]) => new Vector2(x, y)))),
  { depth: high - low, bevelEnabled: false },
).rotateX(-Math.PI / 2).translate(0, low, 0);

const GROUND = TIERS.floor;
const tiers = Array.from({ length: TIERS.rows }, (_, i) => ({ r: TIERS.from + i * TIERS.deep, low: GROUND + i * TIERS.rise, top: GROUND + (i + 1) * TIERS.rise }));
const back = TIERS.from + TIERS.rows * TIERS.deep;
const degrees = (metres, r) => ((metres / r) * 180) / Math.PI;
// The blocks of seats between the stairs, as angles at distance r
const blocks = (r) => {
  const half = degrees(STAIRS.wide / 2, r), edges = [-HALF, ...STAIRS.at.flatMap((at) => [at - half, at + half]), HALF];
  return STAIRS.at.concat(0).map((_, i) => [edges[i * 2], edges[i * 2 + 1]]);
};

// The stage. `behind` is a piece of ring at its back, in degrees to each side of the middle of the wall.
const around = (inner, outer, from, to) => arc(inner, outer, from, to, STAGE.at, STAGE.facing);
const behind = (inner, outer, from, to) => arc(inner, outer, from, to, STAGE.at, STAGE.facing + 180);
const disc = (r) => Array.from({ length: 48 }, (_, i) => [STAGE.at[0] + r * Math.cos((i * Math.PI) / 24), STAGE.at[1] + r * Math.sin((i * Math.PI) / 24)]);
const rings = [0, 1, 2, 3, 4].map((i) => around(9 + i * 2.1, 10.5 + i * 2.1, -42, 42)); // grass, with paving between
const joints = [-6, -4, -2, 0, 2, 4, 6].flatMap((d) => { // between the slabs of the platform
  const half = Math.sqrt(STAGE.r ** 2 - d ** 2) - 0.2, [x, y] = STAGE.at, w = 0.05;
  return [[[x - half, y + d - w], [x + half, y + d - w], [x + half, y + d + w], [x - half, y + d + w]], [[x + d - w, y - half], [x + d + w, y - half], [x + d + w, y + half], [x + d - w, y + half]]];
});
const slits = Array.from({ length: 9 }, (_, i) => (i - 4) * 15).map((a) => behind(STAGE.wall[0] - 0.06, STAGE.wall[0] + 0.1, a - 0.9, a + 0.9));
// The plants behind the wall of the stage, which `landscape3d.js` draws: [x, y] on the campus and the height above the floor
export const stagePlants = Array.from({ length: 46 }, (_, i) => {
  const a = ((STAGE.facing + 180 - STAGE.wallHalf + 2 + i * 3.1) * Math.PI) / 180, r = 9.45 + Math.sin(i * 2.4) * 0.25, size = 0.5 + 0.2 * Math.sin(i * 1.7);
  return { at: [STAGE.at[0] + r * Math.cos(a), STAGE.at[1] + r * Math.sin(a)], r: size, high: STAGE.wallHigh + 0.1 - (i % 4 ? 0 : 0.35), tone: (i * 0.37) % 0.7, turn: i * 2.4 };
});

const make = (colour, geometry, lines) => ({ colour, geometry, edges: lines && new EdgesGeometry(geometry, 30) });
export const amphitheatre = [
  make("step", mergeGeometries([ // concrete
    ...tiers.map(({ r, low, top }) => solid([arc(r, back, -HALF, HALF)], low, top)),
    // A half step in front of every terrace on the stairs
    ...tiers.map(({ r, low }) => solid(STAIRS.at.map((at) => arc(r - 0.7, r, at - degrees(STAIRS.wide / 2, r), at + degrees(STAIRS.wide / 2, r))), low, low + TIERS.rise / 2)),
  ]), true),
  make("accent", mergeGeometries([
    ...tiers.map(({ r, low, top }) => solid(blocks(r).map(([from, to]) => arc(r - 0.1, r + 0.1, from, to)), low, top - 0.18)),
  ])),
  make("garden", solid([...blocks(TIERS.from - 2).map(([from, to]) => arc(TIERS.from - 3, TIERS.from - 0.8, from, to)), ...rings], GROUND, GROUND + 0.1)),
  make("stone", solid([disc(STAGE.r)], GROUND, STAGE.high - 0.12), true),
  make("cream", solid([disc(STAGE.r + 0.15)], STAGE.high - 0.12, STAGE.high), true),
  make("line", solid(joints, STAGE.high, STAGE.high + 0.03)),
  make("sandstone", mergeGeometries([
    solid([behind(...STAGE.wall, -STAGE.wallHalf, STAGE.wallHalf)], GROUND, STAGE.wallHigh),
    solid([-1, 1].map((s) => behind(STAGE.r - 0.8, STAGE.r - 0.15, ...[s * 62, s * 98].sort((p, q) => p - q))), STAGE.high, STAGE.high + 0.9), // the low walls at both ends
  ]), true),
  make("opening", solid(slits, 1.3, 2.7)),
];

// The name goes on the open floor between the stage and the seats
export const nameSpot = { at: [2.3, -227.5], high: 0.5 };
