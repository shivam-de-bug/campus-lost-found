// What each building looks like, after the photographs in IIITD's gallery and its published building documents.
// The outlines are the ones in the campus data: a part of a building is a list of corner numbers of its outline.
// Window sizes, and the heights of parts, are estimates from the photographs. Sides no photograph shows get plain windows.
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { baseOf, levelAt } from "./levels";
import { heightOf, isIn, paths, places, toEdge, widthOf } from "./places";
import { CHILLERS, CHILLER_LONG, airDuct, chillers, generators } from "./machines3d";
import { furnishRoof } from "./roofs3d";
import { along, between, makePieces, parapet, prism } from "./solids";
import { isKiosk, kiosks } from "./kiosks";
import { duct, generatorYard, isAtEntry } from "./yards";

const pieces = makePieces();

// Places things in a row with even space at both ends: calls draw(start, end, number)
function spread(long, wide, gap, draw, edge = 0.9) {
  const count = Math.floor((long - 2 * edge + gap) / (wide + gap));
  const start = (long - count * wide - (count - 1) * gap) / 2;
  for (let i = 0; i < count; i += 1) draw(start + i * (wide + gap), start + i * (wide + gap) + wide, i);
}

// A ledge below the edge of the roof and a cap on top of it, which go round the corners
function cornice(wall, top, colour = "trim") {
  wall.block(colour, -0.34, wall.long + 0.34, top - 0.42, top - 0.08, 0.34);
  wall.block(colour, -0.16, wall.long + 0.16, top + 0.52, top + 0.68, 0.16);
}
// Flat pillars in every `each`th gap between the windows, and a rain pipe
function pillars(wall, top, { wide, gap, edge }, colour, each = 2) {
  const middles = [];
  spread(wall.long, wide, gap, (_, b) => middles.push(b + gap / 2), edge);
  middles.slice(0, -1).forEach((u, n) => { if (n % each === each - 1) wall.block(colour, u - 0.32, u + 0.32, 0, top - 0.42, 0.24); });
  if (wall.long > 9 && middles.length > 3) { const u = middles[0]; wall.block("frame", u - 0.07, u + 0.07, 0.3, top - 0.1, 0.2); wall.block("frame", u - 0.16, u + 0.16, top - 0.75, top - 0.42, 0.28); }
}
let lamp = 1; // decides which windows have their light on in the dark theme
function windows(wall, { top, floors, from = 0, to = floors, wide = 1.4, gap = 1.8, high = 1.5, colour = "window", edge, shade }) {
  const floor = top / floors;
  for (let f = from; f < to; f += 1) {
    spread(wall.long, wide, gap, (a, b) => {
      const low = f * floor + (floor - high) * 0.5;
      lamp = (lamp * 73 + 41) % 997;
      wall.panel(colour === "window" && lamp % 3 === 0 ? "lit" : colour, a, b, low, low + high);
      if (shade) wall.block("frame", a - 0.1, b + 0.1, low + high, low + high + 0.15, 0.6);
      else wall.block("trim", a - 0.16, b + 0.16, low + high, low + high + 0.13, 0.42); // a shade above and a sill below
      wall.block("trim", a - 0.1, b + 0.1, low - 0.13, low, 0.26);
    }, edge);
  }
}
const lines = (wall, top, floors, colour = "trim") => {
  for (let f = 1; f < floors; f += 1) wall.block(colour, 0, wall.long, (f * top) / floors - 0.1, (f * top) / floors + 0.1, 0.13);
};
const openings = (wall, top, floors, { from = 0, side = 0.6, high = 2.1, colour = "opening" } = {}) => {
  for (let f = from; f < floors; f += 1) wall.panel(colour, side, wall.long - side, (f * top) / floors + 0.6, (f * top) / floors + 0.6 + high, 0.12);
};

const tank = (v) => along(v[6], v[7], 2.5).map((c, n) => c - (n ? 3.5 : 1)); // on the roof of the Library

// Big outdoor units of the air conditioning on steel brackets, one on each upper floor in the chosen gaps between its windows
const round = (x, y, r) => Array.from({ length: 16 }, (_, n) => [x + r * Math.cos((n * Math.PI) / 8), y + r * Math.sin((n * Math.PI) / 8)]);
function airUnits(wall, { top, floors, wide, gap }, gaps) {
  const middles = [], floor = top / floors;
  spread(wall.long, wide, gap, (_, b) => middles.push(b + gap / 2));
  for (const n of gaps) {
    for (let f = 1; f < floors; f += 1) {
      const u = middles[n], low = f * floor + 0.75;
      wall.block("frame", u - 0.95, u + 0.95, low - 0.14, low, 1.15);
      wall.block("trim", u - 0.8, u + 0.8, low, low + 2.3, 0.95);
      for (const y of [0.62, 1.68]) { // its two fans
        wall.plate("frame", round(wall.left(u), low + y, 0.5), 0.95, 0.99);
        wall.plate("concrete", round(wall.left(u), low + y, 0.16), 0.99, 1.03);
      }
    }
  }
}

// The IIITD board on the front of a tower, after the project owner's picture: white, with black letters and a green D.
// Measured in that picture, where the board is 650 wide and 403 high. It is as wide as the tower, and `high` is its upper edge.
function signBoard(wall, high) {
  const k = wall.long / 650, at = ([x, y]) => [(x - 370) * k, high - (y - 150) * k];
  const box = (x0, x1, y0, y1) => [[x0, y1], [x1, y1], [x1, y0], [x0, y0]].map(at);
  const arc = (r, from, to) => Array.from({ length: 19 }, (_, i) => { const w = ((from + ((to - from) * i) / 18) * Math.PI) / 180; return at([816 + r * Math.cos(w), 338 + r * Math.sin(w)]); });
  for (const [colour, from, to] of [["brand", 0, 0.2], ["trim", 0.2, 0.3]]) wall.plate(colour, box(370, 1020, 150, 553), from, to);
  for (const [x0, x1] of [[449, 511], [535, 593], [618, 676]]) wall.plate("ink", box(x0, x1, 212, 463), 0.3, 0.5);
  wall.plate("ink", [[697, 463], [755, 463], [755, 265], [806, 265], [806, 212], [697, 212]].map(at), 0.3, 0.5);
  wall.plate("brand", [...arc(126, 90, -90), ...arc(69, -90, 90)], 0.3, 0.5);
}

// Metres along the roof of the Service Block from its south end, and across it from its middle
const onRoof = (v) => (u, w) => { const a = between(v[2], v[3], 0.5), b = between(v[1], v[0], 0.5), t = along([0, 0], [b[0] - a[0], b[1] - a[1]], 1); return [a[0] + t[0] * u + t[1] * w, a[1] + t[1] * u - t[0] * w]; };

// Every building: `things` stand on its roof, `corners` is how many its outline has (if OpenStreetMap changes it, the building is drawn plain),
// `parts` gives [corners, height], `dress` draws on the walls.
const LOOKS = {
  "old-academic-block": {
    corners: 28, colour: "sandstone",
    parts: ({ v, pick, top, wing }) => [
      [pick(7, 21), top],
      [[v[0], v[1], v[2], v[3], v[4], v[5], v[24], v[25], v[26], v[27]], top / 2],
      [[v[5], v[6], v[7], v[21], v[22], v[23], v[24]], top / 3],
      [[v[10], v[11], [22.6, -167.9], [22.3, -171.9]], top + 3], // the tower with the sign
      [[[45, -179.2], [50.5, -178.6], [51.5, -165], [45.5, -165.8]], top + 1.6],
      [wing, 7.6],
    ],
    things: ({ wing }) => [0, 0.25, 0.5, 0.75, 1].map((t) => [between(between(wing[0], wing[3], t), between(wing[1], wing[2], t), 0.18), 1]), // the planted strip
    dress: ({ wall, top, wing }) => {
      for (const i of [7, 20, 13, 14]) windows(wall(i), { top, floors: 6, from: 1, wide: 2.3, gap: 0.5, high: 1.3, shade: true });
      for (const i of [8, 12]) openings(wall(i), top, 6, { from: 2, side: 1.3, high: 1.9 });
      openings(wall(10), top, 6, { from: 2 });
      signBoard(wall(10), top + 3.6); // level with the edge of its roof
      const low = { top: top / 2, floors: 3, wide: 1.1, gap: 2.6 };
      for (const i of [0, 2, 25]) windows(wall(i), low);
      openings(wall(24), top / 2, 3, { side: 2.2 });
      // The low front wing: narrow windows to the west, and open at the south end
      const front = pieces.wall(wing, 1);
      spread(front.long - 5, 1.2, 1.9, (a, b) => front.panel("glass", a, b, 1, 5.6));
      front.panel("opening", front.long - 4.6, front.long - 0.8, 0, 6);
      const end = pieces.wall(wing, 2);
      end.panel("opening", 0.9, end.long - 0.9, 0, 6);
      const planted = (across, down) => between(between(wing[0], wing[1], across), between(wing[3], wing[2], across), down);
      pieces.solid("garden", [planted(0.26, 0.97), planted(0.11, 0.97), planted(0.11, 0.03), planted(0.26, 0.03)], 7.6, 8);
    },
  },
  "lecture-hall-complex": {
    corners: 18, colour: "sandstone",
    parts: ({ v, all, top }) => [
      [all, top],
      [[v[2], v[3], v[4], v[5], along(v[5], v[6], 9), along(v[2], v[1], 9)], top + 3.6],
      [[v[14], v[15], v[16], v[17], along(v[17], v[0], 9), along(v[14], v[13], 9)], top + 3.6],
    ],
    dress: ({ wall, top }) => {
      for (let i = 5; i <= 13; i += 1) {
        const w = wall(i), from = i === 5 ? 9.5 : 0, to = i === 13 ? w.long - 9.5 : w.long;
        w.panel("opening", from, to, 0, 4);
        w.panel("glass", from, to, 4.4, top - 1);
        w.block("sandstone", from, to, 4, 4.5, 0.7);
        w.block("trim", from, to, top - 0.9, top, 1.1);
        // Stone and glass strips, which start and stop at different heights
        const strips = Math.max(1, Math.round((to - from) / 2.6)), wide = (to - from) / strips;
        for (let n = 0; n < strips; n += 1) {
          const a = from + n * wide, k = (n + i * 2) % 5;
          const [low, high] = [[4.5, top - 7], [4.5, top - 1], [9, top - 1], [4.5, top - 4], [12, top - 1]][k];
          w.block("sandstone", a, a + wide * (k === 2 ? 0.8 : 0.5), low, high, k === 2 ? 0.9 : 0.5);
          if (n % 3 === 1) w.panel("accent", a + 0.3, a + wide * 0.6, 0.2, 3.8, 0.14);
          w.block("trim", a, a + 0.4, 0, 4, 0.6);
        }
      }
      wall(5).panel("glass", 0.8, 2.2, 3, top + 2.4);
      const end = { top: top + 3.6, floors: 7, wide: 1.2, gap: 1.7 };
      for (const i of [2, 14, 16]) windows(wall(i), end);
      for (const i of [1, 17]) windows(wall(i), { top, floors: 6, wide: 1.2, gap: 2.2 });
      airUnits(wall(2), end, [1, 3]);
      airUnits(wall(16), end, [0, 3]);
    },
  },
  "rd-block": {
    corners: 12, colour: "sandstone", ownPanels: true,
    parts: ({ v, all, top }) => [
      [all, top - 0.8],
      [[v[0], v[1], v[2], v[3], along(v[3], v[4], 6), along(v[0], v[11], 15)], top],
      [[v[4], v[5], v[6], v[7], along(v[7], v[8], 15), along(v[4], v[3], 6)], top],
    ],
    dress: ({ v, wall, top }) => {
      const w = wall(3), from = 6.5, to = w.long - 6.5;
      w.panel("accent", from, to, 0, 4);
      w.panel("glass", from, to, 4.2, top - 1.6);
      w.block("trim", from, to, top - 1.4, top - 0.7, 1.4);
      const bays = 14, wide = (to - from) / bays;
      for (let n = 0; n <= bays; n += 1) {
        const a = Math.min(from + n * wide, to - 2.2);
        w.block("sandstone", a, a + 2.2, 4.2, top - 3, 0.6);
        w.block("trim", a + 0.9, a + 1.4, 0, 4.2, 0.5);
      }
      for (const i of [0, 6]) {
        const end = wall(i);
        windows(end, { top, floors: 7, from: 1, wide: 0.9, gap: 2.4, high: 0.9 });
        end.panel("opening", end.long * 0.32, end.long * 0.32 + 0.9, 3, top - 2);
      }
      for (const i of [7, 9, 11]) windows(wall(i), { top: top - 0.8, floors: 7, wide: 1.5, gap: 2 });
      for (let n = 1; n < 7; n += 1) { // the solar panels along the roof
        const a = along(v[3], v[4], n * 15), b = along(v[3], v[4], n * 15 + 9), out = [-6.3, -18];
        const at = (p, k) => [p[0] + out[0] * k, p[1] + out[1] * k];
        for (let r = 0; r < 4; r += 1) pieces.solarRow([at(a, 0.14 + r * 0.13), at(b, 0.14 + r * 0.13)], [at(a, 0.23 + r * 0.13), at(b, 0.23 + r * 0.13)], top - 0.8);
      }
    },
  },
  library: {
    corners: 16, colour: "sandstone",
    parts: ({ v, top }) => {
      const beam = (a, b, c, d) => [along(v[a], v[b], 5), along(v[a], v[b], 7), along(v[d], v[c], 7), along(v[d], v[c], 5)];
      return [
        [[1, 2, 3, 4, 5, 6, 9, 10, 13, 14].map((i) => v[i]), top - 2],
        [[v[6], v[7], v[8], v[9]], top], [[v[10], v[11], v[12], v[13]], top], [[v[14], v[15], v[0], v[1]], top],
        [beam(8, 9, 10, 11), top - 4, top - 4.8], [beam(12, 13, 14, 15), top - 4, top - 4.8],
      ];
    },
    dress: ({ v, wall, top }) => {
      for (const i of [7, 11, 15, 6, 0, 8, 10, 12, 14]) lines(wall(i), top, 4, "line");
      for (const i of [8, 10, 12, 14]) {
        const w = wall(i), inner = i === 8 || i === 12 ? [w.long - 6.5, w.long - 1] : [1, 6.5]; // next to the spine
        for (let f = 0; f < 4; f += 1) w.panel("window", ...inner, f * 3.9 + 1.5, f * 3.9 + 2.7);
      }
      for (const i of [9, 13]) wall(i).panel("glass", 0.2, wall(i).long - 0.2, 0.4, top - 2.6);
      const porch = wall(7);
      porch.panel("opening", 0.8, porch.long - 0.8, 0, 3.4);
      for (const u of [2.6, 5]) porch.block("trim", u, u + 0.5, 0, 3.4, 0.25);
      windows(wall(3), { top: top - 2, floors: 4, wide: 1.1, gap: 2.8, high: 1.1 });
      pieces.drum("trim", tank(v), 1.5, top, top + 2);
    },
    things: ({ v }) => [[tank(v), 1.5]],
  },
  "service-block": {
    corners: 4, colour: "concrete",
    parts: ({ all, top }) => [[all, top]],
    things: ({ v }) => [[[v[1][0] / 2 + v[2][0] / 2 + 6, v[1][1] / 2 + v[2][1] / 2 - 9], 4], [[68, -197], 1.4], ...CHILLERS.flatMap(([u, w]) => [-0.33, 0, 0.33].map((k) => [onRoof(v)(u + k * CHILLER_LONG, w), 1.9]))],
    dress: ({ v, wall, top }) => {
      for (const i of [0, 1, 2, 3]) { windows(wall(i), { top, floors: 3, wide: 1.3, gap: 1.9, high: 1.9 }); lines(wall(i), top, 3, "line"); }
      const mid = (n) => [(v[1][0] + v[2][0]) / 2 + 5 + n, (v[1][1] + v[2][1]) / 2 - 12 + n * 3];
      for (const n of [0, 1, 2]) pieces.drum("frame", mid(n), 0.45, top, top + 6);
      pieces.drum("trim", [68, -197], 1.4, top, top + 2.2);
      chillers(pieces, onRoof(v), top);
      generators(pieces, generatorYard);
    },
  },
  "student-centre": {
    corners: 12, colour: "brown",
    things: () => [[[112, 4], 2.5], [[118, 2], 2.5]],
    parts: ({ all, top }) => [[all, top], [[[126, 8], [132, 6], [134, 11.5], [128, 13.5]], top + 3]],
    dress: ({ wall, top, entrances }) => {
      for (const i of [0, 2, 6, 8, 9, 10, 11]) { windows(wall(i), { top, floors: 4, wide: 0.9, gap: 1.8, high: 1.5 }); lines(wall(i), top, 4); }
      for (const i of [4, 5]) { // verandas behind tall green sails
        const w = wall(i);
        w.panel("glass", 0.3, w.long - 0.3, 0.3, top - 0.5);
        for (let f = 1; f <= 4; f += 1) w.block("trim", 0, w.long, (f * top) / 4 - 0.35, (f * top) / 4, 1.1);
        spread(w.long, i === 5 ? 2.3 : 1.4, i === 5 ? 0.5 : 1.3, (a, b, n) => {
          const atDoor = entrances.some((e) => e.wall === i && a < e.along + 2.4 && b > e.along - 2.4); // sails end above a door
          w.block("sail", a, b, atDoor ? 4 : 0.5, top + 0.6 + (n % 2) * 0.5, 1.5);
        }, 0.4);
      }
      pieces.dome("trim", [112, 4], 2.5, top); pieces.dome("trim", [118, 2], 2.5, top);
      if (duct) airDuct(wall(duct.wall), duct.along, { top, floors: 4 });
    },
  },
  "girls-hostel": hostel(22, 16),
  "old-boys-hostel": hostel(23, 19),
  "new-boys-hostel": {
    corners: 22, colour: "blush",
    parts: ({ v, all, top }) => [
      [all, top],
      [[v[5], v[6], v[7], v[8], along(v[8], v[17], 6), along(v[5], v[20], 6)], top + 3],
      [[v[17], v[18], v[19], v[20]], top + 3],
      [[v[10], v[11], v[12], along(v[12], v[16], 2), along(v[10], v[9], 2)], top + 3],
      [[v[0], v[1], v[2], along(v[2], v[21], 4), along(v[0], v[21], 5)], top + 3],
    ],
    dress: ({ wall, top }) => {
      for (const i of [2, 3, 4, 8, 14, 16, 20, 21]) {
        const w = wall(i);
        windows(w, { top, floors: 10, wide: 1.5, gap: 1.4, high: 1.6 });
        if (w.long < 12) continue;
        spread(w.long - 2.9, 0.4, 2.5, (a, b) => w.block("blush", a + 1.45, b + 1.45, top * 0.2, top * 0.8, 0.5)); // ribs between the windows
        w.block("trim", 0, w.long, top * 0.8 - 0.2, top * 0.8 + 0.5, 0.8);
      }
      for (const i of [0, 6, 10, 18]) openings(wall(i), top + 3, 11, { side: 0.8, high: 1.7 });
    },
  },
  "faculty-residence": {
    corners: 40, colour: "cream",
    parts: ({ all, top }) => [[all, top], [[[-177, -200], [-171.5, -198], [-169.8, -202.6], [-175.3, -204.6]], top + 3]],
    dress: ({ v, wall, top }) => v.forEach((_, i) => {
      const w = wall(i);
      if (w.long < 3.5) return;
      windows(w, { top, floors: 12, wide: 1.5, gap: 1.2, high: 1.6, edge: 0.6 });
      if (w.long > 7) for (let f = 1; f < 12; f += 1) spread(w.long, 2.6, 2.8, (a, b) => w.block("trim", a, b, (f * top) / 12 - 0.1, (f * top) / 12 + 0.9, 0.8), 1);
    }),
  },
  "old-faculty-residence": {
    corners: 16, colour: "brown",
    parts: ({ v, all, top }) => [[all, top], [[v[8], v[9], v[10], v[11]], top + 2.6], [[v[12], v[13], v[14], v[15]], top + 2.6]],
    dress: ({ v, wall, top }) => v.forEach((_, i) => {
      const w = wall(i), core = [8, 9, 10, 12, 13, 14].includes(i);
      if (core) w.panel("trim", 0, w.long, 0, top + 2.6, 0.05);
      if (i === 9 || i === 13) { openings(w, top, 12, { from: 1, side: 0.7, high: 1.7 }); return; }
      if (core || i === 11) return;
      lines(w, top, 12);
      w.panel("opening", 0.4, w.long - 0.4, 0, 2.5); // open parking under the flats
      if (w.long < 10) { windows(w, { top, floors: 12, from: 1, wide: 1.6, gap: 2.2 }); return; }
      const mid = w.long / 2; // a white strip of balconies between two columns of windows
      w.panel("trim", mid - 2.3, mid + 2.3, 2.5, top, 0.1);
      for (let f = 1; f < 12; f += 1) {
        const low = (f * top) / 12;
        w.panel("opening", mid - 1.9, mid + 1.9, low + 0.8, low + 2.6, 0.14);
        w.block("trim", mid - 2.1, mid + 2.1, low, low + 0.8, 0.7);
        for (const u of [mid - 5, mid + 3.4]) w.panel("window", u, u + 1.6, low + 0.9, low + 2.3);
      }
    }),
  },
  "sports-block": {
    corners: 15, colour: "redstone",
    parts: ({ all, top }) => [[all, top]],
    dress: ({ wall, top }) => {
      const w = wall(11), base = 3.3, floor = (top - base) / 3, mid = w.long / 2; // towards the football ground
      for (const [from, to] of [[0.8, mid - 3.5], [mid + 3.5, w.long - 0.8]]) {
        for (let n = 0; n < 5; n += 1) w.block("stone", from, to, 0, base - n * 0.6, 0.7 * (n + 1)); // stepped seating
      }
      w.panel("accent", mid - 3.5, mid + 3.5, 0, base);
      w.panel("opening", mid - 2.4, mid + 2.4, 0, 2.6, 0.14);
      spread(w.long - 1.6, 3.6, 2.4, (a, b) => { if (b + 0.8 < mid - 2.4 || a + 0.8 > mid + 2.4) w.panel("window", a + 0.8, b + 0.8, base + 0.5, base + 3.1); });
      for (const f of [1, 2]) spread(w.long - 1.6, 2, 1.5, (a, b) => w.panel("window", a + 0.8, b + 0.8, base + f * floor + 0.9, base + f * floor + 2.6));
      // The balcony above the entrance
      w.block("trim", mid - 3.5, mid + 3.5, base + 0.2, base + 0.5, 1.9);
      w.panel("opening", mid - 2, mid + 2, base + 0.5, base + 3.1, 0.14);
      w.block("redstone", mid - 3.5, mid + 3.5, base + 0.5, base + 1.5, 1.9, 1.7);
      for (const u of [mid - 3.5, mid + 3.3]) w.block("redstone", u, u + 0.2, base + 0.5, base + 1.5, 1.7);
      w.block("redstone", 0, w.long, top - 0.5, top, 2.4);
      for (const u of [0, w.long - 0.8]) w.block("redstone", u, u + 0.8, 0, top, 2.4);
      for (const i of [0, 3, 12, 13, 14]) windows(wall(i), { top, floors: 4, from: 1, wide: 1.8, gap: 2 });
    },
  },
};

// The two older hostels: brown, cream lines at every floor, and an open stair at the corner number `stair`
function hostel(corners, stair) {
  return {
    corners, colour: "brown",
    parts: ({ all, top }) => [[all, top]],
    dress: ({ v, wall, top, floors }) => {
      v.forEach((_, i) => {
        if (i === stair) return;
        const w = wall(i);
        lines(w, top, floors);
        if (w.long > 3) { const own = { top, floors, wide: 1.4, gap: 1.9, high: 1.5 }; windows(w, own); pillars(w, top, own, "brown", 3); }
      });
      const w = wall(stair), step = top / floors / 2;
      w.panel("opening", 0.2, w.long - 0.2, 0, top);
      w.block("trim", w.long / 2 - 0.4, w.long / 2 + 0.4, 0, top, 1);
      for (let n = 1; n < floors * 2; n += 1) w.block("trim", n % 2 ? 0 : w.long / 2, n % 2 ? w.long / 2 : w.long, n * step - 0.15, n * step + 0.15, 1.8);
      w.block("brown", -0.6, w.long + 0.6, top - 0.2, top + 0.7, 2.6);
    },
  };
}

// Solar panels in rows over a flat roof, clear of its edge and of whatever stands on it: `over` are the outlines of
// higher parts, `things` are [point, radius]. The project owner says that every building has them; the rows are guesses.
const ROW = { long: 6.6, deep: 1.9, apart: 3.1, gap: 0.7, edge: 1.3 };
function solarRoof(ring, top, over, things) {
  const closed = (r) => [...r, r[0]], roof = closed(ring), higher = over.map(closed);
  const sides = ring.map((p, i) => { const q = ring[(i + 1) % ring.length]; return [q[0] - p[0], q[1] - p[1]]; });
  const [dx, dy] = sides.reduce((a, b) => (Math.hypot(...b) > Math.hypot(...a) ? b : a)), long = Math.hypot(dx, dy);
  // Rows run along the longest side or across it: closer to east and west, unless far more of them fit the other way
  const ways = [[dx / long, dy / long], [dy / long, -dx / long]].sort((a, b) => Math.abs(b[0]) - Math.abs(a[0])).map((u) => rowsAlong(u, ring, roof, higher, things));
  for (const row of ways[1].length > ways[0].length * 1.8 ? ways[1] : ways[0]) pieces.solarRow(...row, top);
}
function rowsAlong(u, ring, roof, higher, things) {
  const v = [-u[1], u[0]], rows = [];
  const at = (a, b) => [a * u[0] + b * v[0], a * u[1] + b * v[1]];
  const free = (p) => isIn(p, roof) && toEdge(p, roof) > ROW.edge && higher.every((h) => !isIn(p, h) && toEdge(p, h) > ROW.edge)
    && things.every(([[x, y], r]) => Math.hypot(p[0] - x, p[1] - y) > r + 0.8);
  const across = ring.map(([x, y]) => x * u[0] + y * u[1]), up = ring.map(([x, y]) => x * v[0] + y * v[1]), end = Math.max(...across);
  for (let b = Math.min(...up) + ROW.edge + 0.1; b < Math.max(...up); b += ROW.apart) {
    const fits = (a) => [0, 0.25, 0.5, 0.75, 1].every((t) => [0, 0.5, 1].every((k) => free(at(a + t * ROW.long, b + k * ROW.deep))));
    for (let a = Math.min(...across); a < end;) {
      if (!fits(a)) { a += 0.5; continue; }
      rows.push([[at(a, b), at(a + ROW.long, b)], [at(a, b + ROW.deep), at(a + ROW.long, b + ROW.deep)]]);
      a += ROW.long + ROW.gap;
    }
  }
  return rows;
}

// A door under a green canopy. The canopy marks an entrance on this map; it is not how the real one looks.
function door(wall, u, deep = 2.4, low = 0) { // `low`: below the floor of the building, where the ground before it lies deeper
  const mid = Math.min(wall.long - 2.4, Math.max(2.4, u));
  wall.block("trim", mid - 2, mid + 2, low, low + 3.1, 0.25);
  wall.panel("opening", mid - 1.5, mid + 1.5, low, low + 2.7, 0.3);
  wall.block("entry", mid - 2.4, mid + 2.4, low + 3.1, low + 3.5, deep);
}

// Steps on a steep bank in front of a door
function stairs({ at, out }, base) {
  const point = (s, side) => [at[0] + out[0] * s - out[1] * side, at[1] + out[1] * s + out[0] * side];
  pieces.standOn(0);
  for (let s = 0; s < 11; s += 0.5) {
    const [a, b] = [levelAt(point(s, 0)), levelAt(point(s + 0.5, 0))];
    if (Math.abs(a - b) > 0.09) pieces.solid("step", [point(s, -1.8), point(s + 0.5, -1.8), point(s + 0.5, 1.8), point(s, 1.8)], Math.min(a, b) - 0.4, Math.max(a, b) + 0.1);
  }
  pieces.standOn(base);
}
// Steps on the path to a door (`join-doors.mjs`), wherever it goes up or down a bank
const isOnWay = (p) => paths.some((w) => !w.outside && !w.door && toEdge(p, w.line) < widthOf(w) / 2);
function pathSteps({ line }, base) {
  pieces.standOn(0);
  line.slice(1).forEach((b, i) => {
    const a = line[i], long = Math.hypot(b[0] - a[0], b[1] - a[1]), n = Math.ceil(long / 0.4), side = [(-(b[1] - a[1]) / long) * 1.1, ((b[0] - a[0]) / long) * 1.1], at = (k) => between(a, b, k / n);
    for (let k = 0; k < n; k += 1) {
      const [p, q] = [at(k), at(k + 1)], [h, j] = [levelAt(p), levelAt(q)];
      if (Math.abs(h - j) > 0.07 && !isOnWay(p)) pieces.solid("step", [[p[0] - side[0], p[1] - side[1]], [q[0] - side[0], q[1] - side[1]], [q[0] + side[0], q[1] + side[1]], [p[0] + side[0], p[1] + side[1]]], Math.min(h, j) - 0.5, Math.max(h, j) + 0.58);
    }
  });
  pieces.standOn(base);
}
// How far the ground around a building goes down below its floor
const dropAt = (ring, base) => base - Math.min(...ring.flatMap((a, i) => { const b = ring[(i + 1) % ring.length]; return [0, 0.25, 0.5, 0.75].map((t) => levelAt(between(a, b, t))); }));

// Buildings with a ledge around the roof and a stone foot, `except` at some walls
const CAPPED = { "service-block": {}, "student-centre": { except: [4, 5] }, "girls-hostel": { except: [16] }, "old-boys-hostel": { except: [19] }, "new-boys-hostel": {}, "faculty-residence": {}, "old-faculty-residence": {}, "sports-block": { except: [11] } };

// The plain shape of a kiosk, for its glow and for what it hides: walls set back below a roof
export const EAVE = 2.78, BACK = 0.95;
function kioskMass(place, base) {
  const { at, half, deep } = kiosks.find((k) => k.id === place.id), rect = (e) => [at(-half + e, -e), at(half - e, -e), at(half - e, -deep + e), at(-half + e, -deep + e)], isNescafe = place.id !== "tapri";
  return mergeGeometries([prism(rect(isNescafe ? BACK : 0.1), 0, isNescafe ? EAVE : 2.5), prism(rect(0), isNescafe ? EAVE - 0.1 : 2.5, isNescafe ? EAVE + 0.2 : 2.75)]).translate(0, base, 0);
}
export const masses = places.filter((p) => p.kind === "building").map((place) => {
  const v = place.ring.slice(0, -1), top = heightOf(place), look = LOOKS[place.id], base = baseOf(place), drop = dropAt(v, base) + 0.4;
  if (isKiosk(place.id)) return { place, isKiosk: true, geometry: kioskMass(place, base) }; // drawn by `kiosks3d.js`
  pieces.standOn(base);
  // The walls go down to the lowest ground beside them, with a stone base
  const stand = (list) => mergeGeometries([...list, prism(v, -drop, 0)]).translate(0, base, 0);
  if (drop > 0.8) v.forEach((_, i) => { const w = pieces.wall(v, i); w.block("stone", 0, w.long, -drop, 0.15, 0.2); });
  const isStairs = (e) => place.id === "girls-hostel" && isAtEntry(e.at); // has its own stairs, and a short canopy so that the guard is seen
  const lowAt = ({ at, out }) => { const d = levelAt([at[0] + out[0] * 1.2, at[1] + out[1] * 1.2]) + 0.1 - base; return d < -0.8 ? d : 0; };
  const ownPaths = paths.filter((p) => p.door === place.id);
  for (const e of place.entrances) if (!isStairs(e) && !ownPaths.some((p) => toEdge(e.at, p.line) < 1)) stairs(e, base);
  for (const p of ownPaths) if (!p.stairs) pathSteps(p, base);
  for (const e of place.entrances) door(pieces.wall(e.ring.slice(0, -1), e.wall), e.along, isStairs(e) ? 0.9 : 2.4, isStairs(e) ? 0 : lowAt(e));
  if (!look || look.corners !== v.length) return { place, geometry: stand([prism(v, 0, top)]) };
  const kit = { v, all: v, top, floors: place.levels, entrances: place.entrances, wing: place.wing?.slice(0, -1), wall: (i) => pieces.wall(v, i), pick: (from, to) => v.slice(from, to + 1) };
  const parts = look.parts(kit);
  const geometry = stand(parts.flatMap(([ring, high, low = 0]) => (low ? [prism(ring, low, high)] : [prism(ring, 0, high), parapet(ring, high)])));
  look.dress(kit);
  // A roof that lies inside another one of the same height is that roof
  const isWhole = parts.some(([r, h]) => r === v && h === top);
  if (isWhole && CAPPED[place.id]) v.forEach((_, i) => { const w = pieces.wall(v, i); if (!CAPPED[place.id].except?.includes(i) && w.long > 0.6) { cornice(w, top); w.block("stone", 0, w.long, 0, 0.6, 0.14); } });
  const kept = look.things?.(kit) || [];
  if (isWhole && place.group === "living") kept.push(...furnishRoof(pieces, place, v, top, parts.filter(([r, h]) => r !== v && h > top).map(([r]) => r)));
  const roofs = look.ownPanels ? [] : parts.filter(([ring, high, low], i) => !low && !parts.some(([r, h], n) => n !== i && h >= high && (h > high || n < i) && ring.every((p) => isIn(p, [...r, r[0]]) || toEdge(p, [...r, r[0]]) < 0.1)));
  for (const [ring, high] of roofs) solarRoof(ring, high, parts.filter(([r, h, low]) => r !== ring && !low && h > high).map(([r]) => r), kept);
  return { place, geometry, colour: look.colour };
});

// Windows, glass, balconies and so on of all buildings, one geometry for each colour
export const details = pieces.geometries();
