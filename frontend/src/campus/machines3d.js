// Generators, chillers and the air duct. The project owner asked for them; they have the usual shapes and estimated sizes.
const row = (from, to, count) => Array.from({ length: count }, (_, i) => from + ((to - from) * (i + 0.5)) / count);
const boxAt = (at, u, w, deep, long) => [at(u - deep / 2, w - long / 2), at(u + deep / 2, w - long / 2), at(u + deep / 2, w + long / 2), at(u - deep / 2, w + long / 2)];

// Two diesel generators in sound-proof housings on a concrete slab, with silencers, exhaust pipes and a fuel tank
export function generators(pieces, { at, ring }) {
  pieces.solid("concrete", ring.slice(0, -1), 0, 0.25);
  for (const u of [2.15, 5.45]) {
    const own = boxAt(at, u, -0.9, 2.6, 7);
    pieces.solid("frame", own, 0.25, 0.55);
    pieces.solid("accent", own, 0.55, 3.2);
    for (const i of [0, 1, 2, 3]) { // air grilles at both ends and doors along the sides
      const w = pieces.wall(own, i);
      if (w.long < 4) { for (const h of row(0.9, 2.9, 7)) w.panel("frame", 0.3, w.long - 0.3, h - 0.09, h + 0.09); continue; }
      for (const x of row(0.3, w.long - 0.3, 4)) { w.panel("frame", x - 0.72, x + 0.72, 0.8, 2.9, 0.03); w.panel("accent", x - 0.66, x + 0.66, 0.86, 2.84, 0.05); w.panel("frame", x + 0.4, x + 0.5, 1.7, 2.1, 0.08); }
      w.panel("frame", 0, w.long, 2.98, 3.08, 0.05);
    }
    pieces.solid("frame", boxAt(at, u, -2.2, 0.9, 2.6), 3.2, 3.9);
    pieces.drum("frame", at(u, -3.1), 0.2, 3.9, 6.2);
    pieces.drum("trim", at(u, -3.1), 0.27, 6.1, 6.4);
  }
  pieces.solid("trim", boxAt(at, 3.8, 3.4, 4, 1.1), 0.5, 1.9);
  for (const u of [2.3, 5.3]) pieces.solid("frame", boxAt(at, u, 3.4, 0.25, 1), 0.25, 0.5);
}

// Air-cooled chillers for the cooling water: [metres along the roof, metres across it], fans on top
export const CHILLERS = [[20.8, 2.7], [20.8, -2.7], [31.6, -2.7]];
export const CHILLER_LONG = 7.4;
export function chillers(pieces, at, top) {
  for (const [u, w] of CHILLERS) {
    pieces.solid("frame", boxAt(at, u, w, CHILLER_LONG, 2.4), top + 0.15, top + 0.45);
    const body = boxAt(at, u, w, CHILLER_LONG - 0.1, 2.3);
    pieces.solid("trim", body, top + 0.45, top + 2.7);
    for (const i of [0, 1, 2, 3]) { // cooling coils between white posts
      const side = pieces.wall(body, i), count = side.long > 4 ? 5 : 1, step = side.long / count;
      for (let n = 0; n < count; n += 1) side.panel("solar", n * step + 0.14, (n + 1) * step - 0.14, top + 1, top + 2.45);
    }
    for (const x of row(-CHILLER_LONG / 2, CHILLER_LONG / 2, 5)) for (const y of [-0.56, 0.56]) {
      pieces.drum("trim", at(u + x, w + y), 0.52, top + 2.7, top + 2.95);
      pieces.drum("frame", at(u + x, w + y), 0.43, top + 2.9, top + 2.99);
      pieces.drum("concrete", at(u + x, w + y), 0.14, top + 2.95, top + 3.04);
    }
  }
  // The water pipes that join them and go down into the building
  for (const k of [-0.25, 0.25]) pieces.solid("court", boxAt(at, 23.5, k, 23, 0.3), top + 0.3, top + 0.6);
  for (const [u, w] of CHILLERS) for (const k of [-0.4, 0.4]) pieces.solid("court", boxAt(at, u + k, w / 2, 0.3, Math.abs(w)), top + 0.3, top + 0.6);
}

// A fan unit on the ground that blows air up a metal duct into the upper floors
export function airDuct(wall, u, { top, floors }) {
  const floor = top / floors, joint = (u0, u1, h0, h1, d, from) => wall.block("frame", u0 - 0.07, u1 + 0.07, h0, h1, d + 0.07, Math.max(0.01, from - 0.07));
  wall.block("concrete", u - 2.7, u + 2.7, 0, 0.3, 4.6, 1.1);
  wall.block("trim", u - 2.3, u + 2.3, 0.3, 2.9, 4.2, 1.5);
  for (const h of row(0.7, 2.6, 8)) wall.panel("frame", u - 2, u - 0.2, h - 0.07, h + 0.07, 4.24); // takes the air in
  wall.plate("frame", Array.from({ length: 20 }, (_, n) => [wall.left(u + 1.1) + 0.85 * Math.cos((n * Math.PI) / 10), 1.6 + 0.85 * Math.sin((n * Math.PI) / 10)]), 4.2, 4.28);
  wall.plate("concrete", Array.from({ length: 12 }, (_, n) => [wall.left(u + 1.1) + 0.25 * Math.cos((n * Math.PI) / 6), 1.6 + 0.25 * Math.sin((n * Math.PI) / 6)]), 4.28, 4.34);
  const end = (floors - 1) * floor + 2.6;
  wall.block("concrete", u - 0.8, u + 0.8, 2.9, 4.3, 3.2, 0.4);
  joint(u - 0.8, u + 0.8, 2.9, 3.02, 3.2, 0.4);
  wall.block("concrete", u - 0.8, u + 0.8, 4.3, end, 1.7, 0.4);
  for (let h = 5.4; h < end; h += 1.5) joint(u - 0.8, u + 0.8, h, h + 0.1, 1.7, 0.4);
  for (let f = 1; f < floors; f += 1) { // a branch into each upper floor
    const low = f * floor + 1.5;
    wall.block("concrete", u - 3, u - 0.8, low, low + 0.95, 1.4, 0.01);
    wall.block("frame", u - 1.7, u - 1.6, low - 0.07, low + 1.02, 1.47, 0.01);
    wall.block("frame", u - 3.1, u - 3, low - 0.07, low + 1.02, 1.47, 0.01);
  }
}
