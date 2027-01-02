// What stands in a room, by its kind. Everything is made up; only the kinds of rooms are known. A piece is a box, a round one or a ball:
// { shape, at: [x, y], high: its middle, size: [along, high, across], turn, colour }. `colour` is a name in COLOURS of `cutaway.js`.
import { isIn } from "./places";

// Works in a frame of the room: `s` along the corridor and `d` away from it, both in metres from the corner at the corridor
export function furnish(cell) {
  const { ring, origin, u, v, long, deep, room } = cell, closed = [...ring, ring[0]], turn = Math.atan2(u[1], u[0]), flip = u[0] * v[1] - u[1] * v[0] < 0 ? -1 : 1, out = [];
  const at = (s, d) => [origin[0] + u[0] * s + v[0] * d, origin[1] + u[1] * s + v[1] * d];
  // A group of pieces stands only where all of it fits into the room. `w` along, `t` away from the corridor.
  const fits = (s, d, w, t) => [[0, 0], [1, 1], [1, -1], [-1, -1], [-1, 1]].every(([a, b]) => isIn(at(s + (a * w) / 2, d + (b * t) / 2), closed));
  // Nothing stands outside the room, wherever its walls run
  const add = (shape, colour, s, d, high, size, spin = 0) => { if (fits(s, d, size[0] * 0.9, size[2] * 0.9)) out.push({ shape, colour, at: at(s, d), high, size, turn: turn + spin * flip }); };
  const box = (colour, s, d, low, [w, h, t], spin) => add("box", colour, s, d, low + h / 2, [w, h, t], spin);
  const round = (colour, s, d, low, r, h) => add("round", colour, s, d, low + h / 2, [r * 2, h, r * 2]);
  const ball = (colour, s, d, high, r) => add("ball", colour, s, d, high, [r * 2, r * 2, r * 2]);
  // `face`: where who sits there looks: [along, away]
  const chair = (s, d, [a, b], colour = "seat") => { box(colour, s, d, 0.36, [0.44, 0.08, 0.44]); box(colour, s - a * 0.2, d - b * 0.2, 0.44, a ? [0.06, 0.44, 0.42] : [0.42, 0.44, 0.06]); box("metal", s, d, 0, [0.08, 0.36, 0.08]); };
  const table = (s, d, w, t, colour = "wood", h = 0.74) => { box(colour, s, d, h - 0.06, [w, 0.06, t]); for (const a of [-1, 1]) box("metal", s + a * (w / 2 - 0.12), d, 0, [0.07, h - 0.06, Math.max(0.07, t - 0.25)]); };
  const screen = (s, d, [a, b]) => { box("dark", s, d, 0.84, a ? [0.05, 0.34, 0.56] : [0.56, 0.34, 0.05]); box("glow", s + a * 0.032, d + b * 0.032, 0.865, a ? [0.012, 0.28, 0.5] : [0.5, 0.28, 0.012]); box("metal", s, d, 0.74, [0.1, 0.12, 0.1]); };
  const plant = (s, d) => { if (!fits(s, d, 0.5, 0.5)) return; round("pot", s, d, 0, 0.17, 0.3); ball("leaf", s, d, 0.56, 0.3); ball("leaf", s + 0.12, d + 0.08, 0.82, 0.2); };
  const grid = (w, t, [s0, s1], [d0, d1], make) => { // as many as there is room for, evenly apart
    const n = Math.floor((s1 - s0) / w), m = Math.floor((d1 - d0) / t);
    for (let i = 0; i < n; i += 1) for (let k = 0; k < m; k += 1) { const s = s0 + ((s1 - s0) * (i + 0.5)) / n, d = d0 + ((d1 - d0) * (k + 0.5)) / m; if (fits(s, d, w * 0.92, t * 0.92)) make(s, d, i, k); }
  };
  const all = [[0.5, long - 0.5], [0.6, deep - 0.5]];
  // A class looks along the corridor to a board. Each row can stand higher than the one in front.
  const classroom = ({ step = 0, pitch = 1.35, wide = 1.5, first = 3 }) => {
    const mid = deep / 2, lead = 0.35;
    box("frame", lead, mid, 0.85, [0.06, 1.15, Math.min(4.6, deep * 0.6)]); box("board", lead + 0.04, mid, 0.92, [0.03, 1.01, Math.min(4.4, deep * 0.58)]);
    table(lead + 1.15, mid + Math.min(1.6, deep * 0.22), 0.6, 1.3); box("wood", lead + 1, mid - Math.min(1.8, deep * 0.25), 0, [0.5, 1.1, 0.6]);
    const rows = Math.floor((long - first - 0.4) / pitch), seats = Math.floor((deep - 0.8) / wide), aisle = Math.floor(seats / 2);
    for (let i = 0; i < rows; i += 1) {
      const s = first + pitch * (i + 0.35), up = i * step;
      if (step) { const part = (k) => 0.3 + ((deep - 0.6) * (k + 0.5)) / 6; for (let k = 0; k < 6; k += 1) if (up && fits(s + 0.15, part(k), pitch, (deep - 0.6) / 6)) box("riser", s + 0.15, part(k), 0, [pitch, up, (deep - 0.6) / 6 + 0.02]); }
      for (let k = 0; k < seats; k += 1) {
        const d = mid + (k - (seats - 1) / 2) * wide + (k < aisle ? -0.35 : 0.35) * (seats > 3 ? 1 : 0);
        if (!fits(s + 0.2, d, pitch * 0.9, wide * 0.9)) continue;
        box("wood", s, d, up + 0.68, [0.42, 0.05, wide * 0.9]); box("metal", s, d, up, [0.05, 0.68, wide * 0.7]);
        for (const e of wide > 1.2 ? [-0.25, 0.25] : [0]) { const q = d + e * wide; box("seat", s + 0.56, q, up + 0.38, [0.4, 0.07, 0.44]); box("seat", s + 0.76, q, up + 0.44, [0.06, 0.42, 0.42]); }
      }
    }
  };
  const office = (w = long, s0 = 0) => {
    const s = s0 + w / 2, d = deep > 4 ? deep * 0.52 : deep * 0.5;
    if (!fits(s, d, Math.min(1.5, w * 0.6), 0.8)) return;
    table(s, d, Math.min(1.5, w - 1.4), 0.7); screen(s, d + 0.05, [0, 1]); chair(s, d + 0.75, [0, -1], "dark");
    if (deep > 4.4 && w > 3) { chair(s - 0.45, d - 0.8, [0, 1]); chair(s + 0.45, d - 0.8, [0, 1]); }
    if (fits(s0 + 0.4, deep - 1.2, 0.4, 1.4)) box("wood", s0 + 0.35, deep - 1.2, 0, [0.38, 1.25, 1.3]);
  };
  const sofa = (s, d, w, [a, b]) => { box("sofa", s, d, 0.1, a ? [0.8, 0.32, w] : [w, 0.32, 0.8]); box("sofa", s - a * 0.34, d - b * 0.34, 0.42, a ? [0.16, 0.4, w] : [w, 0.4, 0.16]); };
  const bed = (s, d, away = 1) => { box("wood", s, d, 0.05, [0.95, 0.3, 2]); box("sheet", s, d, 0.35, [0.9, 0.16, 1.94]); box("blanket", s, d - away * 0.32, 0.4, [0.94, 0.14, 1.25]); box("pillow", s, d + away * 0.72, 0.5, [0.6, 0.1, 0.36]); };
  const pingpong = (s, d) => { box("blue", s, d, 0.7, [2.74, 0.05, 1.52]); box("white", s, d, 0.75, [0.03, 0.15, 1.7]); box("white", s, d, 0.752, [2.74, 0.006, 0.03]); for (const a of [-1, 1]) box("metal", s + a * 0.9, d, 0, [0.08, 0.7, 1.1]); };
  const shelf = (s, d, w, h = 1.5) => { box("wood", s, d, 0, [w, h, 0.45]); const n = Math.floor(w / 0.32); for (let k = 0; k < 3; k += 1) for (let i = 0; i < n; i += 1) { const c = ["red", "blue", "green", "yellow", "white"][(i * 7 + k * 3) % 5]; box(c, s - w / 2 + 0.2 + (i * (w - 0.4)) / Math.max(1, n - 1), d, 0.12 + k * 0.47, [0.24, 0.32, 0.49]); } };
  const counter = (s, d, w) => { box("wood", s, d, 0, [w, 0.98, 0.55]); box("white", s, d, 0.98, [w + 0.1, 0.06, 0.66]); };

  const MAKE = {
    classroom: () => classroom({}), seminar: () => classroom({ wide: 0.9, first: 2.6 }), tiered: () => classroom({ step: 0.14, pitch: 1.3, wide: 1.15, first: 3.6 }),
    auditorium: () => {
      const mid = deep / 2;
      for (let k = 0; k < 8; k += 1) { const d = (deep * (k + 0.5)) / 8; if (fits(2.3, d, 4, deep / 8)) box("stage", 2.3, d, 0, [4, 0.6, deep / 8 + 0.02]); }
      box("frame", 0.5, mid, 0.7, [0.1, 1.9, 8.2]); box("glow", 0.58, mid, 0.78, [0.04, 1.74, 7.9]); box("wood", 3.4, mid - 4.4, 0.6, [0.5, 1.1, 0.7]);
      const rows = Math.floor((long - 6.5) / 1.05), seats = Math.floor((deep - 1.6) / 0.62);
      for (let i = 0; i < rows; i += 1) {
        const s = 6.3 + i * 1.05, up = i * 0.085;
        for (let k = 0; k < 8 && up; k += 1) { const d = (deep * (k + 0.5)) / 8; if (fits(s, d, 1, deep / 8)) box("riser", s, d, 0, [1.06, up, deep / 8 + 0.02]); }
        for (let k = 0; k < seats; k += 1) { const off = (k - (seats - 1) / 2) * 0.62; if (Math.abs(Math.abs(off) - deep * 0.2) < 0.55) continue; if (fits(s, mid + off, 0.9, 0.6)) { box("red", s, mid + off, up + 0.32, [0.44, 0.12, 0.5]); box("red", s + 0.24, mid + off, up + 0.38, [0.1, 0.56, 0.5]); } }
      }
    },
    lab: () => { grid(3.4, 2.5, ...all, (s, d, i, k) => { table(s, d, 2.6, 0.95, "white", 0.86); box("metal", s - 0.7, d, 0.86, [0.5, 0.3, 0.4]); box("glow", s - 0.7, d - 0.21, 0.93, [0.36, 0.17, 0.01]); box((i + k) % 2 ? "blue" : "green", s + 0.25, d + 0.1, 0.86, [0.5, 0.07, 0.36]); screen(s + 0.95, d + 0.1, [0, -1]); for (const a of [-0.7, 0.5]) { round("dark", s + a, d - 0.85, 0.5, 0.18, 0.06); round("metal", s + a, d - 0.85, 0, 0.04, 0.5); } }); },
    computers: () => { box("frame", 0.3, deep / 2, 0.85, [0.06, 1.1, Math.min(3.6, deep * 0.55)]); box("board", 0.34, deep / 2, 0.9, [0.03, 1, Math.min(3.4, deep * 0.52)]); grid(1.75, 1.25, [1.6, long - 0.4], [0.7, deep - 0.5], (s, d) => { table(s, d, 0.7, 1.2); screen(s - 0.1, d, [1, 0]); box("dark", s + 0.18, d, 0.74, [0.14, 0.02, 0.4]); chair(s + 0.68, d, [-1, 0]); }); },
    office: () => office(),
    offices: () => { const n = Math.max(1, Math.round(long / 3.6)); for (let i = 0; i < n; i += 1) { office(long / n, (long * i) / n); if (i && fits((long * i) / n, deep / 2, 0.1, deep * 0.8)) box("glass", (long * i) / n, deep / 2, 0, [0.06, 1.3, deep * 0.8]); } },
    lobby: () => {
      if (long * deep > 60) grid(7, 4.6, [1, long - 1], [1, deep - 1], (s, d, i, k) => { if ((i + k) % 2) { box("white", s, d, 0.3, [2.4, 1.3, 0.08]); box(["green", "blue", "yellow"][i % 3], s, d - 0.05, 0.45, [2.1, 1, 0.04]); } else { sofa(s, d + 0.5, 2, [0, -1]); round("wood", s, d - 0.6, 0, 0.4, 0.38); plant(s + 1.6, d + 0.5); } });
      else if (fits(long / 2, deep / 2, 2, 1)) sofa(long / 2, deep / 2, 1.9, [0, -1]);
      for (const k of room.arm === "L" ? [0, 1] : []) { const s = long / 2 + (k ? 1.3 : -1.3), d = deep - 1.4; if (fits(s, d, 2.1, 2)) { box("metal", s, d, 0, [2, 1.45, 1.9]); box("dark", s, d - 0.96, 0.05, [1.1, 1.3, 0.03]); } }
    },
    desk: () => { const s = long / 2, d = deep / 2; counter(s, d, Math.min(4, long - 1.6)); for (const a of [-0.9, 0.9]) { if (long > 4) { screen(s + a, d, [0, 1]); chair(s + a, d + 0.9, [0, -1], "dark"); } } if (fits(s, deep - 0.6, 3, 0.5)) shelf(s, deep - 0.5, Math.min(4, long - 1.6)); plant(0.7, 0.9); plant(long - 0.7, 0.9); },
    stacks: () => grid(4.4, 1.75, ...all, (s, d) => shelf(s, d, 3.8)),
    reading: () => grid(3.4, 2.7, ...all, (s, d) => { table(s, d, 2.5, 1.1); box("green", s, d, 0.98, [0.5, 0.1, 0.16]); box("metal", s, d, 0.74, [0.04, 0.26, 0.04]); for (const a of [-0.75, 0, 0.75]) for (const b of [-1, 1]) chair(s + a, d + b * 0.85, [0, -b]); }),
    lounge: () => grid(3.6, 3.2, ...all, (s, d) => { sofa(s, d + 1, 2, [0, -1]); sofa(s, d - 1, 2, [0, 1]); table(s, d, 1.1, 0.6, "wood", 0.42); box("white", s + 0.2, d, 0.42, [0.34, 0.02, 0.44]); }),
    pods: () => grid(2.9, 2.9, ...all, (s, d) => { box("glass", s, d + 1.25, 0, [2.5, 1.35, 0.06]); box("glass", s + 1.25, d, 0, [0.06, 1.35, 2.5]); round("wood", s, d, 0.68, 0.6, 0.06); round("metal", s, d, 0, 0.06, 0.68); for (const [a, b] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) chair(s + a * 0.85, d + b * 0.85, [-a, -b]); }),
    dining: () => grid(3.1, 2.3, ...all, (s, d) => { table(s, d, 2.5, 0.8, "white"); box("wood", s, d - 0.75, 0.4, [2.4, 0.06, 0.32]); box("wood", s, d + 0.75, 0.4, [2.4, 0.06, 0.32]); for (const a of [-0.8, 0, 0.8]) { box("metal", s + a, d - 0.2, 0.74, [0.36, 0.025, 0.28]); box("metal", s + a, d + 0.2, 0.74, [0.36, 0.025, 0.28]); } for (const a of [-1, 1]) for (const b of [-0.75, 0.75]) box("metal", s + a, d + b, 0, [0.06, 0.4, 0.25]); }),
    cafe: () => { if (fits(long / 2, deep - 1, Math.min(5, long - 1.4), 0.6)) { counter(long / 2, deep - 1.4, Math.min(5, long - 1.4)); box("red", long / 2 - 1, deep - 1.4, 1.04, [0.6, 0.4, 0.4]); box("metal", long / 2 + 0.6, deep - 1.4, 1.04, [0.7, 0.45, 0.4]); } grid(2.6, 2.6, [0.5, long - 0.5], [0.5, deep - 2.2], (s, d) => { round("wood", s, d, 0.7, 0.45, 0.05); round("metal", s, d, 0, 0.05, 0.7); for (const a of [0.8, -0.8]) { chair(s + a, d, [-Math.sign(a), 0], "yellow"); chair(s, d + a, [0, -Math.sign(a)], "yellow"); } }); },
    kitchen: () => grid(3.2, 2.2, ...all, (s, d) => { box("metal", s, d, 0, [2.7, 0.88, 0.8]); for (const a of [-0.8, 0.1]) { round("dark", s + a, d, 0.88, 0.26, 0.03); round("metal", s + a, d, 0.91, 0.24, 0.28); } }),
    shop: () => { counter(long / 2, Math.min(1.7, deep * 0.3), Math.min(2.6, long - 1)); grid(2.8, 1.6, [0.5, long - 0.5], [2.6, deep - 0.4], (s, d) => shelf(s, d, 2.2, 1.45)); },
    atm: () => grid(1.5, 1.8, [0.4, Math.min(long - 0.3, 3.6)], [0.8, Math.min(deep, 3)], (s, d) => { box("blue", s, d, 0, [0.7, 1.45, 0.6]); box("glow", s, d - 0.31, 0.95, [0.42, 0.3, 0.02]); box("dark", s, d - 0.33, 0.78, [0.4, 0.08, 0.1]); }),
    club: () => grid(3.6, 3.4, ...all, (s, d, i, k) => { if ((i + k) % 3 === 2) { sofa(s, d, 2, [0, -1]); round("yellow", s + 1.4, d - 0.6, 0, 0.35, 0.4); } else { table(s, d, 1.9, 1); for (const a of [-0.5, 0.5]) for (const b of [-1, 1]) chair(s + a, d + b * 0.8, [0, -b], ["green", "yellow", "blue"][(i + k) % 3]); } }),
    council: () => { const w = Math.min(5.4, long - 2.6), s = long / 2, d = deep / 2; table(s, d, w, 1.4); for (let a = -w / 2 + 0.5; a <= w / 2 - 0.4; a += 0.85) for (const b of [-1, 1]) chair(s + a, d + b * 1.1, [0, -b], "dark"); if (fits(0.4, d, 0.2, 3)) { box("frame", 0.35, d, 0.8, [0.06, 1.1, 3]); box("glow", 0.39, d, 0.86, [0.02, 0.98, 2.84]); } plant(long - 0.7, deep - 0.9); },
    music: () => { const s = long / 2, d = deep / 2; round("red", s + 1.6, d, 0.05, 0.32, 0.55); round("white", s + 1.6, d, 0.6, 0.31, 0.03); for (const [a, b] of [[0.75, 0.5], [0.7, -0.5], [1.2, 0.9]]) { round("red", s + a, d + b, 0.35, 0.18, 0.28); round("white", s + a, d + b, 0.63, 0.175, 0.02); } for (const b of [-0.95, 1.1]) { round("yellow", s + 1.9, d + b, 1.05, 0.28, 0.02); round("metal", s + 1.9, d + b, 0, 0.02, 1.05); } box("dark", s - 1.7, d + 0.6, 0.72, [1.45, 0.12, 0.4]); box("white", s - 1.7, d + 0.47, 0.84, [1.35, 0.015, 0.14]); box("metal", s - 1.7, d + 0.6, 0, [1, 0.72, 0.06]); chair(s - 1.7, d - 0.3, [0, 1]); for (const a of [-1, 1]) if (fits(s + a * (long / 2 - 0.8), deep - 0.9, 0.7, 0.6)) box("dark", s + a * (long / 2 - 0.8), deep - 0.9, 0, [0.6, 1.1, 0.5]); },
    art: () => grid(2.5, 2.7, ...all, (s, d, i, k) => { box("wood", s, d, 0, [0.06, 1.45, 0.06]); box("white", s, d - 0.07, 0.62, [0.85, 0.75, 0.04]); box(["red", "blue", "yellow", "green"][(i + k * 2) % 4], s - 0.1, d - 0.1, 0.85, [0.4, 0.3, 0.012]); round("wood", s, d - 1, 0.44, 0.19, 0.05); round("metal", s, d - 1, 0, 0.04, 0.44); }),
    games: () => grid(4.6, 3.7, ...all, (s, d, i, k) => { if ((i + k) % 2) { box("wood", s, d, 0.45, [2.7, 0.32, 1.5]); box("green", s, d, 0.77, [2.45, 0.02, 1.25]); for (const [a, c] of [[-0.6, "white"], [0.5, "red"], [0.62, "yellow"], [0.62, "blue"]]) ball(c, s + a, d + (c === "blue" ? 0.1 : c === "yellow" ? -0.06 : 0), 0.82, 0.04); for (const a of [-1, 1]) box("dark", s + a, d, 0, [0.16, 0.45, 1]); } else if (i % 3 === 1) { table(s, d, 0.85, 0.85, "wood"); box("white", s, d, 0.74, [0.6, 0.03, 0.6]); chair(s - 0.85, d, [1, 0]); chair(s + 0.85, d, [-1, 0]); } else pingpong(s, d); }),
    tabletennis: () => grid(5, 3.2, ...all, pingpong),
    pool: () => {
      const w = Math.min(25, long - 3), t = Math.min(10.5, deep - 3), s = long / 2, d = deep / 2;
      box("tile", s, d, 0, [w + 1, 0.16, t + 1]); box("water", s, d, 0.06, [w, 0.14, t]);
      for (let k = 1; k < 5; k += 1) for (let i = 0; i < 24; i += 1) box(i % 4 < 2 ? "red" : "white", s - w / 2 + ((i + 0.5) * w) / 24, d - t / 2 + (t * k) / 5, 0.17, [w / 24 - 0.06, 0.07, 0.07]);
      for (let k = 0; k < 5; k += 1) box("white", s - w / 2 - 0.3, d - t / 2 + (t * (k + 0.5)) / 5, 0.16, [0.5, 0.45, 0.55]);
    },
    // The courts lie across the hall; the pieces of each at [a, b] from its middle
    badminton: () => grid(6.9, 14, [0.2, long - 0.2], [0.2, deep - 0.2], (s, d) => {
      const put = (colour, a, b, low, [w, h, t]) => box(colour, s + b, d + a, low, [t, h, w]), line = (a, b, w, t) => put("white", a, b, 0.03, [w, 0.008, t]);
      put("court", 0, 0, 0, [13.4, 0.03, 6.1]);
      for (const b of [-3.03, -2.57, 2.57, 3.03]) line(0, b, 13.4, 0.05);
      for (const a of [-6.68, -5.9, -1.98, 1.98, 5.9, 6.68]) line(a, 0, 0.05, 6.1);
      line(-4.3, 0, 4.7, 0.05); line(4.3, 0, 4.7, 0.05);
      put("net", 0, 0, 0.79, [0.03, 0.72, 6.1]); put("white", 0, 0, 1.5, [0.05, 0.05, 6.1]);
      for (const b of [-3.1, 3.1]) round("metal", s + b, d, 0, 0.04, 1.55);
    }),
    squash: () => {
      const isTurned = room.turned, size = isTurned ? [9.9, 6.9] : [6.9, 9.9];
      if (!isTurned) for (let s = 1.6; s < long - 1; s += 3.2) for (const d of [12.4, 15]) box("wood", s, d, 0.3, [2.2, 0.14, 0.5]);
      grid(...size, [0.2, long - 0.2], isTurned ? [0.3, deep - 0.3] : [0.3, 10.5], (s, d) => {
        const put = (colour, a, b, low, [w, h, t]) => (isTurned ? box(colour, s + b, d + a, low, [t, h, w]) : box(colour, s + a, d + b, low, [w, h, t]));
        put("wood", 0, 0, 0, [6.4, 0.03, 9.6]); put("red", 0, 0.7, 0.03, [6.4, 0.008, 0.06]); put("red", 0, -2.1, 0.03, [0.06, 0.008, 5.4]);
        put("white", 0, 4.8, 0, [6.4, 1.45, 0.1]); put("red", 0, 4.74, 0.45, [6.4, 0.06, 0.02]);
        for (const a of [-3.25, 3.25]) put("white", a, 0, 0, [0.1, 1.45, 9.6]);
        put("glass", 0, -4.8, 0, [6.4, 1.45, 0.06]);
      });
    },
    gym: () => grid(2.7, 2.6, ...all, (s, d, i, k) => { const n = (i + k * 2) % 4; if (n < 2) { box("dark", s, d, 0.05, [0.75, 0.16, 1.7]); box("metal", s - 0.36, d + 0.6, 0.2, [0.05, 1, 0.05]); box("metal", s + 0.36, d + 0.6, 0.2, [0.05, 1, 0.05]); box("dark", s, d + 0.65, 1.1, [0.75, 0.25, 0.08]); } else if (n === 2) { box("dark", s, d, 0.38, [0.34, 0.1, 1.2]); for (const a of [-0.5, 0.5]) box("metal", s + a, d + 0.45, 0, [0.06, 1.05, 0.06]); box("metal", s, d + 0.45, 1.02, [1.9, 0.035, 0.035]); for (const a of [-0.85, 0.85]) { box("dark", s + a, d + 0.45, 0.84, [0.1, 0.4, 0.4]); box("red", s + a * 0.9, d + 0.45, 0.89, [0.08, 0.3, 0.3]); } } else { box("metal", s, d, 0.3, [1.8, 0.06, 0.4]); box("metal", s, d, 0.7, [1.8, 0.06, 0.4]); for (let a = -0.7; a < 0.8; a += 0.35) for (const h of [0.42, 0.82]) { ball("dark", s + a - 0.07, d, h, 0.075); ball("dark", s + a + 0.07, d, h, 0.075); } } }),
    snooker: () => grid(3, 4.6, ...all, (s, d, i, k) => { // the tables stand away from the corridor
      const isBig = (i + k) % 2 === 0, [w, t] = isBig ? [1.85, 3.5] : [1.4, 2.5];
      for (const a of [-1, 1]) for (const b of [-1, 1]) box("dark", s + a * (w / 2 - 0.25), d + b * (t / 2 - 0.25), 0, [0.16, 0.5, 0.16]);
      box("wood", s, d, 0.48, [w, 0.3, t]); box(isBig ? "green" : "blue", s, d, 0.78, [w - 0.26, 0.02, t - 0.26]);
      for (const a of [-1, 1]) for (const b of [-1, 0, 1]) round("dark", s + a * (w / 2 - 0.15), d + b * (t / 2 - 0.15), 0.79, 0.07, 0.02);
      for (let r = 0; r < 4; r += 1) for (let n = 0; n <= r; n += 1) ball(isBig ? "red" : ["yellow", "red", "violet", "dark"][(r + n) % 4], s + (n - r / 2) * 0.11, d + t * 0.2 + r * 0.1, 0.84, 0.05);
      ball("white", s + 0.12, d - t * 0.28, 0.84, 0.05); box("frame", s - w * 0.2, d - t * 0.1, 0.86, [0.03, 0.03, 1.3], 0.35);
    }),
    store: () => { for (let d = 1.6; d < deep - 0.6; d += 2.1) for (let s = 1.5; s < long - 1; s += 2.2) { if (!fits(s, d, 2, 0.6)) continue; box("metal", s, d, 0, [1.9, 0.06, 0.5]); for (const h of [0.5, 1]) box("metal", s, d, h, [1.9, 0.04, 0.5]); for (const a of [-0.92, 0.92]) box("metal", s + a, d, 0, [0.05, 1.4, 0.5]); for (const h of [0.06, 0.54, 1.04]) for (const a of [-0.55, 0.05, 0.6]) if ((Math.round(s + d * 3 + h * 7 + a * 5)) % 4) box(["wood", "blue", "frame"][Math.abs(Math.round(a * 3 + d + h * 4)) % 3], s + a, d, h, [0.46, 0.3, 0.4]); } },
    walkway: () => {}, void: () => {},
    yoga: () => { box("glass", 0.15, deep / 2, 0, [0.05, 1.4, Math.min(deep - 1.5, 7)]); grid(1.5, 2.5, ...all, (s, d, i, k) => { box(["blue", "violet", "green", "red"][(i + k) % 4], s, d, 0, [0.66, 0.025, 1.8]); if ((i * 3 + k) % 4 === 0) ball("yellow", s + 0.1, d + 0.3, 0.3, 0.28); }); },
    bedroom: () => {
      const n = (room.part || 0) % 3, mid = long / 2, far = deep - 1.3;
      if (fits(0.75, far, 1, 2.1)) bed(0.75, far); if (n !== 1 && long > 2.6 && fits(long - 0.75, far, 1, 2.1)) bed(long - 0.75, far);
      if (deep > 4.2) { if (fits(long - 0.55, deep - 3.1, 0.7, 1.1)) { table(long - 0.5, deep - 3.1, 0.6, 1.1); chair(long - 1.15, deep - 3.1, [1, 0], "blue"); } if (fits(0.45, deep - 3.2, 0.6, 1)) box("wood", 0.42, deep - 3.2, 0, [0.55, 1.4, 1]); } else if (fits(mid, 0.9, 0.9, 0.5)) table(mid, 0.9, 0.9, 0.5);
    },
    guest: () => { const d = deep - 1.3, s = Math.min(long - 1.6, 2); if (fits(s, d, 2, 2.1)) { bed(s - 0.48, d); bed(s + 0.48, d); } if (fits(long - 1.1, deep * 0.45, 1.6, 1.6)) { sofa(long - 0.8, deep * 0.45, 1.6, [-1, 0]); round("wood", long - 1.9, deep * 0.45, 0, 0.35, 0.4); } if (fits(1, 2, 1.4, 0.6)) { table(1.1, 2.2, 1.3, 0.55); chair(1.1, 2.9, [0, -1]); } plant(0.6, 0.8); },
    home: () => { let n = 0; grid(4.2, 3.9, [0.4, long - 0.4], [0.4, deep - 0.4], (s, d) => { const k = n % 5; n += 1; if (k === 0) { sofa(s, d + 1, 2.2, [0, -1]); table(s, d, 1.1, 0.6, "wood", 0.42); box("dark", s, d - 1.2, 0.45, [1.4, 0.75, 0.06]); box("wood", s, d - 1.2, 0, [1.8, 0.42, 0.4]); } else if (k === 1) { bed(s - 0.48, d + 0.3); bed(s + 0.48, d + 0.3); box("wood", s + 1.5, d, 0, [0.55, 1.45, 1.8]); } else if (k === 2) { table(s, d, 1.7, 0.9); for (const a of [-0.45, 0.45]) for (const b of [-1, 1]) chair(s + a, d + b * 0.8, [0, -b], "yellow"); } else if (k === 3) { bed(s - 0.6, d + 0.2); table(s + 1, d - 0.6, 1.1, 0.55); chair(s + 1, d + 0.1, [0, -1], "blue"); plant(s + 1.4, d + 1.2); } else { counter(s, d + 1, 2.8); box("metal", s + 0.8, d + 1, 1.04, [0.6, 0.06, 0.5]); box("white", s - 1.3, d - 0.6, 0, [0.7, 1.45, 0.7]); } }); },
    clinic: () => { if (fits(1.7, 1.6, 2.2, 0.7)) { table(1.7, 1.6, 1.5, 0.7, "white"); screen(1.7, 1.65, [0, 1]); chair(1.7, 2.4, [0, -1], "dark"); } grid(2.3, 2.6, [3.3, long - 0.4], [Math.max(0.6, deep - 3.2), deep - 0.3], (s, d) => { box("metal", s, d, 0.25, [0.9, 0.2, 2]); box("sheet", s, d, 0.45, [0.88, 0.14, 1.95]); box("pillow", s, d + 0.72, 0.59, [0.6, 0.1, 0.34]); box("curtain", s - 1.05, d, 0.1, [0.05, 1.35, 2]); }); if (fits(long - 0.5, 1.4, 0.5, 1.4)) { box("white", long - 0.45, 1.4, 0, [0.42, 1.45, 1.2]); box("red", long - 0.67, 1.4, 0.9, [0.02, 0.34, 0.11]); box("red", long - 0.67, 1.4, 1.015, [0.02, 0.11, 0.34]); } },
    plant: () => grid(4, 3.2, ...all, (s, d, i) => { box("machine", s, d, 0.1, [2.8, 1.1, 1.6]); box("dark", s, d, 0, [3, 0.1, 1.8]); if (i % 2) for (const a of [-0.7, 0.7]) round("dark", s + a, d, 1.2, 0.5, 0.12); else { round("metal", s - 0.6, d, 1.2, 0.35, 0.25); box("glow", s + 0.7, d - 0.81, 0.6, [0.5, 0.35, 0.02]); } }),
    control: () => { const s = long / 2, d = deep / 2; table(s, d, Math.min(4, long - 1.4), 0.8); for (let a = -1.3; a <= 1.4; a += 1.3) if (fits(s + a, d, 0.8, 2)) { screen(s + a, d + 0.1, [0, -1]); chair(s + a, d - 0.85, [0, 1], "dark"); } if (fits(s, deep - 0.5, 3, 0.3)) for (const a of [-1.05, 0, 1.05]) { box("dark", s + a, deep - 0.4, 0.75, [1, 0.62, 0.06]); box("glow", s + a, deep - 0.44, 0.79, [0.92, 0.54, 0.02]); } },
    stairs: () => { const n = 9, run = Math.min(deep - 0.8, 4.4), w = Math.min(1.35, (long - 0.5) / 2); for (let i = 0; i < n; i += 1) { const d = 0.6 + (run * (i + 0.5)) / n; if (fits(long / 2, d, w * 2, run / n)) { box("step", long / 2 - w / 2 - 0.05, d, 0, [w, 0.15 * (i + 1), run / n + 0.01]); box("step", long / 2 + w / 2 + 0.05, d, 0, [w, 0.08 * (n - i) * 0.5, run / n + 0.01]); } } },
    lift: () => { const t = Math.min(2, deep - 0.5), s = long / 2; if (!fits(s, t / 2 + 0.3, Math.min(2, long - 0.3), t)) return; box("metal", s, t / 2 + 0.3, 0, [Math.min(2, long - 0.3), 1.45, t]); box("dark", s, 0.28, 0.05, [1.1, 1.3, 0.03]); box("metal", s, 0.26, 0.05, [0.04, 1.3, 0.03]); },
    toilets: () => { grid(1.1, 1.7, [0.3, long - 0.3], [deep - 2.1, deep - 0.2], (s, d) => { box("white", s, d + 0.35, 0, [0.4, 0.4, 0.6]); box("white", s, d + 0.68, 0.4, [0.44, 0.4, 0.16]); box("tile", s + 0.53, d, 0, [0.04, 1.35, 1.5]); }); if (deep > 4) grid(0.95, 0.6, [0.4, long - 0.4], [0.5, 1.2], (s, d) => { box("white", s, d, 0.72, [0.6, 0.14, 0.42]); round("metal", s, d, 0, 0.06, 0.72); }); },
    blank: () => {},
  };
  MAKE[room.kind]();
  return out;
}
