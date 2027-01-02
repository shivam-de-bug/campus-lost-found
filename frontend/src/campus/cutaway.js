// The shapes of one floor: walls with doors and windows, and the furniture. Everything is a piece as in `furniture.js`.
import { furnish } from "./furniture";
import { planOf } from "./plans";
import { isIn, placeById, toEdge } from "./places";

// Colours of the pieces, the same by day; in the dark look they are dimmed
export const COLOURS = {
  seat: "#4f8f86", wood: "#c89b68", metal: "#9aa5ab", dark: "#3b4249", glow: "#8fd0f0", board: "#2f5d4c", frame: "#8b6844", white: "#f5f3ee", riser: "#ddd6c8", stage: "#b07b4c", step: "#c9ccc9",
  red: "#cf5b4c", blue: "#4a7fc0", green: "#5fa464", yellow: "#edb94a", violet: "#8f78c4", sofa: "#6d8fb0", sheet: "#f7f5f0", blanket: "#7fa3c9", pillow: "#ffffff", pot: "#b56a48", leaf: "#58a556",
  water: "#3fb0d4", tile: "#e4edf0", court: "#4d9a72", net: "#e9eef0", curtain: "#a9d3cb", machine: "#7f99a5", glass: "#a9d6e2",
};
export const HIGH = 1.5; // the walls are cut at this height, in metres
export const STOREY = 3.5;
const sub = (a, b) => [a[0] - b[0], a[1] - b[1]], dot = (a, b) => a[0] * b[0] + a[1] * b[1];

// The pieces of a line that are left between the gaps; a gap is [middle, width] in metres from `a`
function around(a, b, gaps) {
  const long = Math.hypot(...sub(b, a)), out = [];
  let at = 0;
  for (const [mid, wide] of [...gaps].sort((p, q) => p[0] - q[0])) { if (mid - wide / 2 > at) out.push([at, mid - wide / 2]); at = Math.max(at, mid + wide / 2); }
  if (at < long) out.push([at, long]);
  return out.filter(([s, t]) => t - s > 0.05);
}
function run(out, a, b, [s, t], colour, low, high, thick, more = 0) {
  const long = Math.hypot(...sub(b, a)), u = sub(b, a).map((v) => v / long), mid = (s + t) / 2;
  out.push({ shape: "box", colour, at: [a[0] + u[0] * mid, a[1] + u[1] * mid], high: low + high / 2, size: [t - s + more, high, thick], turn: Math.atan2(u[1], u[0]) });
}

// The outer wall: a sill, windows between posts, and a rail. On the ground floor it is open at the entrances.
function outerWall(out, ring, doors, isBelow) {
  ring.forEach((a, i) => {
    const b = ring[(i + 1) % ring.length], d = sub(b, a), long = Math.hypot(...d);
    if (long < 0.05) return;
    if (isBelow) { run(out, a, b, [0, long], "outer", 0, HIGH, 0.28); return; }
    const gaps = doors.map((p) => [dot(sub(p, a), d) / long, Math.abs((p[0] - a[0]) * d[1] - (p[1] - a[1]) * d[0]) / long]).filter(([at, off]) => off < 2.5 && at > 1 && at < long - 1).map(([at]) => [at, 2.6]);
    for (const part of around(a, b, gaps)) {
      const [s, t] = part, wide = t - s;
      run(out, a, b, part, "outer", 0, wide < 1.6 ? HIGH : 0.7, 0.3, 0.28);
      if (wide < 1.6) continue;
      run(out, a, b, part, "pane", 0.7, HIGH - 0.78, 0.06);
      run(out, a, b, part, "outer", HIGH - 0.08, 0.08, 0.26, 0.2);
      const n = Math.max(1, Math.round(wide / 2.6));
      for (let k = 0; k <= n; k += 1) { const at = s + (wide * k) / n; run(out, a, b, [at - 0.14, at + 0.14], "outer", 0.7, HIGH - 0.78, 0.26); }
    }
  });
}

// The walls of a room that are not the outer wall, with a door to the corridor
function roomWalls(out, cell, rings, drawn) {
  const { ring, room, u, v, origin, full, isAlone, mid } = cell, isHome = room.kind === "home";
  if (room.kind === "lobby" || room.kind === "walkway" || room.open) return;
  const isOuter = (p) => rings.some((r) => toEdge(p, r) < 0.08);
  ring.forEach((a, i) => {
    const b = ring[(i + 1) % ring.length], d = sub(b, a), long = Math.hypot(...d), half = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
    if (long < 0.15 || (isOuter(a) && isOuter(b) && isOuter(half))) return;
    const w = d.map((c) => c / long);
    let gaps = [];
    if (room.kind === "void") { run(out, a, b, [0, long], "glass", 0, 1, 0.05); run(out, a, b, [0, long], "metal", 1, 0.07, 0.09); return; } // a railing
    if (isAlone) { // next to each other, or to the lobby; each wall is built once
      const other = [-1, 1].map((s) => [half[0] - w[1] * 0.3 * s, half[1] + w[0] * 0.3 * s]).find((p) => !isIn(p, [...ring, ring[0]]));
      const next = drawn.find((c) => c !== cell && isIn(other, [...c.ring, c.ring[0]]));
      if (next?.isDone) return;
      if ((!isHome || next?.room.kind === "lobby") && long > 2.2) gaps = [[long / 2, isHome ? 1.1 : Math.min(2.4, long * 0.5)]];
    } else if (full) {
      if (Math.abs(dot(w, u)) < 0.3) { const p = [origin[0] + v[0] * mid, origin[1] + v[1] * mid]; gaps = [[dot(sub(p, a), w), 1.9]]; }
    } else if ([a, b].every((p) => dot(sub(p, origin), v) < 0.06)) gaps = room.kind === "stairs" || room.kind === "lift" ? [[long / 2, long]] : long > 9 ? [[1.4, 1.1], [long - 1.4, 1.1]] : [[Math.min(1.1, long / 2), 1]];
    for (const part of around(a, b, gaps)) { run(out, a, b, part, "wall", 0, HIGH, 0.12, 0.11); }
  });
  cell.isDone = true;
}

const made = new Map();
// All pieces of a floor, in lists by their shape. `panes` are the windows and glass, which one can look through.
export function floorPieces(id, floor) {
  const key = `${id} ${floor}`;
  if (!made.has(key)) {
    const place = placeById.get(id), { rings, cells, mass, slabs, holes, seen } = planOf(id, floor), closed = rings.map((r) => [...r, r[0]]), all = [], now = cells.map((c) => ({ ...c }));
    for (const r of rings) outerWall(all, r, floor ? [] : (place.entrances || []).map((e) => e.at), floor < 0);
    for (const c of now) { roomWalls(all, c, closed, now); for (const p of furnish(c)) all.push(p); }
    // Where there is no floor: the rooms below, and the outer walls down to them
    if (seen.length) {
      const under = floorPieces(id, floor - 1), isOwn = (p) => p.colour !== "outer" && p.colour !== "pane" && seen.some((c) => isIn(p.at, [...c.ring, c.ring[0]]));
      for (const p of [...under.box, ...under.round, ...under.ball, ...under.panes]) if (isOwn(p)) all.push({ ...p, high: p.high - STOREY });
      for (const ring of [...holes.map((c) => c.ring), ...slabs.slice(mass.length)]) ring.forEach((a, i) => { const b = ring[(i + 1) % ring.length], down = STOREY * Math.max(...seen.map((c) => c.down)), half = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]; if (closed.some((r) => toEdge(half, r) < 0.08)) run(all, a, b, [0, Math.hypot(...sub(b, a))], "outer", -down, down, 0.28); });
    }
    const isPane = (p) => p.colour === "pane" || p.colour === "glass";
    made.set(key, { box: all.filter((p) => p.shape === "box" && !isPane(p)), round: all.filter((p) => p.shape === "round"), ball: all.filter((p) => p.shape === "ball"), panes: all.filter(isPane) });
  }
  return made.get(key);
}
// The outline of a piece seen from above
export function printOf({ shape, at: [x, y], size: [w, , t], turn }) {
  const c = Math.cos(turn), s = Math.sin(turn), n = shape === "box" ? [[1, 1], [-1, 1], [-1, -1], [1, -1]] : Array.from({ length: 10 }, (_, i) => [Math.cos(i * 0.628), Math.sin(i * 0.628)]);
  return n.map(([a, b]) => [x + (a * w * c - b * t * s) / 2, y + (a * w * s + b * t * c) / 2]);
}
