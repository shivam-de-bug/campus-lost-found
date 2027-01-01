// The monkeys and birds of the 3D map: what they do and when. All of it is decoration and by chance, so it is different
// every time and says nothing about where animals really are.
import { trees } from "./landscape";
import { levelAt } from "./levels";
import { lots } from "./parking";
import { edge, isIn, places, toEdge } from "./places";

const any = (list) => list[Math.floor(Math.random() * list.length)];
const between = (a, b) => a + Math.random() * (b - a);
const apart = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const ease = (k) => k * k * (3 - 2 * k);
const turnTo = (a, b) => Math.atan2(b[1] - a[1], b[0] - a[0]);
const rings = places.filter((p) => p.kind === "building" || p.id === "amphitheatre" || p.id === "iiitd-sign").flatMap((p) => [p.ring, p.wing].filter(Boolean));
const isOpen = (p, room) => isIn(p, edge.ring) && toEdge(p, edge.ring) > 1 && rings.every((r) => !isIn(p, r) && toEdge(p, r) > room);
function isWay(a, b, room) { // nothing in between
  const n = Math.ceil(apart(a, b) / 2);
  for (let i = 1; i < n; i += 1) if (!isOpen([a[0] + ((b[0] - a[0]) * i) / n, a[1] + ((b[1] - a[1]) * i) / n], room)) return false;
  return true;
}

// --- Monkeys ---
// They sit, run from tree to tree, and climb up to shake one. `reach` looks for a tree that is on the screen.
const topOf = (t) => t.high * 1.08;
// Beside the tree, as near to that side as there is open ground inside the campus
function footOf(t, towards) {
  for (let i = 0; i < 12; i += 1) {
    const w = towards + Math.ceil(i / 2) * 0.55 * (i % 2 ? 1 : -1), p = [t.at[0] + Math.cos(w) * (t.r + 0.9), t.at[1] + Math.sin(w) * (t.r + 0.9)];
    if (isOpen(p, 0.8)) return p;
  }
  return [...t.at];
}
function rest(m, least = 2, most = 7) { m.does = m.up ? "perch" : "sit"; m.t = 0; m.time = between(least, most); }
export function newMonkey() {
  const tree = any(trees), turn = between(0, 6.28), m = { tree, turn, at: footOf(tree, turn), high: 0, up: false, size: 1, tip: 0 };
  rest(m, 0.5, 4);
  return m;
}
const begin = (m, does, time, more) => Object.assign(m, { does, time, t: 0 }, more);
export const climb = (m) => begin(m, "climb", 1.1, { side: turnTo(m.tree.at, m.at) });
export const shake = (m) => begin(m, "shake", between(2.2, 3.4));

// Poked by somebody: up the tree, or shake it again
export function pokeMonkey(m) {
  if (m.does === "sit") climb(m);
  else if (m.does === "perch") shake(m);
}
export function moveMonkey(m, dt, { isSeen, reach }) {
  m.t += dt;
  const k = Math.min(1, m.t / m.time), done = k === 1, { tree } = m;
  if (m.does === "sit" || m.does === "perch") {
    if (!done) return false;
    if (!isSeen(m.at, m.high)) { // nobody sees this one: it goes on in a tree that is in the picture
      const next = Math.random() < 0.75 && reach(trees);
      if (next) { m.tree = next; m.at = [...next.at]; m.up = true; begin(m, "appear", 0.7); return true; }
    }
    if (m.up) { if (Math.random() < 0.35) shake(m); else begin(m, "down", 1, { side: turnTo(m.tree.at, footOf(m.tree, between(0, 6.28))) }); return true; }
    const near = trees.filter((t) => t !== tree && apart(t.at, tree.at) < 32 && apart(t.at, tree.at) > 5), next = Math.random() < 0.5 && near.length && any(near);
    if (next) {
      const to = footOf(next, turnTo(next.at, m.at));
      if (isWay(m.at, to, 1)) { begin(m, "run", apart(m.at, to) / 6, { from: m.at, to, tree: next }); return true; }
    }
    climb(m);
    return true;
  }
  if (m.does === "run") {
    const e = k, hop = Math.abs(Math.sin((m.t * 6 * Math.PI) / 2.6)); // a leap about every two and a half metres
    m.at = [m.from[0] + (m.to[0] - m.from[0]) * e, m.from[1] + (m.to[1] - m.from[1]) * e];
    m.turn = turnTo(m.from, m.to); m.high = hop * 0.7; m.tip = Math.cos((m.t * 6 * Math.PI) / 2.6) * 0.25;
    if (done) { m.high = 0; m.tip = 0; rest(m); }
  } else if (m.does === "climb" || m.does === "down") {
    const e = m.does === "climb" ? k : 1 - k, up = Math.min(1, e / 0.7), over = ease(Math.max(0, (e - 0.55) / 0.45)), far = (tree.r + 0.9) * (1 - over);
    m.at = [tree.at[0] + Math.cos(m.side) * far, tree.at[1] + Math.sin(m.side) * far];
    m.high = topOf(tree) * ease(up); m.turn = m.side + Math.PI; m.tip = (1 - over) * 1.1;
    if (done) { m.tip = 0; m.up = m.does === "climb"; m.high = m.up ? topOf(tree) : 0; if (m.up) shake(m); else { m.turn = m.side; rest(m); } }
  } else if (m.does === "appear") {
    m.size = ease(k); m.high = topOf(tree) * (0.75 + 0.25 * k);
    if (done) shake(m);
  } else if (m.does === "shake") {
    const force = Math.sin(Math.PI * k) ** 0.5;
    m.lean = [Math.sin(m.t * 19) * 0.1 * force, Math.cos(m.t * 16) * 0.05 * force];
    m.high = topOf(tree) + Math.abs(Math.sin(m.t * 19)) * 0.35 * force; m.tip = Math.sin(m.t * 19) * 0.2;
    if (done) { m.lean = null; m.tip = 0; m.high = topOf(tree); rest(m, 1.5, 4); }
  }
  return true;
}

// --- Birds on the ground ---
// Small groups that peck, and fly off to another open spot
const openSpot = () => {
  const { left, right, bottom, top } = edge.box;
  for (let i = 0; i < 200; i += 1) {
    const p = [between(left, right), between(bottom, top)];
    if (isOpen(p, 6.5) && trees.every((t) => apart(t.at, p) > t.r + 1.5) && lots.every((l) => !isIn(p, l))) return p;
  }
  return [...any(trees).at];
};
const spots = [];
const spotsNow = () => { while (spots.length < 60) spots.push(openSpot()); return spots; };
export function newGroup() {
  const at = any(spotsNow()), count = 5 + Math.floor(Math.random() * 3);
  return { at, does: "peck", t: 0, time: between(3, 12), birds: Array.from({ length: count }, (_, i) => {
    const w = (i * 6.28) / count + between(-0.4, 0.4), r = between(0.8, 2.8);
    return { off: [Math.cos(w) * r, Math.sin(w) * r], turn: between(0, 6.28), beat: between(0, 6), lag: between(0, 0.12), tone: Math.random() };
  }) };
}
const flyTo = (g, from, to, high) => Object.assign(g, { does: "fly", from, to, t: 0, time: Math.max(2.2, apart(from, to) / 13), rise: high, turn: turnTo(from, to) });
export function scare(g) {
  if (g.does !== "peck") return;
  const to = [...spotsNow()].sort(() => Math.random() - 0.5).find((p) => apart(p, g.at) > 18 && apart(p, g.at) < 110 && isWay(g.at, p, 6));
  if (to) flyTo(g, g.at, to, between(8, 13)); else g.time = g.t + 5;
}
export function moveGroup(g, dt, { isSeen, reach }) {
  g.t += dt;
  if (g.does === "peck") {
    if (g.t < g.time) return Math.sin(g.t * 0.9 + g.time) > 0; // they pause between pecks, and then the map need not be drawn
    const next = !isSeen(g.at, 0) && Math.random() < 0.4 && reach(spotsNow().map((at) => ({ at })))?.at;
    if (next) { // comes down from the air where it can be seen
      const ways = Array.from({ length: 12 }, (_, i) => [next[0] + Math.cos(i * 0.52) * 45, next[1] + Math.sin(i * 0.52) * 45]);
      const clear = ways.filter((p) => isWay([(p[0] + next[0]) / 2, (p[1] + next[1]) / 2], next, 6)); // the higher half is above the roofs
      flyTo(g, any(clear.length ? clear : ways), next, 45); g.t = g.time * 0.3; g.fromAir = true;
    } else scare(g);
    return true;
  }
  if (g.t >= g.time * 1.12) { Object.assign(g, { at: g.to, does: "peck", t: 0, time: between(6, 18), fromAir: false }); g.birds.forEach((b) => { b.turn += between(-1, 1); }); }
  return true;
}
// Where one bird of a group is: its place, height, direction, and how its wings and head are
export function birdOf(g, b) {
  if (g.does === "peck") {
    const beat = Math.sin(g.t * 5 + b.beat), down = Math.sin(g.t * 0.9 + g.time) > 0 && Math.sin(g.t * 1.3 + b.beat * 2) > 0 ? Math.max(0, beat) : 0;
    const at = [g.at[0] + b.off[0], g.at[1] + b.off[1]];
    return { at, high: levelAt(at), turn: b.turn, tip: -down * 0.9, flap: null };
  }
  const k = Math.min(1, Math.max(0, g.t / g.time - b.lag)), e = ease(k), wide = 1 + Math.sin(Math.PI * k) * 0.9;
  const at = [0, 1].map((i) => g.from[i] + (g.to[i] - g.from[i]) * e + b.off[i] * wide);
  const up = g.fromAir ? 1 - ease(k) : Math.min(ease(Math.min(1, k / 0.35)), ease(Math.min(1, (1 - k) / 0.4)));
  const isDown = k === 0 || k === 1;
  const low = [g.from, g.to].map((p) => levelAt([p[0] + b.off[0], p[1] + b.off[1]]));
  return { at, high: low[0] + (low[1] - low[0]) * e + up * g.rise, turn: isDown ? b.turn : g.turn, tip: isDown ? 0 : k < 0.35 ? 0.35 : k > 0.7 ? -0.25 : 0, flap: isDown ? null : Math.sin(g.t * 17 + b.beat) * 0.95 };
}

// --- A flock high over the campus ---
const OVER = 62; // metres, clear of the tallest roofs
export const newFlock = () => ({ does: "away", t: 0, time: between(3, 8), birds: [] });
export function moveFlock(f, dt, { middle }) {
  f.t += dt;
  if (f.t < f.time) return f.does === "over";
  if (f.does === "over") { Object.assign(f, { does: "away", t: 0, time: between(12, 30), birds: [] }); return true; }
  const turn = between(0, 6.28), [x, y] = middle(), far = 190, side = between(-25, 25), count = 7 + Math.floor(Math.random() * 6);
  const start = [x - Math.cos(turn) * far - Math.sin(turn) * side, y - Math.sin(turn) * far + Math.cos(turn) * side];
  Object.assign(f, { does: "over", t: 0, time: (far * 2) / 24, turn, start, bend: between(-14, 14), green: Math.random() < 0.5, // parakeets, or white egrets
    birds: Array.from({ length: count }, (_, i) => ({ back: Math.ceil(i / 2) * 3.4 + between(-0.6, 0.6), side: (i % 2 ? 1 : -1) * Math.ceil(i / 2) * 2.6 + between(-0.6, 0.6), up: between(-1, 1), beat: i * 0.7 })) });
  return true;
}
export function flyerOf(f, b) {
  const gone = f.t * 24 - b.back, k = f.t / f.time, sway = Math.sin(k * 6.28) * f.bend + b.side, c = Math.cos(f.turn), s = Math.sin(f.turn);
  const slope = (Math.cos(k * 6.28) * 6.28 * f.bend) / (24 * f.time);
  return { at: [f.start[0] + c * gone - s * sway, f.start[1] + s * gone + c * sway], high: OVER + b.up + Math.sin(f.t + b.beat) * 0.8, turn: f.turn + Math.atan(slope), tip: 0,
    flap: Math.sin(f.t * (f.green ? 15 : 7) + b.beat) * 0.75, size: ease(Math.min(1, Math.min(k, 1 - k) / 0.12)) };
}
