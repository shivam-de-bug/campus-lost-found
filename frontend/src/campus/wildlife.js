// The monkeys and birds of the 3D map: what they do and when. All of it is decoration and by chance, so it is different
// every time and says nothing about where animals really are.
import { beds, boulders, hedges, shrubs, trees as all } from "./landscape";
import { seatsIn } from "./landscape3d";
import { levelAt } from "./levels";
import { lots } from "./parking";
import { edge, isIn, places, toEdge } from "./places";
import { isByWay, surfaceAt } from "./surface";

// Nothing sits on a palm, and no monkey climbs one
const trees = all.filter((t) => t.kind !== "palm");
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
// In a tree they sit on the side of its crown, a little down between the leaves
function seatIn(tree, side) {
  const turned = (s) => Math.abs(Math.atan2(Math.sin(s.out - side), Math.cos(s.out - side)));
  const seat = seatsIn(all.indexOf(tree)).filter((s) => s.far > 0.45).reduce((a, b) => (turned(b) < turned(a) ? b : a)), deep = 0.26;
  return { at: [seat.at[0] - Math.cos(seat.out) * deep, seat.at[1] - Math.sin(seat.out) * deep], high: seat.high - deep, out: seat.out };
}
const mix = (a, b, k) => [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k];
const settleIn = (m) => { m.at = [...m.seat.at]; m.high = m.seat.high; m.turn = m.seat.out; m.tip = 0; };
// No wall or steep bank in between
function isEven(a, b) {
  const n = Math.ceil(apart(a, b) / 0.2);
  for (let i = 1, was = surfaceAt(a); i <= n; i += 1) { const now = surfaceAt(mix(a, b, i / n)); if (Math.abs(now - was) > 0.45) return false; was = now; }
  return true;
}
// Beside the tree, as near to that side as there is open ground inside the campus
function footOf(t, towards) {
  for (let i = 0; i < 12; i += 1) {
    const w = towards + Math.ceil(i / 2) * 0.55 * (i % 2 ? 1 : -1), p = [t.at[0] + Math.cos(w) * (t.r + 0.9), t.at[1] + Math.sin(w) * (t.r + 0.9)];
    if (isOpen(p, 0.8) && isEven(p, t.at)) return p;
  }
  return [...t.at];
}
function rest(m, least = 2, most = 7) { m.does = m.up ? "perch" : "sit"; m.t = 0; m.time = between(least, most); }
export function newMonkey() {
  const tree = any(trees), turn = between(0, 6.28), m = { tree, turn, at: footOf(tree, turn), high: 0, up: false, size: 1, tip: 0 };
  m.high = surfaceAt(m.at);
  rest(m, 0.5, 4);
  return m;
}
const begin = (m, does, time, more) => Object.assign(m, { does, time, t: 0 }, more);
export const climb = (m) => { const side = turnTo(m.tree.at, m.at); begin(m, "climb", 1.9, { side, foot: m.at, seat: seatIn(m.tree, side) }); };
export const shake = (m) => begin(m, "shake", between(2.2, 3.4));

// Poked by somebody: up the tree, or shake it again
export function pokeMonkey(m) {
  if (m.does === "sit") climb(m);
  else if (m.does === "perch") shake(m);
}
// What is to be seen of it: it turns round softly, its legs follow how far it has gone, and it gets up and sits down
export function moveMonkey(m, dt, eyes) {
  const was = m.at, high = m.high, did = m.does, acts = doMonkey(m, dt, eyes), isNew = m.does === "appear" || apart(was, m.at) > 3;
  m.facing = isNew ? m.turn : (m.facing ?? m.turn) + Math.atan2(Math.sin(m.turn - (m.facing ?? m.turn)), Math.cos(m.turn - (m.facing ?? m.turn))) * (1 - Math.exp(-dt * 9));
  const gone = isNew ? 0 : apart(was, m.at) + (did === "run" ? 0 : Math.abs(m.high - high)), fast = gone / Math.max(dt, 0.001);
  m.stride = (m.stride || 0) + (Math.min(1, fast / (did === "run" ? 4 : 1.6)) - (m.stride || 0)) * (1 - Math.exp(-dt * 10));
  m.phase = ((m.phase || 0) + (gone * 2 * Math.PI) / (did === "run" ? 1.9 : 0.8)) % (2 * Math.PI);
  m.mood = (m.mood ?? Math.random() * 40) + dt;
  m.look = 0.75 * Math.sin(m.mood * 0.7) * Math.min(1, Math.max(0, Math.sin(m.mood * 0.37) * 2 + 0.6));
  const itches = m.does === "sit" || m.does === "perch" ? Math.max(0, Math.min(1, (Math.sin(m.mood * 0.55) - 0.55) * 6)) : 0;
  m.scratch = (m.scratch || 0) + (itches - (m.scratch || 0)) * (1 - Math.exp(-dt * 7));
  return acts;
}
function doMonkey(m, dt, { isSeen, reach }) {
  m.t += dt;
  const k = Math.min(1, m.t / m.time), done = k === 1, { tree } = m;
  if (m.does === "sit" || m.does === "perch") {
    if (!done) { if (m.up) m.turn = m.seat.out + Math.sin(m.t * 0.9) * 0.5 * Math.min(1, m.t); return true; } // looks about
    if (!isSeen(m.at, m.high)) { // nobody sees this one: it goes on in a tree that is in the picture
      const next = Math.random() < 0.75 && reach(trees);
      if (next) { m.tree = next; m.up = true; m.seat = seatIn(next, between(0, 6.28)); settleIn(m); begin(m, "appear", 1); return true; }
    }
    if (m.up) { if (Math.random() < 0.35) shake(m); else { const foot = footOf(m.tree, m.seat.out); begin(m, "down", 1.7, { foot, side: turnTo(m.tree.at, foot) }); } return true; }
    const near = trees.filter((t) => t !== tree && apart(t.at, tree.at) < 32 && apart(t.at, tree.at) > 5), next = Math.random() < 0.5 && near.length && any(near);
    if (next) {
      const to = footOf(next, turnTo(next.at, m.at));
      if (isWay(m.at, to, 1) && isEven(m.at, to)) { 
        const mid = mix(m.at, to, 0.5), half = apart(m.at, to) / 2 + 2;
        begin(m, "run", apart(m.at, to) / 5 + 1.1, { from: m.at, to, tree: next, hurdles: [...hedges, ...beds].map((h) => h.at).filter((h) => apart(h, mid) < half && toEdge(h, [m.at, to]) < 1) });
        return true;
      }
    }
    climb(m);
    return true;
  }
  if (m.does === "run") {
    // Gets up and turns, then gallops, and slows down before it sits. Jumps over hedges.
    const go = Math.min(1, Math.max(0, (m.t - 0.35) / (m.time - 0.7))), a = Math.min(0.3, 0.8 / m.time), e = (go < a ? (go * go) / (2 * a) : go > 1 - a ? 1 - a - ((1 - go) ** 2) / (2 * a) : go - a / 2) / (1 - a);
    const over = (m.hurdles || []).reduce((h, p) => Math.max(h, 1 - apart(p, m.at) / 2), 0), rises = 1 - ease(Math.min(1, Math.min(m.t, m.time - m.t) / 0.35)), leap = m.stride || 0;
    m.at = [m.from[0] + (m.to[0] - m.from[0]) * e, m.from[1] + (m.to[1] - m.from[1]) * e];
    m.ground = m.t <= dt * 1.5 ? surfaceAt(m.from) : m.ground + (surfaceAt(m.at) - m.ground) * Math.min(1, dt * 9); // leaps off a ledge instead of dropping
    m.turn = turnTo(m.from, m.to); m.high = m.ground + Math.max(0, Math.sin(m.phase || 0)) * 0.22 * leap + 1.15 * ease(Math.min(1, over * 1.5)) * (1 - rises) + rises * 0.3; m.tip = Math.cos(m.phase || 0) * 0.16 * leap + rises * 0.75;
    if (done) { m.high = surfaceAt(m.at); m.tip = 0; rest(m); }
  } else if (m.does === "climb" || m.does === "down") {
    // Over to the trunk, up along it into the leaves, and out between them to its seat; and the same way back
    const e = m.does === "climb" ? k : 1 - k, trunk = [tree.at[0] + Math.cos(m.side) * 0.34, tree.at[1] + Math.sin(m.side) * 0.34], low = surfaceAt(trunk), fork = low + tree.high * 0.5;
    const back = m.does === "down", inward = m.side + Math.PI;
    if (e < 0.25) { const q = ease(e / 0.25); m.at = mix(m.foot, trunk, q); m.high = surfaceAt(m.at); m.turn = back ? m.side : inward; m.tip = 0; }
    else if (e < 0.65) { const q = ease((e - 0.25) / 0.4); m.at = trunk; m.high = low + (fork - low) * q; m.turn = inward; m.tip = 1.25 * ease(Math.min(1, (e - 0.25) * 9)); }
    else { const q = ease((e - 0.65) / 0.35); m.at = mix(trunk, m.seat.at, q); m.high = fork + (m.seat.high - fork) * q; m.turn = q < 0.5 ? inward : m.seat.out; m.tip = 1.25 * (1 - q); }
    if (done) { m.up = !back; if (m.up) { settleIn(m); shake(m); } else { m.at = m.foot; m.high = surfaceAt(m.at); m.tip = 0; rest(m); } }
  } else if (m.does === "appear") {
    m.size = 0.5 + 0.5 * ease(k); m.high = m.seat.high - 1.1 * (1 - ease(k)); // comes out from between the leaves
    if (done) shake(m);
  } else if (m.does === "shake") {
    const force = Math.sin(Math.PI * k) ** 0.5;
    m.lean = [Math.sin(m.t * 19) * 0.1 * force, Math.cos(m.t * 16) * 0.05 * force];
    const up = m.seat.high - levelAt(tree.at); // it holds on and goes with the tree
    m.at = [m.seat.at[0] - up * m.lean[0], m.seat.at[1] - up * m.lean[1]]; m.high = m.seat.high + Math.abs(Math.sin(m.t * 19)) * 0.1 * force; m.turn = m.seat.out; m.tip = Math.sin(m.t * 19) * 0.12;
    if (done) { m.lean = null; settleIn(m); rest(m, 1.5, 4); }
  }
  return true;
}

// --- Birds on the ground and in the trees ---
// Small groups of common birds of Delhi that peck or perch, and fly off to another spot.
// size: of the model. count: how many together. trees: how often they choose a tree.
export const BIRDS = {
  pigeon: { size: 0.38, count: [4, 7], trees: 0.1 }, myna: { size: 0.31, count: [2, 4], trees: 0.45 }, parakeet: { size: 0.34, count: [3, 5], trees: 1 },
  crow: { size: 0.47, count: [1, 3], trees: 0.55 }, sparrow: { size: 0.22, count: [5, 7], trees: 0.4 }, egret: { size: 0.6, count: [1, 3], trees: 0 },
};
const ORDER = ["pigeon", "myna", "parakeet", "crow", "sparrow", "egret", "myna", "parakeet"];
const low = [...hedges, ...beds, ...shrubs, ...boulders].map((h) => h.at);
// Open ground that is no road or path, where nobody steps on them
const openSpot = () => {
  const { left, right, bottom, top } = edge.box;
  for (let i = 0; i < 400; i += 1) {
    const p = [between(left, right), between(bottom, top)];
    if (isOpen(p, 6.5) && !isByWay(p, 3.4) && all.every((t) => apart(t.at, p) > t.r + 1.2) && low.every((q) => apart(q, p) > 3) && lots.every((l) => !isIn(p, l))) return { at: p };
  }
  return { at: [...places.find((p) => p.id === "football-ground").at] };
};
const grounds = [], tops = [];
const groundSpots = () => { while (grounds.length < 50) grounds.push(openSpot()); return grounds; };
const treeSpots = () => { if (!tops.length) tops.push(...trees.filter((t) => isOpen(t.at, 6.5)).map((tree) => ({ at: tree.at, tree }))); return tops; };
const spotsFor = (g) => (treeSpots().length && Math.random() < BIRDS[g.kind].trees ? treeSpots() : groundSpots());
// Where each bird of a group stands at a spot
function standsAt(g, spot) {
  if (spot.tree) {
    const seats = [...seatsIn(all.indexOf(spot.tree))].sort(() => Math.random() - 0.5);
    return g.birds.map((_, i) => { const s = seats[i % seats.length]; return { at: s.at, high: s.high - 0.03, turn: s.out + between(-0.7, 0.7) }; });
  }
  return g.birds.map((b) => { const at = [spot.at[0] + b.off[0], spot.at[1] + b.off[1]]; return { at, high: surfaceAt(at), turn: (g.turn || 0) + between(-1.2, 1.2) }; });
}
export function newGroup(n) {
  const kind = ORDER[n % ORDER.length], [least, most] = BIRDS[kind].count, count = least + Math.floor(Math.random() * (most - least + 1));
  const g = { kind, does: "peck", t: 0, time: between(3, 12), turn: between(0, 6.28), birds: Array.from({ length: count }, (_, i) => {
    const w = (i * 6.28) / count + between(-0.4, 0.4), r = count === 1 ? 0 : between(0.6, 2) * (kind === "sparrow" ? 0.7 : 1);
    return { off: [Math.cos(w) * r, Math.sin(w) * r], beat: between(0, 6), lag: between(0, 0.12), tone: Math.random() };
  }) };
  g.spot = any(spotsFor(g)); g.at = g.spot.at; g.rest = standsAt(g, g.spot);
  return g;
}
const flyTo = (g, from, spot, high) => { g.birds.forEach((b) => { b.to = null; }); return Object.assign(g, { does: "fly", from, to: spot.at, next: spot, t: 0, time: Math.max(2.2, apart(from, spot.at) / 12), rise: high, turn: turnTo(from, spot.at), leaves: g.rest, lands: null }); };
export function scare(g) {
  if (g.does !== "peck") return;
  const to = [...spotsFor(g)].sort(() => Math.random() - 0.5).find((p) => apart(p.at, g.at) > 18 && apart(p.at, g.at) < 110 && isWay(g.at, p.at, 6));
  if (to) { flyTo(g, g.at, to, between(7, 12)); g.lands = standsAt(g, to); } else g.time = g.t + 5;
}
// On the ground each bird goes a few steps now and then, to where it pecks next; small ones hop
const HOPS = { sparrow: 0.07, parakeet: 0.05 };
function strolls(g, dt) {
  let isGoing = false;
  g.birds.forEach((b, i) => {
    const r = g.rest[i], size = BIRDS[g.kind].size;
    if (!b.to) {
      b.idle = (b.idle ?? between(0, 3)) - dt;
      if (b.idle > 0 || g.time - g.t < 1.5) return;
      const w = between(0, 6.28), far = between(0.3, 1.1), to = [r.at[0] + Math.cos(w) * far, r.at[1] + Math.sin(w) * far];
      if (apart(to, g.spot.at) > 3 || g.rest.some((o, n) => n !== i && apart(o.at, to) < size * 1.3)) { b.idle = 0.4; return; }
      b.to = to; b.step = 0;
    }
    isGoing = true;
    const far = apart(r.at, b.to), way = turnTo(r.at, b.to), off = Math.atan2(Math.sin(way - r.turn), Math.cos(way - r.turn));
    r.turn += Math.max(-dt * 6, Math.min(dt * 6, off));
    if (far < 0.03) { b.to = null; b.idle = between(0.8, 4.5); b.step = 0; r.hop = 0; r.high = surfaceAt(r.at); return; }
    if (Math.abs(off) > 0.5) return;
    const gone = Math.min(far, dt * size * 1.5);
    r.at = mix(r.at, b.to, gone / far); r.high = surfaceAt(r.at);
    b.step += gone / size;
    r.hop = HOPS[g.kind] ? Math.abs(Math.sin(b.step * 5)) * HOPS[g.kind] : 0;
  });
  return isGoing;
}
export function moveGroup(g, dt, { isSeen, reach }) {
  g.t += dt;
  if (g.does === "peck") {
    const isGoing = !g.spot.tree && strolls(g, dt);
    if (g.t < g.time) return isGoing || Math.sin(g.t * 0.9 + g.time) > 0; // they pause between pecks, and then the map need not be drawn
    const next = !isSeen(g.at, 0) && Math.random() < 0.4 && reach(spotsFor(g));
    if (next) { // comes down from the air where it can be seen
      const ways = Array.from({ length: 12 }, (_, i) => [next.at[0] + Math.cos(i * 0.52) * 45, next.at[1] + Math.sin(i * 0.52) * 45]);
      const clear = ways.filter((p) => isWay([(p[0] + next.at[0]) / 2, (p[1] + next.at[1]) / 2], next.at, 6)); // the higher half is above the roofs
      const from = any(clear.length ? clear : ways);
      g.rest = g.birds.map((b) => ({ at: [from[0] + b.off[0], from[1] + b.off[1]], high: levelAt(from), turn: 0 }));
      flyTo(g, from, next, 45); g.lands = standsAt(g, next); g.t = g.time * 0.3; g.fromAir = true;
    } else scare(g);
    return true;
  }
  if (g.t >= g.time * 1.12) Object.assign(g, { at: g.to, spot: g.next, rest: g.lands, does: "peck", t: 0, time: between(6, 18), fromAir: false });
  return true;
}
// Where one bird of a group is: its place, height, direction, and how its wings and head are
export function birdOf(g, b, i) {
  if (g.does === "peck") {
    const { at, high, turn } = g.rest[i], looks = Math.sin(g.t * 0.9 + g.time) > 0;
    if (g.spot.tree) return { at, high, turn: turn + (looks ? Math.sin(g.t * 0.7 + b.beat) * 0.5 : 0), tip: 0.12, flap: null };
    const down = looks && Math.sin(g.t * 1.3 + b.beat * 2) > 0 ? Math.max(0, Math.sin(g.t * 5 + b.beat)) : 0;
    if (b.to) return { at, high: high + (g.rest[i].hop || 0), turn, tip: HOPS[g.kind] ? 0.1 : Math.sin(b.step * 11) * 0.07, flap: null }; // the head goes to and fro with the steps
    return { at, high, turn, tip: -down * 0.75, flap: null };
  }
  const k = Math.min(1, Math.max(0, g.t / g.time - b.lag)), e = ease(k), wide = Math.sin(Math.PI * k) * 0.9, a = g.leaves[i], z = g.lands[i];
  if (k === 0 || k === 1) return { ...(k ? z : a), tip: 0, flap: null };
  const up = g.fromAir ? 1 - ease(k) : Math.min(ease(Math.min(1, k / 0.35)), ease(Math.min(1, (1 - k) / 0.4)));
  const turned = (to, part) => g.turn + Math.atan2(Math.sin(to - g.turn), Math.cos(to - g.turn)) * ease(part);
  const turn = k < 0.1 ? turned(a.turn, 1 - k / 0.1) : k > 0.88 ? turned(z.turn, (k - 0.88) / 0.12) : g.turn, glides = k > 0.62 && k < 0.86; // wings still on the way down
  return { at: [0, 1].map((n) => a.at[n] + (z.at[n] - a.at[n]) * e + b.off[n] * wide), high: a.high + (z.high - a.high) * e + up * g.rise,
    turn, spread: Math.min(1, k * 14, (1 - k) * 16), tip: k < 0.35 ? 0.35 * Math.min(1, k * 8) : k > 0.9 ? 0.3 * (1 - k) * 10 : k > 0.6 ? -0.2 : 0, flap: glides ? 0.18 + Math.sin(g.t * 3 + b.beat) * 0.06 : Math.sin(g.t * (g.kind === "sparrow" ? 26 : g.kind === "egret" ? 9 : 17) + b.beat) * 0.95 };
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
