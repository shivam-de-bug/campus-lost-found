// The campus's Facility Management Services (FMS): sweepers with a collection tricycle, and gardeners who water, prune, plant or mow.
// And the guards: one or two near each gate, and some on patrol. All asked for by the project owner, who also described how they work. Made up like all who move on the map: nobody real, no real duty list.
import { LIFT, stepOn, turnTo } from "./gait";
import { beds, hedges, lamps, roundBeds, seats, shrubs, trees } from "./landscape";
import { levelAt } from "./levels";
import { lots } from "./parking";
import { edge, isFar, isIn, paths, places, toEdge, widthOf } from "./places";
import { addGame, ballOf, person, players } from "./players";
import { isByWay, surfaceAt } from "./surface";

const weak = navigator.hardwareConcurrency <= 4 || navigator.deviceMemory <= 4;
const between = (a, b) => a + Math.random() * (b - a), any = (list) => list[Math.floor(Math.random() * list.length)];
const apart = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]), clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const mix = (a, b, k) => [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k], ease = (k) => k * k * (3 - 2 * k);
const shortTurn = (to, from) => Math.atan2(Math.sin(to - from), Math.cos(to - from));
// A spot seen from somebody: metres ahead, and to the left
const from = (at, turn, ahead, left) => [at[0] + Math.cos(turn) * ahead - Math.sin(turn) * left, at[1] + Math.sin(turn) * ahead + Math.cos(turn) * left];

const walls = places.filter((p) => p.kind === "building").flatMap((p) => [p.ring, p.wing].filter(Boolean)), roads = paths.filter((p) => !p.outside && !p.door && !p.stairs);
const isClear = (p) => isIn(p, edge.ring) && toEdge(p, edge.ring) > 0.9 && !walls.some((w) => !isFar(p, w, 1) && (isIn(p, w) || toEdge(p, w) < 1));
// Whether somebody can walk there straight on: around no building, and up no wall or steep bank
function isOpen(a, b) {
  const n = Math.ceil(apart(a, b));
  for (let i = 1, was = levelAt(a); i <= n; i += 1) {
    const p = mix(a, b, i / n), high = levelAt(p);
    if (Math.abs(high - was) > 0.45 || !isClear(p)) return false;
    was = high;
  }
  return true;
}

// `litter`: leaves that lie or fly about. `saplings`: what has just been planted.
export const litter = [], saplings = [];
const leaf = () => { const l = { at: [0, 0], high: 0, turn: between(0, 6.28), tip: between(-0.25, 0.25), r: 0, tint: Math.random() }; litter.push(l); return l; };

/* A worker. `work`: how far they kneel, how far the left and the right arm are lifted, and how close together the hands are.
   `pitch` and `yaw`: how the tool is turned; 0 hangs down from the hand, and half a turn points up. */
const team = [];
function worker(at, gear) {
  const p = person(at, 0, { look: `staff ${team.length % 2}`, gear, works: true, work: [0, 0, 0, 0], pitch: 0, yaw: 0 });
  team.push(p);
  return p;
}
function pose(p, dt, work, pitch, yaw = 0) {
  const k = 1 - Math.exp(-dt * 7);
  work.forEach((v, i) => { p.work[i] += (v - p.work[i]) * k; });
  p.pitch += (pitch - p.pitch) * k; p.yaw += (yaw - p.yaw) * k;
}
const face = (p, turn, dt) => Math.abs(turnTo(p, turn, dt, 2.6));
// Turns to a spot first, and then walks there; true once it is there
function go(p, to, dt, top) {
  const far = apart(p.at, to);
  let want = 0;
  if (far > 0.06) want = Math.min(top, far * 1.8 + 0.08) * clamp((Math.cos(Math.min(1.5, face(p, Math.atan2(to[1] - p.at[1], to[0] - p.at[0]), dt))) - 0.75) * 5); // sets off while the turn is ending
  p.speed += clamp(want - p.speed, -dt * 3.5, dt * 1.3);
  const gone = Math.min(far, p.speed * dt);
  if (far > 0.001) p.at = mix(p.at, to, gone / far);
  stand(p, dt, gone);
  return far <= 0.06;
}
function stand(p, dt, gone = 0) {
  if (!gone) p.speed = 0;
  stepOn(p, gone + Math.abs(p.spin || 0) * dt * 0.14, dt, p.tall * 1.05); // small steps when turning on the spot
  p.high += (surfaceAt(p.at) - p.high) * (1 - Math.exp(-dt * 10));
}
// The first spot away from the others, so that they are spread over the campus
function farthest(list, atOf) {
  let best = null, most = -1;
  for (const o of list) { const far = Math.min(...team.map((p) => apart(p.at, atOf(o))), 400); if (far > most) { most = far; best = o; } }
  return best;
}

/* Sweepers. They walk on with the broom upright in the right hand and pull a tricycle along with the left. Where leaves lie they stop,
   stand still, sweep them together, and put them into the tricycle. */
const LEAVES = weak ? 9 : 15, STOP = 9, BROOM = { up: Math.PI - 0.1, down: 0.55 };
const RIDE = { back: -0.18, left: 0.62 }; // where the tricycle is, seen from who pulls it
function roundOf({ w, a, b }) { // along one side of the way and back on the other, always on the left
  const long = apart(a, b), turn = Math.atan2(b[1] - a[1], b[0] - a[0]), side = Math.max(0.05, widthOf(w) / 2 - 1.15), count = Math.max(2, Math.min(5, Math.floor((long - 5) / STOP) + 1));
  const along = Array.from({ length: count }, (_, i) => 2.5 + ((long - 5) * i) / (count - 1));
  return [...along.map((u) => from(a, turn, u, side)), ...along.reverse().map((u) => from(a, turn, u, -side))];
}
function sweeper(list) {
  const rounds = Array.from({ length: 40 }, () => roundOf(any(list))).filter((r) => r.every((p, i) => isOpen(p, r[(i + 1) % r.length])));
  const round = farthest(rounds, (r) => r[0]);
  if (!round) return;
  const p = worker(round[0], "broom"), trike = { kind: "trike", plays: true, works: true, at: p.at, turn: 0, speed: 0, rests: 0, size: 1, tint: 0, rolled: 0 };
  players.push(trike);
  const wayOf = (i) => { const a = round[i], b = round[(i + 1) % round.length]; return Math.atan2(b[1] - a[1], b[0] - a[0]); };
  const pull = (dt) => { trike.turn += shortTurn(p.turn, trike.turn) * (1 - Math.exp(-dt * 8)); trike.at = from(p.at, trike.turn, RIDE.back, RIDE.left); trike.rolled += p.speed * dt; };
  const leaves = Array.from({ length: LEAVES }, leaf);
  let n = 0, state = "sweep", t = 0, heap = null;
  const scatter = () => { // the leaves of the next stop have fallen before anybody comes
    const turn = wayOf((n || round.length) - 1);
    heap = from(round[n], turn, 1.15, 0.1);
    for (const l of leaves) { l.lies = from(round[n], turn, between(0.75, 1.9), between(-0.95, 0.8)); l.at = l.lies; l.to = [heap[0] + between(-0.2, 0.2), heap[1] + between(-0.2, 0.2)]; l.size = between(0.085, 0.125); l.fell = between(0, 2.5); }
  };
  p.turn = wayOf(round.length - 1); trike.turn = p.turn; pull(0); scatter();
  const next = (name) => { state = name; t = 0; };
  addGame((dt) => {
    t += dt;
    if (state === "walk") {
      if (go(p, round[n], dt, 0.95)) next("sweep");
      pull(dt);
      pose(p, dt, [0, 0.28, 0.1, 0], BROOM.up);
      for (const l of leaves) { const k = clamp((t - l.fell) / 2); l.r = l.size * clamp(k * 5); l.at = l.lies; l.high = surfaceAt(l.at) + 0.02 + (1 - k) * 2.6; if (k < 1) l.turn += dt * 2; }
      return;
    }
    stand(p, dt);
    if (state === "sweep") { // stroke by stroke: to the heap over the ground, and back a little above it
      const long = 1.5 + LEAVES * 0.5, stroke = (t * 0.85) % 1, pulls = stroke < 0.6, k = pulls ? ease(stroke / 0.6) : 1 - ease((stroke - 0.6) / 0.4), slow = Math.floor(t * 0.85) % 4 < 2 ? 1 : -1;
      face(p, wayOf((n || round.length) - 1) + Math.sin(t * 0.5) * 0.12, dt);
      if (t < 0.7) pose(p, dt, [0, 0.2, 0.2, 1], BROOM.down);
      else pose(p, dt, [0.08, 0.2, 0.2, 1], BROOM.down + (pulls ? 0 : 0.16), slow * (0.55 - k * 0.75));
      leaves.forEach((l, i) => { const m = ease(clamp((t - 1 - i * 0.5) / 0.7)); l.r = l.size; l.at = mix(l.lies, l.to, m); l.high = surfaceAt(l.at) + 0.02 + m * (i % 4) * 0.025 + Math.sin(m * Math.PI) * 0.06; });
      if (t > long) next("load");
    } else if (state === "load") { // bends down for the heap, and puts it into the box
      const box = from(trike.at, trike.turn, -0.55, 0), down = t < 1.1, turned = Math.atan2(box[1] - p.at[1], box[0] - p.at[0]);
      face(p, down ? Math.atan2(heap[1] - p.at[1], heap[0] - p.at[0]) : turned, dt);
      pose(p, dt, down ? [0.62, 0.22, 0.05, 0] : [0, 0.42, 0.1, 0], down ? BROOM.up - 0.5 : BROOM.up);
      leaves.forEach((l, i) => { const k = clamp((t - 1 - (i / LEAVES) * 0.5) / 0.9), high = surfaceAt(l.to); l.at = mix(l.to, box, ease(k)); l.high = high + 0.05 + k * 0.75 + Math.sin(k * Math.PI) * 0.55; l.r = l.size * clamp((1 - k) * 8); });
      if (t > 2.9) { n = (n + 1) % round.length; next("turn"); }
    } else { // takes the tricycle again
      pose(p, dt, [0, 0.28, 0.1, 0], BROOM.up);
      if (face(p, trike.turn, dt) < 0.06) { scatter(); next("walk"); }
    }
  });
}

/* Gardeners. Each has one job. */
// Goes from plant to plant. `away`: how far from its middle; `work(p, dt, t, plant)`: what is done there, `t` seconds after the arrival, 0 on the way.
function gardener(list, gear, away, work) {
  const spotOf = (o, at) => { const a = at ? Math.atan2(at[1] - o.at[1], at[0] - o.at[0]) : Math.random() * 6.28; return from(o.at, a, away, 0); };
  const first = farthest(Array.from({ length: 40 }, () => { const o = any(list); return { o, at: spotOf(o) }; }).filter((s) => isClear(s.at) && !isByWay(s.at, 0.3)), (s) => s.at);
  if (!first) return;
  const near = list.filter((o) => apart(o.at, first.at) < 45), p = worker(first.at, gear);
  let plant = first.o, to = first.at, t = 0, long = between(6, 11), asks = 0;
  addGame((dt) => {
    const isThere = go(p, to, dt, 1.2);
    if (isThere) face(p, Math.atan2(plant.at[1] - p.at[1], plant.at[0] - p.at[0]), dt);
    t = isThere ? t + dt : 0;
    work(p, dt, isThere && t < long ? t : 0, plant);
    if (t < long || (asks -= dt) > 0) return;
    asks = 0.3; // looks for the next one only now and then, and at a few plants each time
    for (let n = 0; n < 12; n += 1) {
      const o = any(near), far = apart(o.at, p.at), spot = spotOf(o, p.at);
      if (o === plant || far > 30 || far < 2 || isByWay(spot, 0.3) || !isOpen(p.at, spot)) continue;
      plant = o; to = spot; t = 0; long = between(6, 12); break;
    }
  });
}
// Water from a can, in a small bow onto the foot of the plant
function water() {
  const drops = Array.from({ length: 7 }, () => ballOf(0, 1.1));
  return (p, dt, t, plant) => {
    pose(p, dt, [0, 0, t ? 0.34 : 0, 0], t > 0.6 ? -0.45 : 0);
    const at = from(p.at, p.turn, 0.9, -0.24), way = Math.atan2(plant.at[1] - at[1], plant.at[0] - at[0]);
    drops.forEach((d, i) => { const k = (t * 1.9 + i / 7) % 1; d.r = t > 1 ? 0.03 : 0; d.at = from(at, way + (i - 3) * 0.1, k * 0.5, 0); d.high = p.high + 0.85 * (1 - k * k) + 0.03; });
  };
}
// Shears in both hands; what is cut off falls down
function prune() {
  const bits = Array.from({ length: weak ? 3 : 6 }, () => Object.assign(leaf(), { tint: 0.99, t: 1 }));
  return (p, dt, t, plant) => {
    const way = Math.atan2(plant.at[1] - p.at[1], plant.at[0] - p.at[0]);
    pose(p, dt, t ? [0, 0.42 + Math.sin(t * 6) * 0.03, 0.42 - Math.sin(t * 6) * 0.03, 1] : [0, 0, 0, 0], t ? 1.35 + Math.sin(t * 0.7) * 0.15 : 0.1, t ? Math.sin(t * 0.5) * 0.3 : 0);
    bits.forEach((b, i) => {
      b.t += dt / 1.1;
      if (b.t > 1 + i * 0.25 && t > 0.8) { b.t = 0; b.at = from(p.at, way, between(0.7, 1), between(-0.35, 0.35)); b.high0 = p.high + 1.1; b.size = between(0.06, 0.09); }
      b.r = b.t < 1.2 ? b.size || 0 : 0; b.turn += dt * 3 * (b.t < 1); b.high = p.high + 0.03 + ((b.high0 || p.high) - p.high) * (1 - Math.min(1, b.t) ** 2);
    });
  };
}

// Open grass in the parks and between the roads, clear of everything that stands there
const plants = [...trees.map((o) => ({ at: o.at, r: 0.8 })), ...[...hedges, ...beds].map((o) => ({ at: o.at, r: 1.15 })), ...roundBeds.map((o) => ({ at: o.at, r: (o.r || 1.8) + 0.4 })), ...shrubs.map((o) => ({ at: o.at, r: 1 })), ...lamps.map((o) => ({ at: o.at, r: 0.5 })), ...seats.map((o) => ({ at: o.at, r: 1.4 }))];
const courts = places.filter((p) => p.ring && p.kind !== "garden").map((p) => p.ring), parks = places.filter((p) => p.ring && p.kind === "garden");
const isLawn = (p, close) => isClear(p) && !isByWay(p, 0.7) && !courts.some((r) => !isFar(p, r, 1) && (isIn(p, r) || toEdge(p, r) < 1)) && !lots.some((l) => isIn(p, l) || toEdge(p, l) < 1) && !close.some((o) => apart(o.at, p) < o.r);
// A piece of lawn, `long` by `wide` metres: its corner and the way it lies
function lawns(long, wide, count) {
  const found = [];
  for (let n = 0; n < 260 && found.length < count; n += 1) {
    const { box: b, ring } = any(parks), at = [between(b.left, b.right), between(b.bottom, b.top)], turn = between(0, 6.28);
    if (!isIn(at, ring)) continue;
    const middle = from(at, turn, long / 2, wide / 2), close = plants.filter((o) => apart(o.at, middle) < long / 2 + wide / 2 + 2);
    let isGood = true;
    for (let u = 0; u <= long && isGood; u += 1) for (let v = 0; v <= wide && isGood; v += 1) isGood = isLawn(from(at, turn, u, v), close);
    if (isGood && Math.abs(levelAt(at) - levelAt(from(at, turn, long, wide))) < 0.6) found.push({ at, turn });
  }
  return found;
}
// Kneels down, digs, sets a young plant, and goes on to the next place of the row
function planter() {
  const ROW = 6, STEP = 0.8, piece = farthest(lawns(ROW * STEP, 1, 6), (l) => l.at);
  if (!piece) return;
  const spot = (i) => from(piece.at, piece.turn, i * STEP, 0), p = worker(spot(0), "trowel"), row = Array.from({ length: ROW }, (_, i) => { const s = { at: from(piece.at, piece.turn, i * STEP, 0.55), size: 0, tint: Math.random() }; s.high = surfaceAt(s.at); saplings.push(s); return s; });
  let n = 0, t = 0, by = 1;
  addGame((dt) => {
    if (!go(p, spot(n), dt, 0.9)) { t = 0; pose(p, dt, [0, 0, 0, 0], 0.2); return; }
    t += dt;
    face(p, piece.turn + Math.PI / 2, dt);
    const own = row[n], digs = t > 1 && t < 5;
    pose(p, dt, t < 7.5 ? [1.2, 0.14, 0.14 + (digs ? Math.sin(t * 5) * 0.06 : 0), 0.5] : [0, 0, 0, 0], t < 7.5 ? 0.6 + (digs ? Math.sin(t * 5) * 0.35 : 0) : 0.2);
    if (own.size > 0 && t < 2) own.size = Math.max(0, own.size - dt); // it has grown up and goes to a flower bed
    if (t > 4.8) own.size = Math.min(1, own.size + dt * 0.9);
    if (t > 8.2) { if (n + by < 0 || n + by >= ROW) by = -by; n += by; t = 0; }
  });
}
// Pushes a lawn mower up and down, one strip beside the other
function mower() {
  const LONG = 9, WIDE = 4, STRIP = 0.55, piece = farthest([...lawns(LONG + 1.2, WIDE, 5), ...lawns(6, 2.5, 3).map((l) => ({ ...l, isSmall: true }))], (l) => l.at);
  if (!piece) return;
  const long = piece.isSmall ? 4.8 : LONG, strips = Math.floor((piece.isSmall ? 2.5 : WIDE) / STRIP), spot = (i, isFar) => from(piece.at, piece.turn, isFar ? long : 0, i * STRIP);
  const p = worker(spot(0, false), "mower");
  p.turn = piece.turn;
  let n = 0, by = 1, isFar2 = true, side = false;
  addGame((dt) => {
    pose(p, dt, [0, MOWER_LIFT, MOWER_LIFT, 0.15], 0);
    if (!go(p, spot(n, isFar2), dt, 0.85)) return;
    if (!side) { if (n + by < 0 || n + by > strips) by = -by; n += by; side = true; } else { isFar2 = !isFar2; side = false; }
  });
}
const MOWER_LIFT = 0.55 / LIFT; // as high as its handle

const pieces = roads.flatMap((w) => w.line.slice(1).map((b, i) => ({ w, a: w.line[i], b })).filter(({ a, b }) => apart(a, b) > 14));
const onRoad = pieces.filter(({ w }) => w.kind === "road"), onPath = pieces.filter(({ w }) => w.kind !== "road");
for (let i = 0; i < (weak ? 2 : 4); i += 1) sweeper(i % 2 && onPath.length ? onPath : onRoad);
const large = trees.filter((t) => t.r > 1.6), green = [...beds, ...roundBeds, ...shrubs];
for (let i = 0; i < (weak ? 1 : 3); i += 1) gardener(i % 2 ? large : green, "can", 1.5, water());
for (let i = 0; i < (weak ? 1 : 3); i += 1) gardener(hedges, "shears", 1.2, prune());
for (let i = 0; i < (weak ? 1 : 2); i += 1) { planter(); mower(); }

/* Guards. Those at a gate stand beside the road and look at who comes, and now and then around. */
const GUARD = { look: "staff 2", works: true, pitch: 0, yaw: 0 };
function gateGuards({ at }, count) {
  const own = [];
  for (let far = 3.5; far < 13 && own.length < count; far += 0.75) for (let a = 0; a < 6.28 && own.length < count; a += 0.35) {
    const p = from(at, a, far, 0);
    if (isClear(p) && !isByWay(p, 0.5) && !plants.some((o) => apart(o.at, p) < o.r + 0.3) && own.every((o) => apart(o, p) > 4)) own.push(p);
  }
  own.forEach((p, i) => {
    const out = Math.atan2(at[1] - p[1], at[0] - p[0]), m = person(p, 0, { ...GUARD, work: [0, 0, 0, 0], turn: out });
    let t = between(0, 8), to = out;
    team.push(m);
    addGame((dt) => { t -= dt; if (t < 0) { t = between(4, 11); to = out + (Math.random() < 0.55 ? 0 : between(-1.3, 1.3)); } face(m, to, dt * 0.6); stand(m, dt); pose(m, dt, i % 2 ? [0, 0.1, 0.1, 1] : [0, 0, 0, 0.2], 0); });
  });
}
// Those on patrol walk a long way up and down, and stop at times to look around
function patrol(list) {
  const round = farthest(Array.from({ length: 30 }, () => roundOf(any(list))).filter((r) => r.every((p, i) => isOpen(p, r[(i + 1) % r.length]))), (r) => r[0]);
  if (!round) return;
  const m = person(round[0], 0, { ...GUARD, work: [0, 0, 0, 0] });
  let n = 1, wait = 0, to = 0;
  team.push(m);
  addGame((dt) => {
    pose(m, dt, [0, 0, 0, 0], 0);
    if (wait > 0) { wait -= dt; face(m, to + Math.sin(wait * 0.9) * 0.9, dt * 0.6); stand(m, dt); return; }
    if (!go(m, round[n], dt, 1.15)) return;
    to = m.turn; n = (n + 1) % round.length;
    if (Math.random() < 0.3) wait = between(3, 7);
  });
}
for (const gate of places.filter((p) => p.kind === "gate")) gateGuards(gate, !weak && ["north-gate", "gate-1"].includes(gate.id) ? 2 : 1);
const long = pieces.filter(({ a, b }) => apart(a, b) > 32);
for (let i = 0; i < (weak ? 1 : 3); i += 1) patrol(long.length ? long : pieces);
