// The game on the 3D map: somebody walks or rides about the campus and finds its places. Errands are
// only for those who ask for one.
// Everything in it is made up: no real item, report or person. `live.js` is for the others who play.
import { kioskPosts } from "./kiosks";
import { farFrom, placeNear } from "./here";
import { stepOn } from "./gait";
import { boulders, lamps, masts, trees } from "./landscape";
import { bankBarriers } from "./banks";
import { baseOf, levelAt } from "./levels";
import { chargers, lots, takenBays } from "./parking";
import { edge, heightOf, isIn, paths, placeById, places, toEdge, widthOf } from "./places";
import { barriers } from "./sports";
import { surfaceAt } from "./surface";
import { awayFromMover, crowd, player } from "./traffic";
import { entryWalls, hostelEntry, rackFoot } from "./yards";

// speed: metres a second. wide: half of what it needs to pass. climb: the highest step it takes. nose: from its middle to the circles at its front and back.
export const RIDES = {
  foot: { name: "On foot", speed: 5, pull: 11, turn: 9, wide: 0.45, climb: 0.95, zoom: 21 },
  cycle: { name: "Cycle", speed: 9, pull: 9, turn: 6, wide: 0.5, nose: 0.6, climb: 0.3, zoom: 18 },
  motorbike: { name: "Motorbike", speed: 13, pull: 11, turn: 5, wide: 0.55, nose: 0.75, climb: 0.3, zoom: 15.5 },
  auto: { name: "Auto", speed: 11, pull: 8, turn: 4, wide: 0.8, nose: 0.95, climb: 0.3, zoom: 15 },
  car: { name: "Car", speed: 15, pull: 9, turn: 3.6, wide: 1, nose: 1.35, climb: 0.3, zoom: 14 },
};
export const SIZE = { foot: 1.3, other: 1.15 }; // a little larger than life, so that the player is easy to see
export const TILT = 0.84; // the camera looks down steeply, so that buildings hide little
// From where one looks: from above, from behind, or through the own eyes
export const LOOKS = { top: "From above", behind: "From behind", eyes: "Through your eyes" };
const LOOKED = "campus-look", savedLook = () => { try { const own = localStorage.getItem(LOOKED); return LOOKS[own] ? own : "top"; } catch { return "top"; } };
export const LOST = { bottle: "water bottle", bag: "school bag", umbrella: "umbrella", helmet: "helmet" };
const SAVED = "campus-explored";
export const ACT = 1.15; // seconds to put something in the bag or to hand it over

const any = (list) => list[Math.floor(Math.random() * list.length)];
const apart = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const clamp = (v, low, high) => Math.min(high, Math.max(low, v));
const shortTurn = (to, from) => Math.atan2(Math.sin(to - from), Math.cos(to - from));

/* What is in the way */
const withBox = (ring) => ({ ring, box: [Math.min(...ring.map((p) => p[0])), Math.max(...ring.map((p) => p[0])), Math.min(...ring.map((p) => p[1])), Math.max(...ring.map((p) => p[1]))] });
const walls = places.filter((p) => p.kind === "building").flatMap((p) => [p.ring, p.wing].filter(Boolean)).concat(barriers, bankBarriers, entryWalls, rackFoot ? [rackFoot] : []).map(withBox);
const posts = [...kioskPosts, ...trees.map((t) => ({ at: t.at, r: 0.3 })), ...chargers.map((c) => ({ at: c.at, r: 0.35 })), ...takenBays().map((b) => ({ at: b.at, r: b.kind === "car" ? 1.3 : 0.6 })),
  ...lamps.map((l) => ({ at: l.at, r: 0.15 })), ...masts.map((m) => ({ at: m.at, r: 0.25 })), ...boulders.filter((b) => b.r > 0.6).map((b) => ({ at: b.at, r: b.r * 0.75 })),
  ...(hostelEntry ? [{ at: hostelEntry.at(hostelEntry.long - 0.9, 1.5), r: 0.45 }] : [])]; // the guard at their desk
// Looked up by the piece of ground they stand on, as there are many
const PLOT = 4, MOST = 1.5, plots = new Map(), NONE = [];
for (const o of posts) for (let x = Math.floor((o.at[0] - o.r - MOST) / PLOT); x <= (o.at[0] + o.r + MOST) / PLOT; x += 1) for (let y = Math.floor((o.at[1] - o.r - MOST) / PLOT); y <= (o.at[1] + o.r + MOST) / PLOT; y += 1) {
  const key = x * 4096 + y;
  if (plots.has(key)) plots.get(key).push(o); else plots.set(key, [o]);
}
const postsBy = (p) => plots.get(Math.floor(p[0] / PLOT) * 4096 + Math.floor(p[1] / PLOT)) || NONE;
const solid = places.filter((p) => p.kind === "building").flatMap((p) => [p.ring, p.wing].filter(Boolean).map((ring) => ({ ...withBox(ring), top: baseOf(p) + heightOf(p) })));
export const isHidden = (p, high) => solid.some((w) => high < w.top + 0.3 && isClose(w, p, 0) && isIn(p, w.ring)); // inside a building
const isClose = ({ box }, p, r) => p[0] > box[0] - r && p[0] < box[1] + r && p[1] > box[2] - r && p[1] < box[3] + r;
function onLine(p, a, b) {
  const x = b[0] - a[0], y = b[1] - a[1], k = clamp(((p[0] - a[0]) * x + (p[1] - a[1]) * y) / (x * x + y * y || 1), 0, 1);
  return [a[0] + x * k, a[1] + y * k];
}
function onRing(p, ring) {
  let best = null, far = Infinity;
  ring.forEach((a, i) => { const q = onLine(p, a, ring[(i + 1) % ring.length]), d = apart(p, q); if (d < far) { far = d; best = q; } });
  return { at: best, far };
}
const EDGE = 0.5; // the wall itself
export const isFree = (p, r) => isIn(p, edge.ring) && onRing(p, edge.ring).far >= r + EDGE
  && !walls.some((w) => isClose(w, p, r) && (isIn(p, w.ring) || onRing(p, w.ring).far < r)) && !postsBy(p).some((o) => apart(o.at, p) < o.r + r);
// Out of a wall or trunk that it would touch, so that one slides along
function pushOut(p, r) {
  let q = p;
  const from = (at, far, by, isInside) => { const k = (isInside ? -1 : 1) * (by / (far || 1)); return [at[0] + (q[0] - at[0]) * k, at[1] + (q[1] - at[1]) * k]; };
  for (let n = 0; n < 3; n += 1) {
    const was = q;
    for (const w of walls) if (isClose(w, q, r)) { const near = onRing(q, w.ring), isInside = isIn(q, w.ring); if (isInside || near.far < r) q = from(near.at, near.far, r + 0.01, isInside); }
    for (const o of postsBy(q)) { const d = apart(o.at, q); if (d < o.r + r) q = from(o.at, d, o.r + r + 0.01); }
    const rim = onRing(q, edge.ring), isOut = !isIn(q, edge.ring);
    if (isOut || rim.far < r + EDGE) q = from(rim.at, rim.far, r + EDGE + 0.01, isOut);
    if (q === was) break; // it touches nothing
  }
  return q;
}
// The same for the front and the back of a vehicle, which carry the rest along
function pushAll(p, turn, { wide, nose }) {
  let q = pushOut(p, wide);
  for (const s of nose ? [1, -1] : []) { const end = [q[0] + Math.cos(turn) * nose * s, q[1] + Math.sin(turn) * nose * s], to = pushOut(end, wide); if (to !== end) q = [q[0] + to[0] - end[0], q[1] + to[1] - end[1]]; }
  return q;
}
// Is there room for the whole vehicle, front and back?
const along = (p, turn, far) => [p[0] + Math.cos(turn) * far, p[1] + Math.sin(turn) * far];
const fits = (p, turn, { wide, nose }) => [0, nose, -nose].every((far) => isFree(along(p, turn, far), wide - 0.05));
// Who of those that move about is touched, and where one has to go so that it is not
function meetCrowd(p, turn, { wide, nose }) {
  let at = p, hit = null;
  for (const m of crowd.list) {
    if (Math.abs(m.at[0] - p[0]) > 6 || Math.abs(m.at[1] - p[1]) > 6) continue;
    for (const s of nose ? [0, 1, -1] : [0]) {
      const c = Math.cos(turn) * (nose || 0) * s, d = Math.sin(turn) * (nose || 0) * s, end = [at[0] + c, at[1] + d], to = awayFromMover(m, end, wide);
      if (to) { at = [to[0] - c, to[1] - d]; if (!hit || !m.mate) hit = m; }
    }
  }
  return { at, hit };
}
export function freeNear(at, r) {
  for (let far = 0; far < 40; far += 0.5) for (let k = 0; k < 12; k += 1) {
    const p = [at[0] + far * Math.cos((k * Math.PI) / 6), at[1] + far * Math.sin((k * Math.PI) / 6)];
    if (isFree(p, r)) return p;
  }
  return at;
}
const isOpenWay = (a, b) => { const n = Math.ceil(apart(a, b)); return !Array.from({ length: n }, (_, i) => [a[0] + ((b[0] - a[0]) * (i + 1)) / n, a[1] + ((b[1] - a[1]) * (i + 1)) / n]).some((p) => walls.some((w) => isClose(w, p, 0.4) && (isIn(p, w.ring) || onRing(p, w.ring).far < 0.4)) || postsBy(p).some((o) => apart(o.at, p) < o.r + 0.3)); };
const inside = paths.filter((p) => !p.outside), pathBoxes = inside.map((p) => withBox(p.line));
const pathAt = (p) => inside.find((path, n) => isClose(pathBoxes[n], p, widthOf(path) / 2 + 0.3) && path.line.slice(1).some((b, i) => apart(p, onLine(p, path.line[i], b)) < widthOf(path) / 2 + 0.3));

// Where a vehicle may go: on the roads and parkings, and a cycle also on the footpaths. Parks and lawns are for walking.
const SHOULDER = 0.9; // metres beside a road that still count
const mayDrive = (p, ride) => inside.some((path, n) => (ride === "cycle" || path.kind === "road") && isClose(pathBoxes[n], p, widthOf(path) / 2 + SHOULDER) && toEdge(p, path.line) < widthOf(path) / 2 + SHOULDER) || lots.some((l) => isIn(p, l) || toEdge(p, l) < SHOULDER);

/* The way to a target over open ground, on a grid: from every cell the next one towards it. Roads and paths are preferred. */
const CELL = 2, { left: WEST, right: EAST, bottom: SOUTH, top: NORTH } = edge.box;
const COLS = Math.ceil((EAST - WEST) / CELL), ROWS = Math.ceil((NORTH - SOUTH) / CELL);
const centre = (c) => [WEST + ((c % COLS) + 0.5) * CELL, SOUTH + (Math.floor(c / COLS) + 0.5) * CELL];
const cellAt = (p) => Math.floor((p[1] - SOUTH) / CELL) * COLS + Math.floor((p[0] - WEST) / CELL);
const costs = new Float32Array(COLS * ROWS), stepped = ["amphitheatre", "iiitd-sign"].map((id) => placeById.get(id).ring); // costs: 0 where nobody gets through
let read = 0; // cells looked at so far: a few milliseconds of every picture, so that the map does not stand still
function readGround(end) {
  for (; read < costs.length && performance.now() < end; read += 1) {
    const p = centre(read);
    costs[read] = !isFree(p, 1.15) || stepped.some((r) => isIn(p, r)) ? 0 : mayDrive(p) ? 1 : pathAt(p) ? 1.3 : 3; // the arrow leads along the roads wherever there is one
  }
  return read === costs.length;
}
const AROUND = [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]];
// Done in pieces: every `yield` is a moment to stop
function* waysTo(isGoal) {
  const far = new Float32Array(costs.length).fill(Infinity), next = new Int32Array(costs.length).fill(-1), rows = []; // cells to look at, by their distance
  const add = (c, d) => { far[c] = d; (rows[Math.floor(d)] ??= []).push(c); };
  for (let c = 0; c < costs.length; c += 1) {
    if (c % 400 === 0) yield;
    if (costs[c] && isGoal(centre(c))) { add(c, 0); next[c] = c; }
  }
  let done = 0;
  for (let d = 0; d < rows.length; d += 1) for (let n = 0; n < (rows[d]?.length || 0); n += 1) {
    if ((done += 1) % 200 === 0) yield;
    const c = rows[d][n], x = c % COLS;
    if (Math.floor(far[c]) !== d) continue;
    for (const [i, j] of AROUND) {
      const o = c + i + j * COLS;
      if (x + i < 0 || x + i >= COLS || !costs[o] || (i && j && (!costs[c + i] || !costs[c + j * COLS]))) continue;
      const long = far[c] + CELL * (i && j ? 1.414 : 1) * costs[o];
      if (long < far[o] - 0.01) { next[o] = c; add(o, long); }
    }
  }
  return { far, next };
}
// The point that the arrow shows, and the metres to go
function lead(at, { far, next }) {
  const own = cellAt(at), near = [];
  for (let j = -8; j <= 8; j += 1) for (let i = -8; i <= 8; i += 1) { const c = own + i + j * COLS; if (far[c] < Infinity) near.push([far[c] + 2 * apart(centre(c), at), c]); }
  near.sort((a, b) => a[0] - b[0]);
  let c = (near.find(([, o]) => isOpenWay(at, centre(o))) || near[0])?.[1];
  if (c === undefined) return { aim: null, metres: 0 };
  let metres = apart(at, centre(c)), aim = centre(c), isOpen = true;
  while (next[c] !== c) {
    metres += apart(centre(c), centre(next[c])); c = next[c];
    if (isOpen && metres < 12 && isOpenWay(at, centre(c))) aim = centre(c); else isOpen = false;
  }
  return { aim, metres };
}

/* Errands: a lost thing goes to the nearest collection point, a parcel from a gate to a building */
const desks = places.filter((p) => p.collection), gates = places.filter((p) => p.kind === "gate");
const nearestDesk = (at) => desks.reduce((best, p) => (farFrom(at, p) < farFrom(at, best) ? p : best));
function spotFor(from) {
  for (let n = 0; n < 200; n += 1) {
    const path = any(inside), i = Math.floor(Math.random() * (path.line.length - 1)), [a, b] = [path.line[i], path.line[i + 1]], k = Math.random(), at = [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k], far = apart(at, from);
    if (far > 50 && far < 220 && isFree(at, 1.3)) return at;
  }
  return freeNear(placeById.get("student-centre").at, 1.3);
}
export function newErrand(from, last) {
  if (last?.kind === "lost") {
    const gate = any(gates.filter((g) => farFrom(from, g) > 30)), to = any(desks.filter((p) => farFrom(gate.at, p) > 60));
    return { kind: "parcel", thing: "parcel", has: false, at: freeNear(gate.at, 1.3), from: gate.name, to: to.id, title: `Parcel for ${to.name}`, text: `Pick it up at ${gate.name}` };
  }
  const thing = any(Object.keys(LOST).filter((t) => t !== last?.thing && t !== last?.before)), at = spotFor(from);
  return { kind: "lost", thing, has: false, at, title: `Somebody lost ${/^[aeiou]/.test(LOST[thing]) ? "an" : "a"} ${LOST[thing]}`, text: `It lies near ${placeNear(at).name}` };
}
const taken = (errand, at) => {
  const to = errand.to || nearestDesk(at).id, { name } = placeById.get(to);
  return { ...errand, has: true, to, text: errand.kind === "lost" ? `Hand it in at the nearest collection point: ${name}` : `Bring it to ${name}` };
};
const isThere = (errand, at) => (errand.has ? farFrom(at, placeById.get(errand.to)) < 5 : apart(at, errand.at) < 3);

const load = () => {
  try {
    const { places: ids, errands } = JSON.parse(localStorage.getItem(SAVED)) || {};
    return { found: Array.isArray(ids) ? ids.filter((id) => placeById.has(id)) : [], errands: Number(errands) || 0 };
  } catch { return { found: [], errands: 0 }; }
};
const save = ({ found, errands }) => { try { localStorage.setItem(SAVED, JSON.stringify({ places: found, errands })); } catch { /* then it lasts for this visit */ } };

// Which music fits. Every track plays for a while, so that it does not change all the time.
const NEAR = 65, LEAVES = 90, HOLDS = 14, PROUD = 24; // metres, metres, seconds, seconds
function moodOf(mood, { errand }, me) {
  if (!me.step) return "menu"; // nobody has moved yet
  if (!errand) return "explore";
  if (errand.kind !== "lost" || errand.has) return "roam"; // on the way to a known place
  return apart(me.at, errand.at) < (mood === "search" ? LEAVES : NEAR) ? "search" : "explore";
}

export function newGame() {
  const gate = placeById.get("gate-1").at, at = freeNear([gate[0] + (Math.random() - 0.5) * 7, gate[1] + (Math.random() - 0.5) * 7], 1.3), me = { at, turn: 0, speed: 0, step: 0, high: surfaceAt(at), tip: 0, lean: 0, phase: 0, gait: 0, nod: 0, jolt: 0, wheel: 0, aside: 0, act: null };
  const listeners = new Set();
  let push = [0, 0], gaze = [0, 0], last = null, floorAt = null, looked = 0, to = null, field = null, work = null;
  let view = { ride: "foot", errand: null, metres: null, note: null, isOff: false, mood: "menu", look: savedLook(), ...load() };
  let hear = null, held = 0, bumped = 0, honked = 0, stuck = 0, off = 0, isTight = false; // seconds that the music still stays as it is, and since the last bump
  const set = (more) => { view = { ...view, ...more }; listeners.forEach((f) => f()); };
  const say = (title, text) => ({ note: { key: (view.note?.key || 0) + 1, title, text } });
  const game = {
    me, look: { yaw: 0, pitch: 0.24, more: 0, idle: 9 }, // the view from the street: which way, how far down, what is still to turn, and the seconds since it was dragged
    cam: { at: [...at], high: me.high, turn: -0.6, tilt: TILT, zoom: RIDES.foot.zoom }, aim: null,
    get view() { return view; },
    subscribe: (f) => { listeners.add(f); return () => listeners.delete(f); },
    steer: (x, y) => { const long = Math.hypot(x, y); push = long > 1 ? [x / long, y / long] : [x, y]; }, // right and up on the screen
    spinBy: (by) => { if (view.look === "top") game.spin += by; else { game.look.more += by; game.look.idle = 0; } }, spin: -0.6,
    setLook: (look) => {
      if (view.look === "top") Object.assign(game.look, { yaw: me.turn, more: 0 });
      Object.assign(game.look, { pitch: look === "eyes" ? 0.08 : 0.24, idle: 9 });
      if (look === "top") me.speed = Math.max(0, me.speed);
      try { localStorage.setItem(LOOKED, look); } catch { /* then it lasts for this visit */ }
      set({ look });
    },
    lookBy: (x, y) => {
      const { look, cam } = game;
      if (view.look === "top") { game.spin -= x; cam.turn -= x; cam.tilt = clamp(cam.tilt - y, 0.3, 1.15); return; } // around the player, and from higher or lower
      look.yaw -= x; look.pitch = clamp(look.pitch + y, view.look === "eyes" ? -0.9 : -0.12, view.look === "eyes" ? 0.9 : 1.1); look.idle = 0;
    },
    gaze: (x, y) => { gaze = [x, y]; }, // keys that turn the view for as long as they are held
    ahead: () => { const { look, cam } = game; look.more = shortTurn(me.turn, look.yaw); look.pitch = view.look === "eyes" ? 0.08 : 0.24; cam.tilt = TILT; game.spin = cam.turn + shortTurn(me.turn - Math.PI / 2, cam.turn); }, // looks where the player goes
    see: (isInside) => { game.look.isInside = isInside; }, // whether one looks out of the own figure, and so does not see it
    tell: (title, text) => set(say(title, text)),
    setFloor: (f) => { floorAt = f; },
    highAt: (p) => Math.max(floorAt?.(p) ?? -99, surfaceAt(p)),
    choose: (ride) => {
      if (!isFree(me.at, RIDES[ride].wide)) me.at = freeNear(me.at, RIDES[ride].wide);
      me.speed = 0; isTight = false; off = 0;
      set({ ride, isOff: false });
    },
    // Without an errand one just explores. `last`: the one before, so that the next is another kind.
    startErrand: () => { last = { ...newErrand(me.at, last), before: last?.thing }; me.act = null; game.aim = null; set({ errand: last, metres: null }); looked = 0; },
    endErrand: () => { me.act = null; game.aim = null; set({ errand: null, metres: null }); },
    think: () => { // once for every picture, and never long
      const end = performance.now() + 4;
      if (!readGround(end)) return false;
      if (to !== view.errand) { const own = view.errand; to = own; field = null; work = own && waysTo((p) => isThere(own, p)); }
      while (work && performance.now() < end) { const { done, value } = work.next(); if (done) { work = null; field = value; } }
      return !work;
    },
    setHear: (f) => { hear = f; }, // plays a sound by its name
    leave: () => { player.size = 0; },
    step: (dt) => {
      const ride = RIDES[view.ride], isOnFoot = view.ride === "foot", isStreet = view.look !== "top", turn = isStreet ? game.look.yaw - Math.PI / 2 : game.cam.turn, facing = me.turn, long = Math.hypot(...push), was = me.at;
      if (gaze[0] || gaze[1]) game.lookBy(gaze[0] * 1.9 * dt, -gaze[1] * 1.1 * dt);
      let lean = 0;
      const fast = me.speed;
      const isSlow = !isOnFoot && !mayDrive(me.at, view.ride);
      off = isSlow ? Math.min(off + dt, 0.4) : Math.max(0, off - dt); // a wheel over the edge for a moment is no reason to warn
      if (isSlow && off >= 0.4 && !view.isOff) { set({ isOff: true }); hear?.("warn"); } else if (view.isOff && off <= 0) set({ isOff: false });
      if (isStreet && !isOnFoot) { // from the street a vehicle is driven: up and down for faster and back, left and right for the wheel
        const gas = push[1] < -0.35 ? push[1] : long > 0.05 ? Math.max(push[1], long * 0.5) : 0;
        const top = gas < 0 ? 3.5 * gas : ride.speed * gas * (isSlow ? 0.45 : 1);
        me.speed += gas ? clamp(top - me.speed, -16 * dt, ride.pull * dt) : clamp(-me.speed, -10 * dt, 10 * dt);
        const swing = -push[0] * ride.turn * 0.42 * clamp(me.speed / 4, -1, 1) * (1 - 0.35 * Math.abs(me.speed / ride.speed)) * dt;
        me.turn += swing;
        lean = clamp((-swing / dt) * me.speed * 0.022, -0.45, 0.45);
      } else if (isOnFoot && view.look === "eyes") { // one faces where one looks, and steps ahead, back and to the sides
        me.turn = game.look.yaw;
        if (long > 0.05) me.aside += shortTurn(Math.atan2(-push[0], push[1]), me.aside) * (me.speed < 0.3 ? 1 : 1 - Math.exp(-dt * 16));
        const top = ride.speed * long * (me.act ? 0.25 : 1) * (push[1] < -0.35 ? 0.7 : 0.85 + 0.15 * Math.max(0, push[1]));
        me.speed += clamp((long > 0.05 ? top : 0) - me.speed, -14 * dt, ride.pull * dt);
      } else if (long > 0.05) {
        const want = Math.atan2(push[0] * Math.sin(turn) + push[1] * Math.cos(turn), push[0] * Math.cos(turn) - push[1] * Math.sin(turn)), off = shortTurn(want, me.turn);
        const swing = clamp(off * (1 - Math.exp(-dt * 9)), -ride.turn * dt, ride.turn * dt); // turns fast at first and then settles
        me.turn += swing;
        lean = clamp((-swing / dt) * me.speed * 0.022, -0.45, 0.45);
        const top = ride.speed * long * (isOnFoot && me.act ? 0.25 : 1) * (isSlow ? 0.45 : 1) * Math.max(isOnFoot ? 0.45 : 0.25, Math.cos(off));
        me.speed += clamp(top - me.speed, -14 * dt, ride.pull * dt);
      } else me.speed = Math.max(0, me.speed - (isOnFoot ? 12 : 16) * dt);
      if (me.act && isOnFoot && me.speed < 1) { const [x, y] = me.act.at, far = apart(me.act.at, me.at); if (far > 0.4) me.turn += shortTurn(Math.atan2(y - me.at[1], x - me.at[0]), me.turn) * (1 - Math.exp(-dt * 9)); } // looks at it
      me.wheel += ((isStreet ? push[0] : 0) - me.wheel) * (1 - Math.exp(-dt * 7)); // the bar or the steering wheel: -1 left, 1 right
      if (!isOnFoot || view.look !== "eyes") me.aside = 0;
      if (isTight) me.speed = clamp(me.speed, -2.5, 2.5);
      const sense = Math.sign(me.speed), body = isTight ? RIDES.foot : ride, course = me.turn + me.aside; // back is -1
      if (me.speed) {
        const go = me.speed * dt, next = pushAll([me.at[0] + Math.cos(course) * go, me.at[1] + Math.sin(course) * go], me.turn, body), floor = floorAt?.(next);
        if (isFree(next, body.wide - 0.05) && !(floor > me.high + body.climb)) {
          const gone = apart(next, me.at);
          if (gone < Math.abs(go) * 0.5 && !isOnFoot && Math.abs(me.speed) > 4 && bumped <= 0) { hear?.("bump"); bumped = 2.5; }
          if (gone < Math.abs(go) * 0.5) me.speed *= 1 - Math.min(1, dt * 6); // along a wall
          me.step += gone;
          me.at = next;
        } else { if (Math.abs(me.speed) > 3 && bumped <= 0) { hear?.("bump"); bumped = 2.5; } me.speed = 0; }
      }
      // A vehicle that is held fast at both ends squeezes through slowly, until there is room for it again
      if (isTight) isTight = !fits(me.at, me.turn, ride);
      else if (!isOnFoot && long > 0.05 && apart(me.at, was) < 0.3 * dt) {
        stuck += dt;
        if (stuck > 0.4) { stuck = 0; isTight = ![1, -1].some((way) => { let p = me.at; for (let n = 0; n < 10 && p; n += 1) { const to = pushAll(along(p, me.turn, way * 0.12), me.turn, ride); p = isFree(to, ride.wide - 0.05) && !(floorAt?.(to) > me.high + ride.climb) ? to : null; } return p && apart(p, me.at) > 0.7; }); }
      } else stuck = 0;
      // Vehicles and people: nobody goes through them. They stop, and whoever ran into them is thrown back a little.
      const { at: aside, hit } = meetCrowd(me.at, me.turn, ride);
      if (hit) {
        const isPerson = hit.kind === "person" || hit.kind === "courier", towards = Math.max(0, (sense || 1) * (Math.cos(course) * (hit.at[0] - me.at[0]) + Math.sin(course) * (hit.at[1] - me.at[1]))) / (apart(hit.at, me.at) || 1);
        const hard = Math.abs(me.speed) * towards + (isPerson ? 0 : hit.speed);
        const to = pushOut(aside, ride.wide);
        if (isFree(to, ride.wide - 0.05)) me.at = to;
        if (isPerson) hit.rests = Math.max(hit.rests, 0.8); else { hit.shock = 1.2; hit.speed = 0; }
        if (hard > 2.5 && bumped <= 0) {
          bumped = 2; me.jolt = 1; hear?.("bump");
          set(isPerson ? say("Sorry!", "Give people on foot some room") : say("Careful!", "Look out for vehicles on the road"));
        }
        me.speed *= 1 - towards * (isPerson && isOnFoot ? 0.3 : 0.9);
      }
      const waiting = honked <= 0 && crowd.list.find((m) => m.held > 1.5 && apart(m.at, me.at) < 8); // for the player
      if (waiting) { honked = 9; hear?.(waiting.kind === "cycle" ? "bell" : "horn"); }
      me.jolt = Math.max(0, me.jolt - dt * 1.8);
      me.nod += (clamp((me.speed - fast) / dt, -16, 10) * (isOnFoot ? 0.004 : 0.006) - me.nod) * (1 - Math.exp(-dt * 8)); // up when it starts, down when it brakes
      if (me.act && (me.act.t += dt / ACT) >= 1) me.act = null;
      if (isOnFoot) stepOn(me, apart(me.at, was), dt, SIZE.foot);
      me.lean += ((isOnFoot || view.ride === "auto" || view.ride === "car" ? -lean * 0.14 * !isOnFoot : lean) - me.lean) * (1 - Math.exp(-dt * 7)); // two wheels lean into a bend
      const c = Math.cos(me.turn) * 1.2, s = Math.sin(me.turn) * 1.2;
      const high = game.highAt(me.at), tip = isOnFoot ? 0 : Math.atan2(levelAt([me.at[0] + c, me.at[1] + s]) - levelAt([me.at[0] - c, me.at[1] - s]), 2.4);
      me.high += (high - me.high) * Math.min(1, dt * 14);
      me.tip += (tip - me.tip) * Math.min(1, dt * 8);
      Object.assign(player, { at: me.at, size: 1 });

      if (isStreet) { // the view goes along with the player, unless they look around
        const { look } = game, isEyes = view.look === "eyes", more = look.more * (1 - Math.exp(-dt * 7));
        look.more -= more; look.yaw += more; look.idle += dt;
        if (isOnFoot) { if (!isEyes && push[1] > 0.05 && look.idle > 0.6) look.yaw += shortTurn(me.turn, look.yaw) * (1 - Math.exp(-dt * push[1])); } else { // straight to the side it stays as it is
          look.yaw += shortTurn(me.turn, facing); // from behind it stays on the side that the player has chosen
          if (isEyes && look.idle > 2) look.yaw += shortTurn(me.turn, look.yaw) * (1 - Math.exp(-dt * 4));
        }
      }
      const { cam } = game, k = 1 - Math.exp(-dt * 6), ahead = me.speed * 0.28; // a little ahead of who is fast
      cam.at = [cam.at[0] + (me.at[0] + Math.cos(me.turn) * ahead - cam.at[0]) * k * 0.7, cam.at[1] + (me.at[1] + Math.sin(me.turn) * ahead - cam.at[1]) * k * 0.7];
      cam.high += (me.high - cam.high) * k; cam.zoom += (ride.zoom - cam.zoom) * (1 - Math.exp(-dt * 2.5)); cam.turn += (game.spin - cam.turn) * (1 - Math.exp(-dt * 5));

      looked -= dt; held -= dt; bumped -= dt; honked -= dt;
      if (looked > 0) return;
      looked = 0.25;
      const here = me.step > 0 && places.find((p) => !view.found.includes(p.id) && farFrom(me.at, p) < (p.ring ? 5 : 8));
      if (here) {
        const found = [...view.found, here.id];
        set({ found, ...say(found.length === places.length ? `${here.name}: that was the last one` : `You found ${here.name}`, found.length === places.length ? "You know the whole campus now" : ABOUT(here)) });
        save(view);
        hear?.(found.length === places.length ? "done" : "found");
      }
      const { errand } = view;
      if (errand && isThere(errand, me.at)) {
        if (!errand.has) { me.act = { takes: true, thing: errand.thing, t: 0, at: errand.at, high: levelAt(errand.at) + 1 }; hear?.("collect"); set({ errand: taken(errand, me.at), ...say("Now in your bag", errand.kind === "lost" ? "Found things go to a collection point" : "Now to the building") }); }
        else {
          const to = placeById.get(errand.to), door = (to.entrances || []).map((e) => e.at).sort((a, b) => apart(a, me.at) - apart(b, me.at))[0], [x, y] = door && apart(door, me.at) < 9 ? door : to.ring ? onRing(me.at, to.ring).at : to.at;
          me.act = { takes: false, thing: errand.thing, t: 0, at: [x, y], high: Math.max(me.high, surfaceAt([x, y])) + 1 };
          set({ errands: view.errands + 1, errand: null, metres: null, ...(errand.kind === "lost" ? say("Handed in", "The owner could now collect it there") : say("Parcel delivered", "Well done")), mood: "home" });
          game.aim = null;
          held = PROUD;
          save(view);
          hear?.("done");
        }
      }
      const mood = moodOf(view.mood, view, me);
      if (mood !== view.mood && (held <= 0 || view.mood === "menu")) { held = HOLDS; set({ mood }); }
      if (!field || !view.errand || to !== view.errand) return;
      const way = lead(me.at, field), metres = Math.max(5, Math.round(way.metres / 5) * 5);
      game.aim = way.aim;
      if (metres !== view.metres) set({ metres });
    },
  };
  return game;
}
const ABOUT = (place) => (place.collection === "main" ? "Students collect lost items from security here"
  : place.collection ? "Lost items of this building are kept at its own collection point"
    : { gate: "A gate of the campus", parking: "Parking for cars and two-wheelers", garden: "A park to sit down in" }[place.kind] || "One more place you know");
