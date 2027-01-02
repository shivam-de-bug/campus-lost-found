// Students who play on the courts, and others who walk between the Sports Block and the courts. Made up, like all who move on
// the map: nobody real plays there. The games run by simple rules and by chance, so no two minutes are alike.
import { stepOn, turnTo } from "./gait";
import { frames } from "./landscape";
import { placeById } from "./places";
import { gate } from "./sports";
import { surfaceAt } from "./surface";

const weak = navigator.hardwareConcurrency <= 4 || navigator.deviceMemory <= 4;
const between = (a, b) => a + Math.random() * (b - a), any = (list) => list[Math.floor(Math.random() * list.length)];
const apart = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]), clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const SHIRTS = [[0.05, 0.16], [0.4, 0.95]]; // where in the list of shirt colours the two teams take theirs

export const players = [], balls = []; // `players` are like the people in `traffic.js`; a ball is { at, high, r, tint }
const games = [];
export const addGame = (f) => games.push(f); // called with the seconds since the last time
export function person(at, tint, more) {
  const p = { kind: "person", plays: true, look: `sport ${players.length % 2}`, at, turn: 0, high: surfaceAt(at), speed: 0, rests: 0, size: 1, phase: Math.random() * 6, gait: 0, lift: 0, tall: between(0.94, 1.04), tint, ...more };
  players.push(p);
  return p;
}
export const ballOf = (r, tint) => { const b = { at: [0, 0], high: 0, r, tint }; balls.push(b); return b; };
// Runs to a spot, at most `top` metres a second, and looks at `face` once there. Who runs cannot change direction at once: they
// slow down, plant a foot and speed up again. Short steps are made sideways or backwards, with the eyes on `face`.
const PUSH = 7.5; // how hard they can speed up or brake
export function run(p, to, dt, top, face) {
  const x = to[0] - p.at[0], y = to[1] - p.at[1], far = Math.hypot(x, y), want = far < 0.12 ? 0 : Math.min(top, Math.sqrt(2 * PUSH * 0.45 * far), far * 3);
  const v = (p.v ??= [0, 0]), a = far > 0.001 ? (x / far) * want - v[0] : -v[0], b = far > 0.001 ? (y / far) * want - v[1] : -v[1], most = PUSH * dt, size = Math.hypot(a, b), k = size > most ? most / size : 1;
  v[0] += a * k; v[1] += b * k;
  p.speed = Math.hypot(...v);
  if (p.speed < 0.03 && !want) { v[0] = 0; v[1] = 0; p.speed = 0; }
  const gone = p.speed * dt;
  p.at = [p.at[0] + v[0] * dt, p.at[1] + v[1] * dt];
  const isSmall = face && p.speed < 1.9 && far < 3, eyes = isSmall || p.speed < 0.4 ? face && Math.atan2(face[1] - p.at[1], face[0] - p.at[0]) : Math.atan2(v[1], v[0]);
  if (eyes !== undefined) turnTo(p, eyes, dt, 7);
  const ahead = p.speed > 0.2 && Math.cos(Math.atan2(v[1], v[0]) - p.turn) < -0.3 ? -1 : 1; // backwards the legs go the other way
  stepOn(p, ahead * (gone + Math.abs(p.spin || 0) * dt * 0.1), dt, p.tall * 1.05);
}
export const raise = (p, to, dt) => { p.lift += (to - p.lift) * (1 - Math.exp(-dt * 11)); };
// Moves a ball along its flight; true once it is there
function fly(ball, f, dt, ground) {
  f.t = Math.min(1, f.t + dt / f.long);
  ball.at = [f.from[0] + (f.to[0] - f.from[0]) * f.t, f.from[1] + (f.to[1] - f.from[1]) * f.t];
  ball.high = ground + f.low + (f.end - f.low) * f.t + 4 * f.peak * f.t * (1 - f.t);
  return f.t >= 1;
}

// Football and basketball: passes, runs and shots. Side 1 plays towards +u, side -1 towards -u.
function teamGame(at, { homes, goal, near, top, r, tint, isBasket }) {
  const ground = surfaceAt(at(0, 0)), ball = ballOf(r, tint), teams = [1, -1].map((s, t) => homes.map(([u, v], i) => person(at(s * u, s * v), SHIRTS[t][0] + Math.random() * 0.05, { s, home: [u, v], keeps: !isBasket && i === 0, uv: [s * u, s * v] })));
  const all = teams.flat(), mates = (p) => teams[p.s > 0 ? 0 : 1].filter((o) => o !== p), others = (p) => teams[p.s > 0 ? 1 : 0];
  const nearest = (list, q) => list.reduce((a, b) => (apart(a.at, q) < apart(b.at, q) ? a : b));
  let holder = teams[0].at(-1), flight = null, left = 2, dead = 0, beat = 0;
  const where = (p) => p.uv, toGoal = (p) => apart(where(p), [p.s * goal, 0]);
  const pass = (taker, from = ball.at) => {
    const far = Math.max(2, apart(from, taker.at));
    flight = { from, to: taker.at, t: 0, long: far / (isBasket ? 8 : 11), low: Math.max(r, ball.high - ground), end: isBasket ? 1.2 : r, peak: isBasket ? 0.4 : far > 16 ? 1.8 : 0.1, taker };
    holder = null;
  };
  games.push((dt) => {
    beat += dt;
    if (flight) {
      if (flight.taker && !flight.shot) flight.to = flight.taker.at; // he comes to meet it
      if (fly(ball, flight, dt, ground)) {
        if (flight.shot) { dead = 1.3; flight = null; }
        else { holder = flight.taker; flight = null; left = between(0.9, 2.6); }
      }
    } else if (dead > 0) {
      dead -= dt; ball.high = Math.max(ground + r, ball.high - dt * 4.5); // falls out of the net
      if (dead <= 0) pass(nearest(all.filter((p) => p.keeps || isBasket), ball.at));
    } else {
      left -= dt;
      const c = Math.cos(holder.turn), s = Math.sin(holder.turn), step = Math.abs(Math.sin(beat * 5.2));
      ball.at = isBasket ? [holder.at[0] + c * 0.5 + s * 0.28, holder.at[1] + s * 0.5 - c * 0.28] : [holder.at[0] + c * (0.5 + step * 0.35), holder.at[1] + s * (0.5 + step * 0.35)];
      ball.high = ground + (isBasket ? r + step * 0.85 : r);
      if (left <= 0) {
        if (toGoal(holder) < near) {
          const aim = isBasket ? 0 : between(-2.6, 2.6);
          flight = { from: [...ball.at], to: at(holder.s * (isBasket ? 11.75 : goal + 1), aim), t: 0, long: isBasket ? 1.05 : Math.max(0.5, toGoal(holder) / 18), low: isBasket ? 2 : r, end: isBasket ? 3.05 : between(0.3, 1.7), peak: isBasket ? 1.7 : 0.3, shot: holder, taker: null };
          holder = null;
        } else {
          const free = mates(holder).filter((p) => !p.keeps).sort((a, b) => toGoal(a) - toGoal(b)), to = Math.random() < 0.6 ? free[0] : any(free);
          pass(Math.random() < 0.2 ? nearest(others(holder), to.at) : to);
        }
      }
    }
    const chaser = holder && nearest(others(holder).filter((p) => !p.keeps), holder.at), bu = ball.uv || [0, 0];
    for (const p of all) {
      const isAhead = holder && holder.s === p.s ? 5 : 0;
      let to = [p.s * p.home[0] + bu[0] * (p.keeps ? 0.06 : 0.55) + p.s * isAhead * (isBasket ? 0.5 : 1), p.s * p.home[1] * (p.keeps ? 1 : 0.9) + bu[1] * (p.keeps ? 0.12 : 0.3)], fast = top * 0.75;
      if (p === holder) { to = [p.s * goal * 0.93, p.keeps ? 0 : where(p)[1] * 0.6 + Math.sin(beat * 0.9) * 3]; fast = p.keeps ? 0.6 : top * 0.72; if (isBasket && toGoal(p) < 4) to = where(p); }
      else if (p === chaser) { const g = [-p.s * goal, 0], h = where(holder), far = Math.max(1, apart(g, h)); to = [h[0] + ((g[0] - h[0]) / far) * 1.3, h[1] + ((g[1] - h[1]) / far) * 1.3]; fast = top * 0.9; }
      to = [clamp(to[0], -goal, goal), clamp(to[1], -p.wide, p.wide)];
      for (const o of all) if (o !== p && o !== holder) { const d = apart(o.uv, to); if (d < 1.4) to = [to[0] + ((to[0] - o.uv[0]) / (d + 0.01)) * (1.4 - d), to[1] + ((to[1] - o.uv[1]) / (d + 0.01)) * (1.4 - d)]; }
      run(p, at(...to), dt, fast, ball.at);
      raise(p, flight?.shot === p && isBasket ? 1 : isBasket && p === chaser && holder && toGoal(holder) < near ? 0.75 : 0, dt);
    }
    const o = at(0, 0), x = at(1, 0), t = [x[0] - o[0], x[1] - o[1]], uvOf = (q) => [(q[0] - o[0]) * t[0] + (q[1] - o[1]) * t[1], (q[1] - o[1]) * t[0] - (q[0] - o[0]) * t[1]];
    for (const p of all) p.uv = uvOf(p.at);
    ball.uv = uvOf(ball.at);
  });
  for (const p of all) p.wide = isBasket ? 6.6 : 20;
}

// Volleyball, tennis and badminton: the ball goes over the net and back. `touches` is the most on one side.
function rallyGame(at, { homes, long, wide, touches = 1, hit, peak, fast, top, r, tint, gear, bounces }) {
  const ground = surfaceAt(at(0, 0)), ball = ballOf(r, tint), sides = [1, -1].map((s, t) => homes.map(([u, v]) => person(at(s * u, s * v), SHIRTS[t][1] - Math.random() * 0.04, { s, home: [u, v], gear })));
  let taker = any(sides[0]), flight = null, hold = between(0.5, 2), done = 0, hits = 0;
  const nearest = (list, q) => list.reduce((a, b) => (apart(a.at, q) < apart(b.at, q) ? a : b));
  const send = () => {
    const stays = done < touches - 1 && Math.random() < 0.75, s = stays ? taker.s : -taker.s, team = sides[s > 0 ? 0 : 1];
    const u = s * (bounces ? between(long * 0.5, long * 0.8) : stays ? between(1.2, 3.5) : between(long * 0.3, long * 0.85)), to = at(u, between(-wide, wide)), from = [...ball.at], far = apart(from, to);
    done = stays ? done + 1 : 0; hits += 1;
    const from2 = taker;
    taker = nearest(stays ? team.filter((p) => p !== from2) : team, to);
    flight = { from, to, t: 0, long: stays ? 1.15 : Math.max(0.55, far / fast), low: ball.high - ground, end: bounces ? r : hit, peak: stays ? 1.9 : peak };
    if (bounces) { const k = (far + 3.2) / far; flight.then = [from[0] + (to[0] - from[0]) * k, from[1] + (to[1] - from[1]) * k]; }
  };
  games.push((dt) => {
    if (flight) {
      if (fly(ball, flight, dt, ground)) {
        if (flight.then) flight = { from: flight.to, to: flight.then, t: 0, long: 0.45, low: r, end: hit, peak: 0.25 };
        else { flight = null; if (hits > 5 && Math.random() < 0.25) { hits = 0; done = 0; hold = between(1.5, 3); } else send(); }
      }
    } else {
      hold -= dt;
      ball.at = [taker.at[0] + Math.cos(taker.turn) * 0.35, taker.at[1] + Math.sin(taker.turn) * 0.35]; ball.high = ground + 1.05;
      if (hold <= 0) { ball.high = ground + hit; send(); }
    }
    for (const p of sides.flat()) {
      const spot = flight && p === taker ? flight.then || flight.to : null;
      const c = Math.cos(p.turn), s = Math.sin(p.turn), to = spot ? (gear ? [spot[0] - c * 0.35 - s * 0.3, spot[1] - s * 0.35 + c * 0.3] : [spot[0] - c * 0.3, spot[1] - s * 0.3]) : at(p.s * p.home[0], p.s * p.home[1]);
      run(p, to, dt, top, at(0, 0));
      const isNow = p === taker && flight && !flight.then && flight.t > (bounces ? 0.3 : 0.72);
      raise(p, isNow ? (gear ? -(hit > 1.5 ? 1 : 0.55) : 1) : gear ? -0.12 : 0, dt);
    }
  });
}

// Practice in a cricket net: one runs up and bowls, the other plays the ball into the net
function practice(at, v, after) {
  const ground = surfaceAt(at(0, 0)), r = 0.05, ball = ballOf(r, 0.99), bowler = person(at(-12, v), SHIRTS[0][0], {}), batter = person(at(8.3, v - 0.45), SHIRTS[1][1], { gear: "bat" });
  let t = -after, flight = null, stage = 0;
  games.push((dt) => {
    t += dt;
    run(bowler, t < 0.5 || t > 4.2 ? at(-12, v) : at(-8.6, v), dt, t > 4.2 ? 1.5 : 4.2, at(8, v));
    raise(bowler, stage === 0 && t > 1.35 && t < 1.9 ? 1 : 0, dt);
    run(batter, at(8.3, v - 0.45), dt, 1, at(-9, v)); raise(batter, t > 2.2 && t < 2.75 ? -0.75 : -0.05, dt);
    if (flight && fly(ball, flight, dt, ground)) {
      flight = null; stage += 1;
      if (stage === 1) flight = { from: ball.at, to: at(7.9, v), t: 0, long: 0.2, low: r, end: 0.55, peak: 0.05 };
      else if (stage === 2) flight = { from: ball.at, to: at(between(-2, 4), v + between(-1.5, 1.5)), t: 0, long: 0.7, low: 0.55, end: r, peak: between(0.1, 1.2) };
      else if (stage === 3) flight = { from: ball.at, to: at(-11.7, v), t: 0, long: 2.4, low: r, end: r, peak: 0 }; // rolls back
    }
    if (stage === 0 && !flight) { ball.at = [bowler.at[0] + Math.cos(bowler.turn) * 0.1 + Math.sin(bowler.turn) * 0.26, bowler.at[1] + Math.sin(bowler.turn) * 0.1 - Math.cos(bowler.turn) * 0.26]; ball.high = ground + 0.9 + bowler.lift; if (t > 1.7) flight = { from: [...ball.at], to: at(5.4, v), t: 0, long: 0.62, low: 2.1, end: r, peak: 0.25 }; }
    if (t > 7.5) { t = 0; stage = 0; flight = null; }
  });
}

if (frames.football) teamGame(frames.football, { homes: weak ? [[-30, 0], [-14, -8], [-12, 9], [0, 1]] : [[-30, 0], [-17, -9], [-17, 9], [-6, -4], [-4, 11], [3, 2]], goal: 31, near: 17, top: 5, r: 0.15, tint: 0 });
if (frames.basketball) teamGame(frames.basketball, { homes: weak ? [[-7, -3], [-3, 3]] : [[-9, 0], [-5, -4], [-4, 4]], goal: 11.5, near: 6, top: 3.6, r: 0.15, tint: 0.3, isBasket: true });
const shifted = (at, turn, du, dv) => (u, v) => (turn ? at(du - v, dv + u) : at(du + u, dv + v));
if (frames.volleyball) for (const side of weak ? [-4.15] : [-4.15, 4.15]) rallyGame(shifted(frames.volleyball, true, side, 0), { homes: [[2.6, -2], [2.6, 2], [6, 0]], long: 8, wide: 2.9, touches: 3, hit: 2.15, peak: 1.9, fast: 7, top: 3, r: 0.13, tint: 0.5 });
if (frames.tennis) for (const side of weak ? [7.2] : [-7.2, 7.2]) rallyGame(shifted(frames.tennis, false, 0, side), { homes: [[11.4, 1]], long: 11.9, wide: 2.4, hit: 0.95, peak: 0.9, fast: 15, top: 4.6, r: 0.06, tint: 0.7, gear: "racket", bounces: true });
if (frames.badminton) rallyGame(frames.badminton, { homes: weak ? [[3.6, 0]] : [[2.8, -1.1], [4.9, 1.1]], long: 6.7, wide: 2, hit: 1.95, peak: 2.2, fast: 8, top: 3, r: 0.06, tint: 0.5, gear: "racket" });
if (frames.cricket) for (const [v, after] of [[-2, 0], [2, 3.4]]) practice(frames.cricket, v, after);

// Between the door of the Sports Block and the courts: out of the door, along the field, behind the goal and through the gate in the fence
const block = placeById.get("sports-block"), door = block?.entrances && frames.football && block.entrances.reduce((a, b) => (apart(a.at, frames.football(0, 0)) < apart(b.at, frames.football(0, 0)) ? a : b));
if (door) {
  const f = frames.football, mid = [(gate[0][0] + gate[1][0]) / 2, (gate[0][1] + gate[1][1]) / 2], far = apart(mid, f(0, 0)), on = [(mid[0] - f(0, 0)[0]) / far, (mid[1] - f(0, 0)[1]) / far], out = (k) => [door.at[0] + door.out[0] * k, door.at[1] + door.out[1] * k];
  const route = [out(0.3), out(6), f(20, 23.3), f(35.6, 19), f(36.8, 8), f(36.8, -8), [mid[0] - on[0] * 3, mid[1] - on[1] * 3], [mid[0] + on[0] * 2.5, mid[1] + on[1] * 2.5]], toField = [out(0.3), out(6), f(4, 22.6)];
  const longOf = (line) => line.slice(1).reduce((sum, b, i) => sum + apart(line[i], b), 0);
  for (let i = 0; i < (weak ? 4 : 8); i += 1) {
    const line = i % 3 === 2 ? toField : route, long = longOf(line), beside = between(-0.9, 0.9), top = between(1.2, 1.7);
    const p = person(line[0], Math.random(), { s: 0 });
    let gone = Math.random() * long, way = Math.random() < 0.5 ? 1 : -1, waits = 0;
    const spot = (k) => {
      let rest = clamp(k, 0, long), n = 0;
      while (n < line.length - 2 && rest > apart(line[n], line[n + 1])) { rest -= apart(line[n], line[n + 1]); n += 1; }
      const a = line[n], b = line[n + 1], d = apart(a, b), t = [(b[0] - a[0]) / d, (b[1] - a[1]) / d], side = beside * Math.min(1, k / 6);
      return [a[0] + t[0] * rest - t[1] * side, a[1] + t[1] * rest + t[0] * side];
    };
    p.at = spot(gone); p.high = surfaceAt(p.at);
    games.push((dt) => {
      if (waits > 0) { waits -= dt; if (waits <= 0 && gone <= 0) p.tint = Math.random(); } else gone += way * top * dt * (p.rests > 0 ? 0 : 1);
      p.rests = Math.max(0, p.rests - dt);
      if (gone <= 0 && way < 0) { gone = 0; way = 1; waits = between(2, 9); } else if (gone >= long && way > 0) { gone = long; way = -1; waits = between(4, 12); }
      run(p, spot(gone), dt, top * 1.25, f(0, 0));
      p.high += (surfaceAt(p.at) - p.high) * (1 - Math.exp(-dt * 10));
      p.size = clamp(gone / 1.6, 0, 1); // comes out of the door, and goes in again
    });
  }
}
export function play(dt) { for (const g of games) g(dt); }
