// A way on the map, walked by a figure and seen from the street. The 3D map draws it like the game (explore.js),
// so this has the same parts. The figure follows the line by itself; one can only stop it, move it along and look around.
import { SIZE, TILT } from "./explore";
import { stepOn } from "./gait";
import { turnsOn } from "./routes";
import { surfaceAt } from "./surface";
import { player } from "./traffic";

const FAST = 5; // metres a second, so that a way of minutes takes well under one
const ROUND = 1.6; // metres before and after a corner that it is cut by
const clamp = (v, low, high) => Math.min(high, Math.max(low, v));
const shortTurn = (to, from) => Math.atan2(Math.sin(to - from), Math.cos(to - from));

export function newWalk(line) {
  const far = [0];
  for (let i = 1; i < line.length; i += 1) far.push(far[i - 1] + Math.hypot(line[i][0] - line[i - 1][0], line[i][1] - line[i - 1][1]));
  const whole = far.at(-1), turns = turnsOn(line);
  const pointAt = (metres) => {
    const d = clamp(metres, 0, whole), i = Math.max(1, far.findIndex((f) => f >= d)), a = line[i - 1], b = line[i], k = (d - far[i - 1]) / (far[i] - far[i - 1] || 1);
    return [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k];
  };
  const spotAt = (d) => { const all = [d - ROUND, d, d + ROUND].map(pointAt); return [0, 1].map((n) => (all[0][n] + all[1][n] + all[2][n]) / 3); };
  const courseAt = (d, ahead) => { const a = spotAt(Math.min(d, whole - 1)), b = spotAt(Math.min(d, whole - 1) + ahead); return Math.atan2(b[1] - a[1], b[0] - a[0]); };

  const at = spotAt(0), turn = courseAt(0, 2), listeners = new Set();
  const me = { at, turn, speed: 0, step: 0, high: surfaceAt(at), tip: 0, lean: 0, phase: 0, gait: 0, nod: 0, jolt: 0, wheel: 0, aside: 0, act: null };
  let gone = 0, floorAt = null;
  const stateAt = (isOn) => {
    const next = turns.findIndex((t) => t.metres > gone - 1), left = Math.max(0, whole - gone), round = (m) => Math.max(5, Math.round(m / 5) * 5);
    return { isOn, done: gone / whole, there: left < 0.5, left: round(left), turn: next < 0 ? null : { side: turns[next].side, metres: round(turns[next].metres - gone), number: next + 1 }, turns: turns.length };
  };
  let view = { ride: "foot", look: "behind", errand: null, ...stateAt(true) };
  const tell = (isOn) => {
    const next = stateAt(isOn), same = view.isOn === isOn && view.there === next.there && view.left === next.left && view.turn?.number === next.turn?.number && view.turn?.metres === next.turn?.metres && Math.abs(view.done - next.done) < 0.004;
    if (same) return;
    view = { ...view, ...next };
    listeners.forEach((f) => f());
  };
  const highAt = (p) => Math.max(floorAt?.(p) ?? -99, surfaceAt(p));

  const game = {
    me, aim: null, // the line on the ground shows the way
    look: { yaw: turn, pitch: 0.2, idle: 9 },
    cam: { at: [...at], high: me.high, turn: turn - Math.PI / 2, tilt: TILT, zoom: 21 },
    get view() { return view; },
    subscribe: (f) => { listeners.add(f); return () => listeners.delete(f); },
    see: () => {},
    setFloor: (f) => { floorAt = f; },
    think: () => true,
    leave: () => { player.size = 0; },
    play: (isOn) => { if (isOn && view.there) game.moveTo(0); tell(isOn); },
    moveTo: (part) => { // 0 is the start, 1 the end
      gone = clamp(part, 0, 1) * whole;
      me.at = spotAt(gone); me.turn = courseAt(gone, 2); me.high = highAt(me.at); me.speed = 0;
      Object.assign(game.look, { yaw: me.turn, idle: 9 });
      tell(view.isOn);
    },
    lookBy: (x, y) => { const { look } = game; look.yaw -= x; look.pitch = clamp(look.pitch + y, -0.1, 1); look.idle = 0; },
    step: (dt) => {
      const { look, cam } = game, left = whole - gone;
      me.speed += clamp((view.isOn ? Math.min(FAST, Math.max(0, left) * 1.5 + 0.3) : 0) - me.speed, -14 * dt, 9 * dt);
      const was = me.at;
      gone = Math.min(whole, gone + me.speed * dt);
      if (gone === whole) me.speed = 0;
      me.at = spotAt(gone);
      if (left > 0.5) me.turn += shortTurn(courseAt(gone, 1.5), me.turn) * (1 - Math.exp(-dt * 9));
      stepOn(me, Math.hypot(me.at[0] - was[0], me.at[1] - was[1]), dt, SIZE.foot);
      me.high += (highAt(me.at) - me.high) * Math.min(1, dt * 14);
      Object.assign(player, { at: me.at, size: 1 }); // those who walk about make room
      look.idle += dt;
      if (look.idle > 1.5) { // looks into the next stretch a little before the corner
        look.yaw += shortTurn(courseAt(gone + 1, 5), look.yaw) * (1 - Math.exp(-dt * 2.4));
        look.pitch += (0.2 - look.pitch) * (1 - Math.exp(-dt * 1.5));
      }
      cam.at = [...me.at]; cam.high = me.high;
      tell(view.isOn && gone < whole);
    },
  };
  return game;
}
