// One clock for everything that moves on the 3D map, so that people, trains and animals take their steps for the same
// picture. With a clock each they took turns, and the whole campus was drawn twice as often as needed.
const weak = navigator.hardwareConcurrency <= 4 || navigator.deviceMemory <= 4;
const FULL = weak ? 30 : 60, HALF = weak ? 20 : 30; // pictures a second, and where the device cannot keep up
const LOOKED = 45; // pictures, looked at together
const steps = new Set();
let ask = 0, last = 0, rate = FULL, stops = false, isGame = false, seen = 0, time = 0, before = 0, late = 0, asked = 0;

function next(now) {
  ask = requestAnimationFrame(next);
  const gap = now - before;
  before = now;
  if (rate === FULL && gap < 200) { // the device is slow when the pictures of the screen come late for some time, not only while the map loads
    seen += 1; time += gap;
    if (seen === LOOKED) { late = time / seen > 27 ? late + 1 : 0; if (late === 4) rate = HALF; seen = 0; time = 0; }
  }
  if (!isGame && now - last < 1000 / rate - 3) return;
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  for (const step of steps) step(dt);
}
const look = () => {
  const goes = steps.size > 0 && !stops;
  if (goes && !ask) { last = before = performance.now(); seen = time = 0; ask = requestAnimationFrame(next); }
  if (!goes && ask) { cancelAnimationFrame(ask); ask = 0; }
};
// Calls `step` with the seconds since the last time. Returns how to end it.
export function onBeat(step) { steps.add(step); look(); return () => { steps.delete(step); look(); }; }
export function holdBeat(on) { stops = on; look(); } // while nobody can see the map
export function playBeat(on) { isGame = on; } // in the game with every picture, as the map moves along

// A step that moved something asks for a new picture. Asked for from outside a picture, the map would only be drawn with every
// second picture of the screen, so the one who draws asks whether to go straight on.
export function askPicture({ invalidate }) { asked = performance.now(); invalidate(); }
export const goesOn = () => ask !== 0 && (isGame || rate === 60) && performance.now() - asked < 40;
