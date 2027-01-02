// Students at the kiosks: they order at the counter, stand with a cup of tea or coffee, and come back for another. Made up, like
// all who move on the map.
import { kiosks } from "./kiosks";
import { addGame, person, raise, run } from "./players";
import { surfaceAt } from "./surface";

const weak = navigator.hardwareConcurrency <= 4 || navigator.deviceMemory <= 4;
const between = (a, b) => a + Math.random() * (b - a);
const SIP = -0.42, HOLD = -0.24; // only the right arm is lifted

for (const k of kiosks) {
  const free = k.stands.map((s) => ({ at: k.at(...s.spot), to: k.at(...s.to) })), lane = k.id === "tapri" ? 0.75 : -0.15;
  const count = Math.min(weak ? 1 : 3, k.counter.length, free.length - 1);
  for (let i = 0; i < count; i += 1) {
    const desk = k.at(k.counter[i], lane), seller = k.at(k.counter[i], -3);
    const p = person(desk, Math.random(), { look: `person ${(i + kiosks.indexOf(k)) % 4}`, gear: "cup", s: 0, holds: i > 0 });
    let stand = i > 0 ? free.shift() : null, t = between(4, 16);
    if (stand) p.at = [...stand.at];
    addGame((dt) => {
      const to = stand?.at || desk, isThere = Math.hypot(p.at[0] - to[0], p.at[1] - to[1]) < 0.15;
      run(p, to, dt, 1.25, stand?.to || seller);
      p.high += (surfaceAt(p.at) - p.high) * (1 - Math.exp(-dt * 10));
      raise(p, !p.holds ? (isThere && t < 1.4 ? HOLD : 0) : isThere && Math.sin(t * 0.9) > 0.55 ? SIP : HOLD, dt * 0.35);
      if (!isThere) return;
      t -= dt;
      if (t > 0) return;
      if (stand) { free.push(stand); stand = null; p.holds = false; t = between(4, 7); } else if (free.length) { stand = free.shift(); p.holds = true; t = between(14, 30); }
    });
  }
}
