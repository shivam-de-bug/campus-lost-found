// What one hears of the vehicles around the player in the game: which are near, how fast they go and on which side they are
import { setEngines } from "./sound";
import { crowd } from "./traffic";
import { nearestCar, trains } from "./trains";

const FAR = 42, MOST = 5;
const SOUND = { car: "car", cab: "car", auto: "auto", motorbike: "motorbike", rider: "motorbike", cycle: "cycle", sweeper: "car" };
const HEARD = { rail: ["train", 200], metro: ["metro", 270] }; // trains are heard softly from far away
let last = 0;
export function listen(game, camera) {
  const now = performance.now();
  if (now - last < 90) return;
  last = now;
  const { me, view, live } = game, e = camera.matrixWorld.elements, near = [];
  const hear = (id, kind, at, speed, own) => {
    const x = at[0] - me.at[0], y = at[1] - me.at[1], far = Math.hypot(x, y);
    if (SOUND[kind] && far < FAR) near.push({ id, kind: SOUND[kind], speed: Math.abs(speed), far, loud: own ? 0.42 : (1 - far / FAR) / (1 + (far / 7) ** 2), pan: own ? 0 : ((x * e[0] - y * e[2]) / Math.max(far, 4)) * 0.8 });
  };
  if (view.ride !== "foot") hear("me", view.ride, me.at, me.speed, true);
  crowd.list.forEach((m, i) => { if (m.size > 0.5) hear(i, m.kind, m.at, m.speed); });
  if (live) for (const [id, o] of live.others) hear(`o${id}`, o.ride, o.at, o.fast || 0);
  let train = null;
  for (const t of trains) {
    const [kind, reach] = HEARD[t.track.kind], car = t.speed > 0.5 && t.rests <= 0 && nearestCar(t, me.at);
    if (!car || car.far > reach) continue;
    const loud = (1 - car.far / reach) ** 1.4 * 0.5, x = car.at[0] - me.at[0], y = car.at[1] - me.at[1];
    if (!train || loud > train.loud) train = { id: `train ${t.track.id}`, kind, speed: t.speed * 0.4, far: car.far, loud, pan: ((x * e[0] - y * e[2]) / car.far) * 0.7 };
  }
  setEngines([...near.sort((a, b) => a.far - b.far).slice(0, MOST), ...(train ? [train] : [])]);
}
