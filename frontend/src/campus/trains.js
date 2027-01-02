// Trains on the railway and the metro beside the campus. Decoration, by chance: it is no timetable.
import { FADES, closestOn, metro, pointOn, railway, stations } from "./railways";

const between = (a, b) => a + Math.random() * (b - a);
export const LONG = { head: 21.5, car: 21.5, engine: 20, coach: 23.5 }, GAP = 0.7; // metres
export const RAIL = 0.62, DECK = 9.6; // how high the rails of the railway and of the metro lie
const KINDS = {
  rail: { cars: ["engine", ...Array(11).fill("coach")], fast: 17, pulls: 0.4, rests: [25, 150] },
  metro: { cars: ["head", "car", "car", "car", "car", "head"], fast: 15, pulls: 0.9, rests: [18, 50] },
};
const STANDS = [7, 12]; // seconds at the station

function newTrain(track) {
  const { cars, rests, fast } = KINDS[track.kind];
  let at = 0;
  const list = cars.map((kind, i) => { const middle = at + LONG[kind] / 2; at += LONG[kind] + GAP; return { kind, behind: middle, isBack: kind === "head" && i > 0, at: [0, 0], turn: 0, tip: 0, isOut: true }; });
  const inside = (s) => Math.hypot(...pointOn(track, s)) < FADES[track.kind][1];
  let from = 0, to = track.long; // where it comes into sight, and where it is gone
  while (from < track.long && !inside(from)) from += 5;
  while (to > from && !inside(to)) to -= 5;
  const stops = track.kind === "metro" ? stations.map((s) => closestOn(track, s.at) + at / 2).sort((a, b) => a - b) : []; // where its front is when it stands at each station
  return { track, cars: list, long: at, from, to: to + at, stops, next: 0, high: track.kind === "metro" ? DECK : RAIL, s: from, speed: fast, rests: between(...rests) * Math.random(), stands: 0 };
}
export const trains = [...railway, ...metro].map(newTrain);
const first = trains.find((t) => t.stops.length), here = closestOn(first.track, stations[0].at) + first.long / 2; // one stands at the nearest station when the map opens
Object.assign(first, { s: here, speed: 0, rests: 0, stands: 9, next: first.stops.indexOf(here) + 1 });

function place(t) {
  for (const c of t.cars) {
    const s = t.s - c.behind, half = LONG[c.kind] * 0.34, a = pointOn(t.track, s - half), b = pointOn(t.track, s + half);
    c.at = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
    c.turn = Math.atan2(b[1] - a[1], b[0] - a[0]) + (c.isBack ? Math.PI : 0);
    c.isOut = t.rests > 0 || Math.hypot(...c.at) > FADES[t.track.kind][1] + 15;
  }
}
trains.forEach(place);

export function runTrains(dt) {
  for (const t of trains) {
    const { fast, pulls, rests } = KINDS[t.track.kind];
    if (t.rests > 0) { t.rests -= dt; if (t.rests <= 0) Object.assign(t, { s: t.from, speed: fast, next: 0 }); else continue; }
    if (t.stands > 0) t.stands -= dt;
    else {
      const left = t.next < t.stops.length ? t.stops[t.next] - t.s : Infinity;
      if (left < 0.15) { Object.assign(t, { speed: 0, next: t.next + 1, stands: between(...STANDS) }); continue; }
      const most = Math.min(fast, Math.sqrt(2 * pulls * left) + 0.1); // brakes evenly up to the stop
      t.speed = Math.min(most, t.speed + pulls * dt);
      t.s += t.speed * dt;
      if (t.s > t.to) t.rests = between(...rests);
    }
    place(t);
  }
}
// The nearest carriage of a train to a point, and how far it is
export function nearestCar(t, p) {
  let best = null;
  for (const c of t.cars) if (!c.isOut) { const far = Math.hypot(c.at[0] - p[0], c.at[1] - p[1]); if (!best || far < best.far) best = { at: c.at, far }; }
  return best;
}
