import { useEffect, useRef, useState } from "react";
import { edge, isIn, places, toEdge, toMetres } from "./places";
import { routeBetween } from "./routes";

const ROUGH = 120; // metres: a position less exact than this could be any building
const PATIENCE = 12000; // ms to wait for a better one
const BESIDE = 60; // metres around the campus that still count as being there

const farFrom = (at, place) => (place.ring ? (isIn(at, place.ring) ? 0 : toEdge(at, place.ring)) : Math.hypot(at[0] - place.at[0], at[1] - place.at[1]));
export const placeNear = (at) => places.reduce((best, p) => (farFrom(at, p) < farFrom(at, best) ? p : best));

// The collection points, the nearest on foot first: [{ place, metres }]
export const collectionsNear = (at) => places.filter((p) => p.collection)
  .map((place) => ({ place, metres: routeBetween(at, place.id).metres })).sort((a, b) => a.metres - b.metres);

const PROBLEMS = {
  1: "Your location is blocked. Allow it for this site in your browser's settings.",
  2: "Your phone or laptop could not find where you are.",
  3: "Finding where you are took too long. Try again.",
};

// Where the person is on the map, in metres, only after they asked for it. It never leaves the device.
// Returns [point or null, locate]. `locate` gives the first point, or fails with a reason to show.
export function useHere() {
  const [here, setHere] = useState(null);
  const watch = useRef(null);
  const stop = () => {
    if (watch.current === null) return;
    navigator.geolocation.clearWatch(watch.current.id);
    clearTimeout(watch.current.timer);
    watch.current = null;
  };
  useEffect(() => stop, []);

  const locate = () => new Promise((found, failed) => {
    stop();
    if (!navigator.geolocation) { failed(new Error(PROBLEMS[2])); return; }
    const giveUp = (reason) => { stop(); setHere(null); failed(new Error(reason)); };
    const own = { timer: setTimeout(() => giveUp("Your location is not exact enough here. Choose a place instead."), PATIENCE) };
    watch.current = own;
    own.id = navigator.geolocation.watchPosition(({ coords }) => {
      if (watch.current !== own || coords.accuracy > ROUGH) return;
      const at = toMetres([coords.longitude, coords.latitude]);
      if (!isIn(at, edge.ring) && toEdge(at, edge.ring) > BESIDE) { giveUp("You don't seem to be on campus right now."); return; }
      clearTimeout(own.timer);
      setHere(at);
      found(at); // only the first one counts
    }, ({ code }) => { if (watch.current === own && code !== 3) giveUp(PROBLEMS[code] || PROBLEMS[2]); },
    { enableHighAccuracy: true, maximumAge: 10000, timeout: PATIENCE });
  });
  return [here, locate];
}
