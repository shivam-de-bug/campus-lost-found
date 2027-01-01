// Whether people, vehicles and animals move about the map. Somebody whose device asks for less motion starts with a still map;
// what anybody chooses with the button is remembered on their device.
import { useSyncExternalStore } from "react";

const SAVED = "campus-moves", listeners = new Set();
const first = () => {
  try { const saved = localStorage.getItem(SAVED); if (saved) return saved === "yes"; } catch { /* not remembered */ }
  return !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
};
let moves;
const read = () => (moves ??= first());
const subscribe = (f) => { listeners.add(f); return () => listeners.delete(f); };
export const useMoves = () => useSyncExternalStore(subscribe, read);
export function toggleMoves() {
  moves = !read();
  try { localStorage.setItem(SAVED, moves ? "yes" : "no"); } catch { /* then it lasts for this visit */ }
  listeners.forEach((f) => f());
}
