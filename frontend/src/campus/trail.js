// The places a person went to, and what was found there and on the way
import { placeIdOf } from "../utils/places";
import { farFrom } from "./here";
import { placeById, spotToMetres, toEdge } from "./places";
import { routeBetween } from "./routes";

const BESIDE = 30; // metres from the way that still count as on it
export const SINCE = [["today", "Today", 0], ["days", "3 days", 2], ["week", "Week", 6], ["any", "Any time", null]];

// Walks through the places in this order: { line, metres }
export function trailRoute(ids) {
  const parts = ids.slice(1).map((id, i) => routeBetween(ids[i], id));
  return parts.length ? { line: parts.flatMap((p) => p.line), metres: parts.reduce((sum, p) => sum + p.metres, 0) } : null;
}

const dense = (line) => line.slice(1).flatMap((b, i) => {
  const a = line[i], steps = Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / 5));
  return Array.from({ length: steps + 1 }, (_, n) => [a[0] + ((b[0] - a[0]) * n) / steps, a[1] + ((b[1] - a[1]) * n) / steps]);
});

// Found items only: { there: at the places themselves, along: beside the way }
export function foundOnTrail(items, ids, route, since) {
  const days = SINCE.find(([id]) => id === since)[2], from = new Date();
  from.setHours(0, 0, 0, 0);
  const start = days === null ? 0 : from.getTime() / 1000 - days * 86400, there = [], along = [], steps = route ? dense(route.line) : [], near = new Map();
  for (const item of items) {
    if (item.status === "lost" || (item.timestamp || 0) < start) continue;
    const id = placeIdOf(item), spot = spotToMetres(item.spot);
    if (ids.includes(id)) there.push(item);
    else if (spot && route) { if (toEdge(spot, route.line) <= BESIDE) along.push(item); }
    else if (id && route) {
      if (!near.has(id)) near.set(id, steps.some((p) => farFrom(p, placeById.get(id)) <= BESIDE / 2));
      if (near.get(id)) along.push(item);
    }
  }
  const newest = (a, b) => b.timestamp - a.timestamp;
  return { there: there.sort(newest), along: along.sort(newest) };
}
