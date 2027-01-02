// Builds src/campus/railways.geo.json, the railway and the metro line beside the campus:
//   node scripts/campus/build-railways.mjs
// The lines and the station come from OpenStreetMap as they are; only what is far from the campus is left out.
import { readFileSync, writeFileSync } from "node:fs";
import { makeProjection } from "../../src/campus/projection.js";

const OUT = new URL("../../src/campus/railways.geo.json", import.meta.url);
const { origin, features: campus } = JSON.parse(readFileSync(new URL("../../src/campus/campus.geo.json", import.meta.url), "utf8"));
const { toMetres, toLonLat } = makeProjection(origin);
const FAR = 1060; // metres from the middle of the campus
// The four main tracks of the railway and the two of the metro's Violet Line. Each way is drawn in the direction its trains run.
const TRACKS = { rail: [1313258992, 1313258994, 143711932, 188594014], metro: [191231985, 610024718] };
const STATIONS = [9597709831, 9597709830]; // where the names of the two stations stand: Harkesh Nagar Okhla and Govind Puri
// The ways from the gates to the entrances of the stations, along the roads and paths of OpenStreetMap
const ROUTES = [{ gate: "gate-1", to: 6769351761 }, { gate: "faculty-gate", to: 6769351761 }, { gate: "east-gate", to: 13051305293 }];
const AREA = "28.5385,77.2600,28.5505,77.2800";

const ids = Object.values(TRACKS).flat();
const res = await fetch("https://overpass-api.de/api/interpreter", {
  method: "POST",
  headers: { "User-Agent": "campus-map-builder/1.0", "Content-Type": "application/x-www-form-urlencoded" },
  body: new URLSearchParams({ data: `[out:json][timeout:60];(way(id:${ids.join()});node(id:${STATIONS.join()})->.s;.s;node(around.s:150)[railway=subway_entrance];way(${AREA})[highway];);out geom;` }),
});
if (!res.ok) throw new Error(`Overpass answered ${res.status}`);
const { elements, osm3s, remark } = await res.json();
if (remark) throw new Error(remark);
const need = (id) => elements.find((e) => e.id === id) || (() => { throw new Error(`${id} is no longer in OpenStreetMap`); })();
const near = (p) => Math.hypot(...toMetres(p)) < FAR;

const features = Object.entries(TRACKS).flatMap(([kind, list]) => list.map((id) => {
  const line = need(id).geometry.map((p) => [p.lon, p.lat]);
  const first = line.findIndex(near), last = line.findLastIndex(near);
  const coordinates = line.slice(Math.max(0, first - 1), last + 2); // with one point more at each end, so that no piece is missing
  return { type: "Feature", id: `way/${id}`, properties: { kind }, geometry: { type: "LineString", coordinates } };
}));
// A station stands where OpenStreetMap has its name, and its entrances where they are mapped (without the lifts)
const stations = STATIONS.flatMap((id) => {
  const { lon, lat, tags: { name } } = need(id), doors = elements.filter((e) => e.tags?.railway === "subway_entrance" && e.tags.name?.startsWith(name) && !/Lift/.test(e.tags.name));
  if (!doors.length) throw new Error(`No entrance of ${name}`);
  return [{ type: "Feature", id: `node/${id}`, properties: { kind: "station", name }, geometry: { type: "Point", coordinates: [lon, lat] } },
    ...doors.map((e) => ({ type: "Feature", id: `node/${e.id}`, properties: { kind: "entrance", name }, geometry: { type: "Point", coordinates: [e.lon, e.lat] } }))];
});

// --- The ways from the gates ---
const wall = campus.find((f) => f.properties.kind === "wall").geometry.coordinates[0].map(toMetres), apart = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const isIn = (p) => wall.reduce((is, b, i) => { const a = wall.at(i - 1); return (a[1] > p[1]) !== (b[1] > p[1]) && p[0] < ((b[0] - a[0]) * (p[1] - a[1])) / (b[1] - a[1]) + a[0] ? !is : is; }, false);
const toWall = (p) => Math.min(...wall.slice(1).map((b, i) => { const a = wall[i], x = b[0] - a[0], y = b[1] - a[1], u = Math.max(0, Math.min(1, ((p[0] - a[0]) * x + (p[1] - a[1]) * y) / (x * x + y * y || 1))); return apart([a[0] + x * u, a[1] + y * u], p); }));
const net = new Map();
for (const w of elements) {
  if (w.type !== "way" || !w.tags?.highway || w.tags.foot === "no" || w.tags.highway === "trunk") continue;
  w.nodes.forEach((n, i) => {
    const lonLat = [w.geometry[i].lon, w.geometry[i].lat], at = toMetres(lonLat);
    if (!net.has(n)) net.set(n, { at, lonLat, next: [] });
    if (!i) return;
    const before = net.get(w.nodes[i - 1]), middle = [(before.at[0] + at[0]) / 2, (before.at[1] + at[1]) / 2], long = apart(before.at, at);
    if (isIn(middle) && toWall(middle) > 6) return; // not through the campus
    const cost = long * (w.tags.access === "private" ? 3 : 1);
    before.next.push([n, cost, w]); net.get(n).next.push([w.nodes[i - 1], cost, w]);
  });
}
// The way along OpenStreetMap's lines from a gate to an entrance, as points in metres
function follow(gate, to) {
  const start = Number(campus.find((f) => f.properties.id === gate).properties.osm[0].split("/")[1]), door = need(to), end = toMetres([door.lon, door.lat]);
  const costs = new Map([[start, 0]]), from = new Map(), open = new Set([start]), at = (n) => net.get(n).at;
  while (open.size) {
    const now = [...open].reduce((a, b) => (costs.get(b) < costs.get(a) ? b : a));
    open.delete(now);
    for (const [n, cost, way] of net.get(now).next) if (costs.get(now) + cost < (costs.get(n) ?? Infinity)) { costs.set(n, costs.get(now) + cost); from.set(n, [now, way]); open.add(n); }
  }
  const close = [...costs].filter(([n]) => apart(at(n), end) < 40), score = ([n, cost]) => cost + 3 * apart(at(n), end);
  if (!close.length) throw new Error(`No way from ${gate} to ${door.tags.name}`);
  const last = close.reduce((a, b) => (score(b) < score(a) ? b : a))[0], points = [at(last)], osm = new Set();
  for (let n = last; from.has(n); n = from.get(n)[0]) { points.unshift(at(from.get(n)[0])); osm.add(`way/${from.get(n)[1].id}`); }
  console.log(`${gate} to ${door.tags.name}: ends ${Math.round(apart(at(last), end))} m before the entrance`);
  return { points: [...points, end], osm: [...osm] }; // OpenStreetMap ends some metres before the entrance; the last piece is straight on, an estimate
}
const [main, second, walk] = ROUTES.map((r) => follow(r.gate, r.to)), ways = [];
const add = (id, kind, points, osm, more) => ways.push({ type: "Feature", id, properties: { kind, osm, ...more }, geometry: { type: "LineString", coordinates: points.map((p) => toLonLat(p).map((n) => Number(n.toFixed(7)))) } });
const longOf = (list) => list.slice(1).reduce((sum, p, i) => sum + apart(p, list[i]), 0);

// The road to Govind Puri begins at North Gate. From Gate 1 OpenStreetMap only has the road inside the wall to there, but the
// project owner says that the cabs leave through Gate 1. So a short link outside the wall joins the two: an estimate.
const road = main.points.slice(2), gateAt = main.points[0], LINK = 165; // metres along the road, from North Gate to where they meet
let i = 0, gone = 0;
while (gone + apart(road[i], road[i + 1]) < LINK) { gone += apart(road[i], road[i + 1]); i += 1; }
const k = (LINK - gone) / apart(road[i], road[i + 1]), t = [0, 1].map((n) => (road[i + 1][n] - road[i][n]) / apart(road[i], road[i + 1])), meet = [0, 1].map((n) => road[i][n] + (road[i + 1][n] - road[i][n]) * k);
const p0 = [gateAt[0] - 1, gateAt[1] - 15], p1 = [p0[0] - 2, p0[1] - 26], p2 = [meet[0] - t[0] * 45, meet[1] - t[1] * 45];
const bow = Array.from({ length: 21 }, (_, n) => { const u = n / 20, v = 1 - u; return [0, 1].map((q) => v ** 3 * p0[q] + 3 * v * v * u * p1[q] + 3 * v * u * u * p2[q] + u ** 3 * meet[q]); });
add("road from north-gate", "road", road, main.osm);
add("link from gate-1", "road", [gateAt, ...bow], [], { estimated: true });
const cabs = [gateAt, ...bow, ...road.slice(i + 1)];
add("drive", "drive", cabs, main.osm);
console.log(`gate-1 to Govind Puri: ${Math.round(longOf(cabs))} m, of these the first ${Math.round(longOf([gateAt, ...bow]))} m are an estimate`);
// The road from Faculty Gate runs into it
const isOn = (p) => road.findIndex((q) => apart(p, q) < 0.5), joins = second.points.findIndex((p) => isOn(p) >= 0), next = road[isOn(second.points[joins]) + 1], here = second.points[joins], far = apart(here, next);
add("road from faculty-gate", "road", [...second.points.slice(0, joins + 1), [0, 1].map((n) => here[n] + ((next[n] - here[n]) * Math.min(14, far)) / far)], second.osm);
console.log(`faculty-gate to Govind Puri: ${Math.round(longOf(second.points))} m`);
// To Harkesh Nagar Okhla only a footpath leads
add("footpath from east-gate", "walk", walk.points, walk.osm);
console.log(`east-gate to Harkesh Nagar Okhla: ${Math.round(longOf(walk.points))} m`);

writeFileSync(OUT, `{"type":"FeatureCollection","osmDate":"${osm3s.timestamp_osm_base}","attribution":"© OpenStreetMap contributors","features":[\n${[...features, ...stations, ...ways].map((f) => JSON.stringify(f)).join(",\n")}\n]}\n`);
console.log(`Wrote ${features.length} tracks, ${stations.filter((s) => s.properties.kind === "station").map((s) => s.properties.name).join(" and ")}`);
