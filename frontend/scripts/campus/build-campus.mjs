// Builds src/campus/campus.geo.json, the one set of map data shared by the 2D and 3D campus maps.
//   node scripts/campus/build-campus.mjs           rebuild from the saved OpenStreetMap copy
//   node scripts/campus/build-campus.mjs --fetch   first get a fresh copy through the Overpass API
// Names, floors and estimated shapes come from places.json. Nothing is moved, smoothed or invented here.
import { readFileSync, writeFileSync } from "node:fs";
import { makeProjection } from "../../src/campus/projection.js";

const here = (name) => new URL(name, import.meta.url);
const COPY = here("./osm-copy.json");
const OUT = here("../../src/campus/campus.geo.json");
const NAMES = here("../../src/campus/place-names.json");
const BACKEND_NAMES = here("../../../backend/campus_places.py");
const WALL = "way/220356974";
const NEIGHBOUR = "way/287001367"; // G. B. Pant Polytechnic, which the campus wraps around
const NEAR_WALL = 35; // metres of outside road kept, so that the gates lead somewhere

const QUERY = `[out:json][timeout:60];
(way(28.5425,77.2688,28.5498,77.2755)[~"^(highway|building|leisure|amenity|landuse|barrier|shop)$"~"."];
 way(id:228747534,461947251);
 node(28.5425,77.2688,28.5498,77.2755)[~"^(barrier|amenity|entrance)$"~"."];);
out meta geom;`;

async function fetchCopy() {
  const res = await fetch("https://overpass-api.de/api/interpreter", {
    method: "POST",
    headers: { "User-Agent": "campus-map-builder/1.0", "Content-Type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({ data: QUERY }),
  });
  if (!res.ok) throw new Error(`Overpass answered ${res.status}`);
  const data = await res.json();
  if (data.remark) throw new Error(data.remark);
  const elements = data.elements.map((e) => ({
    type: e.type, id: e.id, edited: e.timestamp?.slice(0, 10), tags: e.tags || {},
    ...(e.type === "node" ? { at: [e.lon, e.lat] } : { nodes: e.nodes, line: e.geometry.map((p) => [p.lon, p.lat]) }),
  }));
  writeFileSync(COPY, JSON.stringify({ taken: data.osm3s.timestamp_osm_base, licence: "ODbL, (c) OpenStreetMap contributors", elements }));
  console.log(`Saved ${elements.length} OpenStreetMap shapes`);
}

if (process.argv.includes("--fetch")) await fetchCopy();

const copy = JSON.parse(readFileSync(COPY, "utf8"));
const { places, sources, paths, ignore } = JSON.parse(readFileSync(here("./places.json"), "utf8"));
const byRef = new Map(copy.elements.map((e) => [`${e.type}/${e.id}`, e]));
const need = (ref) => byRef.get(ref) || (() => { throw new Error(`${ref} is no longer in OpenStreetMap: check places.json`); })();

const wall = need(WALL).line;
const lons = wall.map((p) => p[0]), lats = wall.map((p) => p[1]);
const round = (n) => Number(n.toFixed(7));
const origin = [round((Math.min(...lons) + Math.max(...lons)) / 2), round((Math.min(...lats) + Math.max(...lats)) / 2)];
const { toMetres, toLonLat } = makeProjection(origin);
const wallM = wall.map(toMetres);

const isInside = ([x, y]) => wallM.slice(1).reduce((inside, [x2, y2], i) => {
  const [x1, y1] = wallM[i];
  return (y1 > y) !== (y2 > y) && x < ((x2 - x1) * (y - y1)) / (y2 - y1) + x1 ? !inside : inside;
}, false);
const toSegment = ([x, y], [x1, y1], [x2, y2]) => {
  const dx = x2 - x1, dy = y2 - y1;
  const t = Math.min(1, Math.max(0, ((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy || 1)));
  return Math.hypot(x - x1 - t * dx, y - y1 - t * dy);
};
const nearCampus = (p) => isInside(p) || wallM.slice(1).some((b, i) => toSegment(p, wallM[i], b) < NEAR_WALL);
const feature = (geometry, properties) => ({ type: "Feature", id: properties.id, properties, geometry });

// An outline may be stored as several lines: join them end to end into one closed ring
function outline(ways, id) {
  const left = ways.map((w) => w.line.map((p, i) => ({ p, node: w.nodes[i] })));
  let ring = left.shift();
  while (left.length) {
    const end = ring.at(-1).node, k = left.findIndex((l) => l[0].node === end || l.at(-1).node === end);
    if (k < 0) break;
    const [next] = left.splice(k, 1);
    ring = ring.concat((next[0].node === end ? next : next.reverse()).slice(1));
  }
  if (left.length || ring[0].node !== ring.at(-1).node) throw new Error(`${id} is not one closed shape`);
  return ring.map((c) => c.p);
}

function estimatedShape(shape) {
  if (shape.type === "rectangle") {
    const [cx, cy] = toMetres(shape.centre), b = (shape.bearing * Math.PI) / 180;
    const along = [Math.sin(b) * shape.length / 2, Math.cos(b) * shape.length / 2];
    const across = [Math.cos(b) * shape.width / 2, -Math.sin(b) * shape.width / 2];
    return [[1, 1], [1, -1], [-1, -1], [-1, 1], [1, 1]]
      .map(([s, t]) => toLonLat([cx + s * along[0] + t * across[0], cy + s * along[1] + t * across[1]]).map(round));
  }
  // "notch": the four-sided gap in a neighbouring outline, closed by the corner opposite its deepest point
  const line = need(shape.way).line.slice(0, -1), m = line.map(toMetres), n = m.length;
  const area = m.reduce((s, [x, y], i) => s + x * m[(i + 1) % n][1] - m[(i + 1) % n][0] * y, 0);
  const notches = m.flatMap((p, i) => {
    const a = m[(i - 1 + n) % n], b = m[(i + 1) % n];
    const turn = (p[0] - a[0]) * (b[1] - p[1]) - (p[1] - a[1]) * (b[0] - p[0]);
    const size = Math.hypot(a[0] - b[0], a[1] - b[1]);
    return turn * area < 0 && size < shape.metres * 1.5 ? [{ i, turn: Math.abs(turn) }] : [];
  }).sort((p, q) => q.turn - p.turn);
  if (!notches.length) throw new Error(`No gap left in ${shape.way}`);
  const { i } = notches[0], a = line[(i - 1 + n) % n], p = line[i], b = line[(i + 1) % n];
  return [a, p, b, [round(a[0] + b[0] - p[0]), round(a[1] + b[1] - p[1])], a];
}

const features = [feature({ type: "Polygon", coordinates: [wall] }, { id: "campus-wall", kind: "wall", osm: [WALL] })];
// `wing`: a part of a building that OpenStreetMap does not have, drawn beside its outline
for (const { osm, shape, shapeFrom, wing, ...place } of places) {
  delete place.words; // only for reading written locations, see below
  const found = (osm || []).map(need);
  let geometry;
  if (shape?.type === "point") geometry = { type: "Point", coordinates: shape.at };
  else if (shape?.type === "outline") geometry = { type: "Polygon", coordinates: [shape.points] }; // drawn by the project owner
  else if (!found.length) geometry = { type: "Polygon", coordinates: [estimatedShape(shape)] };
  else if (found[0].at) geometry = { type: "Point", coordinates: found[0].at };
  else geometry = { type: "Polygon", coordinates: [outline(found, place.id)] };
  features.push(feature(geometry, {
    ...place, ...(wing && { wing: estimatedShape(wing), wingFrom: wing.from }), ...(osm && { osm }), shapeFrom: shapeFrom || "osm",
    ...(found[0] && { osmName: found[0].tags.name, osmEdited: found[0].edited }),
  }));
}

// Roads and footpaths: on campus, plus a short piece outside the gates
const FOOT = new Set(["footway", "pedestrian", "path", "steps"]);
for (const e of copy.elements.filter((w) => w.type === "way" && w.tags.highway)) {
  const m = e.line.map(toMetres);
  let run = [], part = 0;
  const flush = () => {
    if (run.length > 1) {
      features.push(feature({ type: "LineString", coordinates: run.map((i) => e.line[i]) }, {
        id: `path-${e.id}${part ? `-${part}` : ""}`, kind: FOOT.has(e.tags.highway) || e.tags.motor_vehicle === "no" ? "footpath" : "road",
        outside: run.filter((i) => isInside(m[i])).length < run.length * 0.3,
        ...(e.tags.width && { width: Number(e.tags.width) }), osm: [`way/${e.id}`], nodes: run.map((i) => e.nodes[i]),
      }));
      part += 1;
    }
    run = [];
  };
  m.forEach((p, i) => { if (nearCampus(p)) run.push(i); else flush(); });
  flush();
}
// Roads and paths that OpenStreetMap does not have: each point is a node of a road ("way/…", its number), a place, or [longitude, latitude]
for (const { id, kind, from, door, stairs, at } of paths) {
  const line = at.map(([ref, i]) => (typeof ref === "number" ? [ref, i] : i === undefined ? places.find((p) => p.id === ref).shape.at : need(ref).line[i]));
  features.push(feature({ type: "LineString", coordinates: line }, { id, kind, from, ...(door && { door }), ...(stairs && { stairs }), nodes: at.map(([ref, i]) => (typeof ref === "number" ? `${ref} ${i}` : i === undefined ? ref : need(ref).nodes[i])) }));
}
features.push(feature({ type: "Polygon", coordinates: [need(NEIGHBOUR).line] }, { id: "gb-pant-polytechnic", name: "G. B. Pant Polytechnic", kind: "neighbour", osm: [NEIGHBOUR] }));

// The names alone, for reading written locations: `terms` are [words, place id], the longest first. Words that two places
// share are left out, and a term without a place is skipped over ("ground floor" is not the football ground).
const plain = (s) => s.toLowerCase().replace(/&/g, " and ").replace(/[^a-z0-9]+/g, " ").trim();
const words = new Map(places.map((p) => [p.id, p.words]));
const owners = new Map(ignore.map((t) => [plain(t), new Set([null])]));
for (const p of places) for (const t of [p.name, ...p.also, ...(words.get(p.id) || [])].map(plain)) owners.set(t, (owners.get(t) || new Set()).add(p.id));
const terms = [...owners].filter(([, ids]) => ids.size === 1).map(([t, ids]) => [t, [...ids][0]]).sort((a, b) => b[0].length - a[0].length || (a[0] < b[0] ? -1 : 1));
const named = places.map(({ id, name, group, kind, collection }) => ({ id, name, group, kind, ...(collection && { collection }) }));
const rows = (list) => list.map((r) => `  ${JSON.stringify(r)}`).join(",\n");
writeFileSync(NAMES, `{\n"places": [\n${rows(named)}\n],\n"terms": [\n${rows(terms)}\n]\n}\n`);
writeFileSync(BACKEND_NAMES, `"""Made by frontend/scripts/campus/build-campus.mjs from places.json. Do not edit here."""\nPLACES = [\n${rows(named)},\n]\nTERMS = [\n${rows(terms).replace(/null/g, "None")},\n]\n`);

const ids = features.map((f) => f.id);
if (new Set(ids).size !== ids.length) throw new Error("Two places share an id");
writeFileSync(OUT, `${JSON.stringify({ type: "FeatureCollection", origin, osmDate: copy.taken, attribution: "© OpenStreetMap contributors", sources, features: [] }).slice(0, -3)}[\n${features.map((f) => JSON.stringify(f)).join(",\n")}\n]}\n`);
console.log(`Wrote ${features.length} features: ${places.length} places, ${features.filter((f) => f.properties.nodes).length} roads and paths`);
