// The campus in metres, ready to draw. Shared by the 2D and the 3D map, and free of any lost or found data.
import campus from "./campus.geo.json";
import { makeProjection } from "./projection";

export const { toMetres, toLonLat } = makeProjection(campus.origin);

// An exact spot is kept as "latitude,longitude"
export const spotToMetres = (text) => {
  const [lat, lon] = (text || "").split(",").map(Number);
  return lat && lon ? toMetres([lon, lat]) : null;
};
export const metresToSpot = (at) => toLonLat(at).reverse().map((n) => n.toFixed(6)).join(",");

const areaOf = (ring) => Math.abs(ring.slice(1).reduce((s, [x, y], i) => s + ring[i][0] * y - x * ring[i][1], 0)) / 2;
const boxOf = (points) => {
  const xs = points.map((p) => p[0]), ys = points.map((p) => p[1]);
  return { left: Math.min(...xs), right: Math.max(...xs), bottom: Math.min(...ys), top: Math.max(...ys) };
};

// Whether a point is so far from the box around a line that it is not within `metres` of it: quick, and asked first
const boxes = new WeakMap();
export function isFar(p, ring, metres) {
  let box = boxes.get(ring);
  if (!box) { box = boxOf(ring); boxes.set(ring, box); }
  return p[0] < box.left - metres || p[0] > box.right + metres || p[1] < box.bottom - metres || p[1] > box.top + metres;
}
// Plain loops, because the 3D map asks these two many thousand times
export function isIn(p, ring) {
  const x = p[0], y = p[1];
  let inside = false;
  for (let i = 1; i < ring.length; i += 1) {
    const a = ring[i - 1], b = ring[i];
    if ((a[1] > y) !== (b[1] > y) && x < ((b[0] - a[0]) * (y - a[1])) / (b[1] - a[1]) + a[0]) inside = !inside;
  }
  return inside;
}
export function toEdge(p, ring) {
  let least = Infinity;
  for (let i = 1; i < ring.length; i += 1) {
    const a = ring[i - 1], dx = ring[i][0] - a[0], dy = ring[i][1] - a[1], x = p[0] - a[0], y = p[1] - a[1];
    const t = Math.min(1, Math.max(0, (x * dx + y * dy) / (dx * dx + dy * dy || 1))), u = x - t * dx, v = y - t * dy;
    least = Math.min(least, u * u + v * v);
  }
  return Math.sqrt(least);
}

// The roomiest spot inside a shape, so a name sits on the building even when it is bent or has a courtyard
function middleOf(ring) {
  const box = boxOf(ring), cx = (box.left + box.right) / 2, cy = (box.bottom + box.top) / 2;
  let best = { at: [cx, cy], room: -Infinity };
  for (let x = box.left + 1; x < box.right; x += 2) {
    for (let y = box.bottom + 1; y < box.top; y += 2) {
      if (!isIn([x, y], ring)) continue;
      const room = toEdge([x, y], ring) - Math.hypot(x - cx, y - cy) * 0.12;
      if (room > best.room) best = { at: [x, y], room };
    }
  }
  return best.at;
}

// Puts an entrance on the nearest wall of its building: which wall of which ring, how far along it, and which way is out
function onWall(entrance, rings) {
  const p = toMetres(entrance.at);
  const walls = rings.flatMap((ring) => ring.slice(1).map((b, i) => {
    const a = ring[i], long = Math.hypot(b[0] - a[0], b[1] - a[1]), t = [(b[0] - a[0]) / long, (b[1] - a[1]) / long];
    const u = Math.min(long, Math.max(0, (p[0] - a[0]) * t[0] + (p[1] - a[1]) * t[1]));
    const at = [a[0] + t[0] * u, a[1] + t[1] * u], out = [t[1], -t[0]];
    return { ring, wall: i, along: u, at, out: isIn([at[0] + out[0] * 0.2, at[1] + out[1] * 0.2], ring) ? out.map((n) => -n) : out };
  }));
  const far = ({ at }) => Math.hypot(at[0] - p[0], at[1] - p[1]);
  return { ...entrance, ...walls.reduce((best, w) => (far(w) < far(best) ? w : best)) };
}

// At the faculty homes the lines of the roads in OpenStreetMap run so close to the walls that a road as wide as it is drawn here
// went into the building. These points of the roads are moved aside by 1 to 3.4 m, [from, to]; the buildings stay where they are.
const ASIDE = [
  [[-163.9, -235.5], [-160.6, -236.2]], [[-156.6, -200.2], [-153.3, -200.9]], // between the two
  [[-202.2, -220], [-203.6, -221]], [[-203.5, -217.4], [-205.6, -217.9]], [[-204.1, -213.7], [-206.5, -213.5]], [[-200.3, -173.1], [-202.7, -172.9]], // west of the new one
  [[-108.5, -238.5], [-105.6, -239]], [[-106.5, -225.4], [-103.6, -225.8]], [[-106, -222.2], [-103, -222.6]], [[-103.8, -208.7], [-102.6, -208.9]], // east of the old one
];
const beside = (p) => ASIDE.find(([from]) => Math.hypot(from[0] - p[0], from[1] - p[1]) < 0.4)?.[1] || p;

// One road goes straight past a corner of the Lecture Hall Complex, 0.4 m from its middle. It is led round it by these points.
const ROUND = { "path-1076323817": [[44.7, -138.5], [55.3, -148.3], [65.8, -154.1], [79.7, -157.8]] };
const withRound = (id, line) => (ROUND[id] ? [line[0], ...ROUND[id], ...line.slice(1)] : line);

const shapes = campus.features.map(({ id, properties, geometry }) => {
  if (geometry.type === "Point") {
    const at = toMetres(geometry.coordinates);
    return { ...properties, id, at, box: boxOf([at]) };
  }
  if (geometry.type === "LineString") return { ...properties, id, line: withRound(id, geometry.coordinates.map(toMetres).map(beside)) };
  const ring = geometry.coordinates[0].map(toMetres);
  const wing = properties.wing?.map(toMetres);
  return { ...properties, id, ring, wing, box: boxOf(ring), area: Math.round(areaOf(ring)), entrances: (properties.entrances || []).map((e) => onWall(e, wing ? [ring, wing] : [ring])) };
});

// Real heights are not published. A floor is taken as 3.9 m in halls and offices and 3.1 m in hostels and homes.
const FLOOR = { living: 3.1 };
export const heightOf = (place) => place.height || place.levels * (FLOOR[place.group] || 3.9);
// Widths are mostly not in OpenStreetMap: a campus lane is drawn 5 m wide and a footpath 2.2 m
export const widthOf = (path) => path.width ?? (path.kind === "footpath" ? 2.2 : 5);

export const wall = shapes.find((s) => s.kind === "wall");
export const neighbour = shapes.find((s) => s.kind === "neighbour");
export const paths = shapes.filter((s) => s.line);

// OpenStreetMap ends some roads at a gate, and another one goes on outside. The first one is led on through the gate, so that it
// does not end in a loop in front of it.
for (const { osm } of shapes.filter((s) => s.kind === "gate" && s.osm)) {
  const node = Number(osm[0].split("/")[1]), own = paths.find((p) => !p.outside && p.kind === "road" && [p.nodes[0], p.nodes.at(-1)].includes(node)), next = paths.find((p) => p.outside && p.kind === "road" && [p.nodes[0], p.nodes.at(-1)].includes(node));
  if (!own || !next) continue;
  const n = next.nodes[0] === node ? 1 : next.nodes.length - 2, isFirst = own.nodes[0] === node;
  own.line = isFirst ? [next.line[n], ...own.line] : [...own.line, next.line[n]];
  own.nodes = isFirst ? [next.nodes[n], ...own.nodes] : [...own.nodes, next.nodes[n]];
}

// OpenStreetMap draws a bend with a few straight pieces. Every such corner is rounded here, for the maps and for all who move on
// them. Where ways meet nothing is changed. `plain` keeps the line as it was.
const meets = new Map();
for (const p of paths) for (const q of p.line) { const key = q.map((v) => v.toFixed(2)).join(); meets.set(key, (meets.get(key) || 0) + 1); }
for (const p of paths) {
  if (p.door || p.stairs) continue;
  const reach = p.kind === "road" ? 8 : 3, { line } = p;
  p.plain = line;
  p.line = line.flatMap((q, i) => {
    const a = line[i - 1], b = line[i + 1];
    if (!a || !b || meets.get(q.map((v) => v.toFixed(2)).join()) > 1) return [q];
    const before = Math.hypot(q[0] - a[0], q[1] - a[1]), after = Math.hypot(b[0] - q[0], b[1] - q[1]), turn = Math.abs(Math.atan2((q[0] - a[0]) * (b[1] - q[1]) - (q[1] - a[1]) * (b[0] - q[0]), (q[0] - a[0]) * (b[0] - q[0]) + (q[1] - a[1]) * (b[1] - q[1])));
    if (turn < 0.05) return [q];
    const u = Math.min(reach, before * 0.49) / before, v = Math.min(reach, after * 0.49) / after, steps = Math.max(2, Math.ceil(turn / 0.13));
    return Array.from({ length: steps + 1 }, (_, n) => { const w = n / steps, k = [(1 - w) ** 2 * u, w * w * v]; return [0, 1].map((c) => q[c] + (a[c] - q[c]) * k[0] + (b[c] - q[c]) * k[1]); });
  });
}

// Roads through a gate lead far out of the campus; the others belong inside it
const isWayOut = (path) => path.line.some((p) => !isIn(p, wall.ring) && toEdge(p, wall.ring) > 7);
const inside = paths.filter((p) => !p.outside && !isWayOut(p));
// The Lecture Hall Parking lies between its road and the wall, as the project owner says: the road there, going north with the
// parking on the left, and how far from the middle of the road it reaches. Lengths and depth are estimates.
export const roadParking = { lines: [[[70.6, -76], [78, -46]], [[78.9, -38.5], [79.6, -24]]], reach: 10.4 };
const leftOf = ([a, b], far) => { const long = Math.hypot(b[0] - a[0], b[1] - a[1]), n = [-(b[1] - a[1]) / long, (b[0] - a[0]) / long]; return [a, b].map((p) => [p[0] + n[0] * far, p[1] + n[1] * far]); };
const parkingRims = [...roadParking.lines.map((line) => leftOf(line, roadParking.reach - 2)), leftOf([[201.6, 146.5], [192.8, 133.4]], 6.2)]; // and a row of the Hostel Parking
// OpenStreetMap's wall cuts through a few campus roads. The land is drawn a little wider there, so that every road and the parking lie on it.
const edgeRing = (() => {
  const ring = wall.ring, turn = ring.slice(1).reduce((s, [x, y], i) => s + ring[i][0] * y - x * ring[i][1], 0) > 0 ? 1 : -1;
  const out = [];
  ring.slice(1).forEach((b, i) => {
    const a = ring[i], long = Math.hypot(b[0] - a[0], b[1] - a[1]), t = [(b[0] - a[0]) / long, (b[1] - a[1]) / long], n = [t[1] * turn, -t[0] * turn];
    const steps = Math.ceil(long / 2);
    for (let k = 0; k <= steps; k += 1) {
      const p = [a[0] + (t[0] * long * k) / steps, a[1] + (t[1] * long * k) / steps];
      let push = 0;
      for (let s = 0; s <= 10; s += 0.25) {
        const q = [p[0] + n[0] * s, p[1] + n[1] * s];
        if (inside.some((road) => !isFar(q, road.line, widthOf(road) / 2 + 1.8) && toEdge(q, road.line) < widthOf(road) / 2 + 1.8)) push = s + 0.25;
      }
      if (parkingRims.some((rim) => !isFar(p, rim, 21))) for (let s = 0; s <= 18; s += 0.25) if (parkingRims.some((rim) => toEdge([p[0] + n[0] * s, p[1] + n[1] * s], rim) < 2.9)) push = Math.max(push, s + 0.25);
      out.push([p[0] + n[0] * push, p[1] + n[1] * push]);
    }
  });
  // At inner corners the widened sides cross: cut off the small loop behind the crossing
  for (let i = 1; i < out.length; i += 1) {
    for (let j = Math.min(out.length - 1, i + 14); j > i + 1; j -= 1) {
      const [p, q, r, s] = [out[i - 1], out[i], out[j - 1], out[j]], ux = q[0] - p[0], uy = q[1] - p[1], vx = s[0] - r[0], vy = s[1] - r[1], d = ux * vy - uy * vx;
      const k = ((r[0] - p[0]) * vy - (r[1] - p[1]) * vx) / d, m = ((r[0] - p[0]) * uy - (r[1] - p[1]) * ux) / d;
      if (!(k > 0 && k < 1 && m > 0 && m < 1)) continue;
      out.splice(i, j - i, [p[0] + ux * k, p[1] + uy * k]);
      break;
    }
  }
  // Without the points that change nothing
  const kept = [out[0]];
  for (let i = 1, from = 0; i < out.length; i += 1) {
    if (i === out.length - 1) { kept.push(out[0]); break; }
    if (out.slice(from + 1, i + 1).some((p) => toEdge(p, [out[from], out[i + 1]]) > 0.15)) { kept.push(out[i]); from = i; }
  }
  return kept;
})();
export const edge = { ring: edgeRing, box: boxOf(edgeRing) };
// Where a road leaves the campus: the piece of the edge it crosses, with the land on its left. The 3D map ends the road there.
const crossing = (path) => {
  const i = edgeRing.slice(1).findIndex((b, n) => path.line.slice(1).some((q, k) => {
    const a = edgeRing[n], p = path.line[k], side = (u, v, w) => (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0]);
    return side(a, b, p) * side(a, b, q) < 1e-6 && side(p, q, a) * side(p, q, b) < 1e-6; // a gate may be a corner of the wall itself
  }));
  if (i < 0) return null;
  const [a, b] = [edgeRing[i], edgeRing[i + 1]], long = Math.hypot(b[0] - a[0], b[1] - a[1]), n = [-(b[1] - a[1]) / long, (b[0] - a[0]) / long];
  return isIn([(a[0] + b[0]) / 2 + n[0] * 0.05, (a[1] + b[1]) / 2 + n[1] * 0.05], edgeRing) ? [a, b] : [b, a];
};
export const waysOut = new Map(paths.filter((p) => !p.outside && isWayOut(p)).map((p) => [p, crossing(p)]));
export const places = shapes.filter((s) => s.name && s !== neighbour)
  .map((s) => (s.ring ? { ...s, at: middleOf(s.ring) } : s));
export const placeById = new Map(places.map((p) => [p.id, p]));
export const { osmDate, attribution, sources } = campus;

const plain = (s) => s.toLowerCase().replace(/&/g, "and").replace(/[^a-z0-9]+/g, " ").trim();
export function findPlaces(text) {
  const words = plain(text).split(" ").filter(Boolean);
  if (!words.length) return places;
  return places.filter((p) => {
    const names = plain([p.name, ...p.also].join(" ")).split(" ");
    return words.every((w) => names.some((n) => n.startsWith(w)));
  });
}
