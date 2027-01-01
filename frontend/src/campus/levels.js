// How high the ground lies, in metres. OpenStreetMap has no heights. The project owner says that the campus climbs steeply
// from its front (Gate 1, the sports area) to its back (the road along the east wall), that the hostels stand well above the
// road past the courts, and that the sports area lies below that road. The metres are estimates.
import { isIn, paths, placeById, places, toEdge, widthOf } from "./places";
import { duct, generatorYard, rocky, seatsTop } from "./yards";

const BACK = { path: "path-162065990", points: 20, high: 6, reach: 120 }; // the back road, and how far from it the ground comes down
const HOSTELS = ["girls-hostel", "old-boys-hostel", "new-boys-hostel"], RAISED = 2; // above the slope around them
const SUNK = 1.8, SUNK_COURTS = 1.2, GENTLE = 9; // the sports area, below the slope around it. The tennis courts have a road right beside them, so they go down gently from it instead of by a bank.
const VERGE = 2.2; // level ground beside a road or path, wider than one piece of the ground's mesh so that no bank cuts into the road
const SHELF = 1.6; // level ground around a building or court, before the bank begins

// The smallest outline without dents around some shapes, so that courtyards and gaps between courts lie level too
function around(rings) {
  const points = rings.flatMap((r) => r.slice(1)).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const half = (list) => list.reduce((out, p) => {
    const bends = () => { const [a, b] = out.slice(-2); return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) <= 0; };
    while (out.length > 1 && bends()) out.pop();
    return [...out, p];
  }, []);
  const low = half(points), high = half([...points].reverse());
  return [...low.slice(0, -1), ...high];
}
const ringsOf = (...ids) => ids.map((id) => placeById.get(id)?.ring).filter(Boolean);
const sidesOf = (line, half = 0) => line.slice(1).map(([x, y], i) => ({ x: line[i][0], y: line[i][1], dx: x - line[i][0], dy: y - line[i][1], half }));
function far(p, sides) {
  let least = Infinity;
  for (let i = 0; i < sides.length; i += 1) {
    const s = sides[i], x = p[0] - s.x, y = p[1] - s.y, t = Math.min(1, Math.max(0, (x * s.dx + y * s.dy) / (s.dx * s.dx + s.dy * s.dy || 1)));
    const u = x - t * s.dx, v = y - t * s.dy;
    least = Math.min(least, Math.sqrt(u * u + v * v) - s.half);
  }
  return least;
}
const ease = (k) => k * k * (3 - 2 * k);

// The slope of the whole campus, which the roads follow
const back = sidesOf(paths.find((p) => p.id === BACK.path)?.line.slice(0, BACK.points) || []);
const even = (p) => (back.length ? BACK.high * (1 - ease(Math.min(1, far(p, back) / BACK.reach))) : 0);

// The road between the New and the Old Boys Hostel goes down steeply to the courts, as the project owner says
const RAMP = { path: "path-1061973880", low: 1.7, from: 0.2, to: 0.92, reach: 18 };
const ramp = sidesOf(paths.find((p) => p.id === RAMP.path)?.line || []);
let rampLong = 0;
for (const s of ramp) { s.before = rampLong; s.long = Math.hypot(s.dx, s.dy); rampLong += s.long; }
const rampBox = ramp.length && [Math.min(...ramp.map((s) => Math.min(s.x, s.x + s.dx))), Math.min(...ramp.map((s) => Math.min(s.y, s.y + s.dy))), Math.max(...ramp.map((s) => Math.max(s.x, s.x + s.dx))), Math.max(...ramp.map((s) => Math.max(s.y, s.y + s.dy)))];
function hill(p) {
  const high = even(p), r = RAMP.reach;
  if (!rampBox || p[0] < rampBox[0] - r || p[1] < rampBox[1] - r || p[0] > rampBox[2] + r || p[1] > rampBox[3] + r) return high;
  let off = r, along = 0, near = p;
  for (const s of ramp) {
    const t = Math.min(1, Math.max(0, ((p[0] - s.x) * s.dx + (p[1] - s.y) * s.dy) / (s.long * s.long))), q = [s.x + t * s.dx, s.y + t * s.dy], d = Math.hypot(p[0] - q[0], p[1] - q[1]);
    if (d < off) { off = d; along = (s.before + t * s.long) / rampLong; near = q; }
  }
  if (off >= r) return high;
  const down = ease(Math.min(1, Math.max(0, (along - RAMP.from) / (RAMP.to - RAMP.from))));
  return high + ease(1 - off / r) * (BACK.high + (RAMP.low - BACK.high) * down - even(near));
}

// The Library and the path along its front stand as high as the top row of the amphitheatre, as the project owner says.
// The ground falls away from them over a few metres, where the paths have concrete stairs.
const lineOf = (id) => paths.find((p) => p.id === id)?.line || [];
const front = lineOf("library-path"), lower = lineOf("path-273984504"), theatre = placeById.get("amphitheatre");
const FALL = 5;
const terrace = theatre && front.length > 11 ? {
  high: hill(theatre.at) + seatsTop, ring: placeById.get("library").ring,
  sides: [...sidesOf(placeById.get("library").ring, 1), ...sidesOf(front.slice(2, 12), 1.8)],
} : null;
const onTerrace = (p) => {
  if (!terrace || p[0] < 8 || p[0] > 66 || p[1] < -278 || p[1] > -214) return 0;
  return isIn(p, terrace.ring) ? 1 : ease(1 - Math.min(1, Math.max(0, far(p, terrace.sides)) / FALL));
};
export const climbs = terrace && lower.length ? [[lower.at(-1), lower.at(-2)], front.slice(11)] : []; // the paths that go down from there
const slopeAt = (p) => { const k = onTerrace(p), high = hill(p); return k ? high + (terrace.high - high) * k : high; };

// Level ground with a bank around it. Roads and paths keep to the slope, so a bank is steeper where one runs close by.
const walked = paths.filter((p) => !p.outside).flatMap((p) => sidesOf(p.line, widthOf(p) / 2 + VERGE));
// Only the paths close to a point matter, so they are kept by squares of the ground
const SQUARE = 12, NEAR = 10, squares = new Map();
const squareOf = (x, y) => Math.floor(x / SQUARE) * 1000 + Math.floor(y / SQUARE);
for (const s of walked) {
  const more = NEAR + s.half, x1 = Math.max(s.x, s.x + s.dx) + more, y1 = Math.max(s.y, s.y + s.dy) + more;
  for (let x = Math.min(s.x, s.x + s.dx) - more; x < x1 + SQUARE; x += SQUARE) for (let y = Math.min(s.y, s.y + s.dy) - more; y < y1 + SQUARE; y += SQUARE) {
    const key = squareOf(x, y);
    if (squares.has(key)) squares.get(key).push(s); else squares.set(key, [s]);
  }
}
const area = (ring, slope) => {
  const xs = ring.map((p) => p[0]), ys = ring.map((p) => p[1]), more = slope + SHELF;
  return { ring, slope, sides: sidesOf(ring), box: [Math.min(...xs) - more, Math.min(...ys) - more, Math.max(...xs) + more, Math.max(...ys) + more] };
};
function share(p, { ring, slope, sides, box }, room) {
  if (p[0] < box[0] || p[1] < box[1] || p[0] > box[2] || p[1] > box[3]) return 0;
  const off = isIn(p, ring) ? 0 : Math.max(0, far(p, sides) - SHELF);
  if (off >= slope) return 0;
  const free = room();
  return free <= 0 ? 0 : ease(1 - Math.min(1, off / Math.min(slope, free + off)));
}
const roomAt = (p) => { let own; return () => (own ??= Math.min(NEAR, far(p, squares.get(squareOf(...p)) || []))); };

const sports = [...ringsOf("football-ground"), around(ringsOf("volleyball-court", "basketball-court"))]
  .filter((r) => r.length > 3).map((ring) => ({ ...area(ring, 5), sunk: SUNK })).concat(ringsOf("tennis-court").map((ring) => ({ ...area(ring, 5), sunk: SUNK_COURTS, gentle: true })));
const gently = (p, { slope, sides, ring, box }, room) => {
  if (p[0] < box[0] || p[1] < box[1] || p[0] > box[2] || p[1] > box[3]) return 0;
  const off = isIn(p, ring) ? 0 : Math.max(0, far(p, sides) - SHELF);
  return ease(Math.max(0, 1 - off / slope)) * ease(Math.min(1, Math.max(0, room()) / GENTLE));
};
const groundAt = (p, room) => slopeAt(p) - Math.max(0, ...sports.map((s) => s.sunk * (s.gentle ? gently(p, s, room) : share(p, s, room))));

const yards = { "service-block": generatorYard, "student-centre": duct };
const pads = [
  ...HOSTELS.map((id) => placeById.get(id)).filter(Boolean).map((p) => {
    const inside = ["badminton-court", "nescafe"].flatMap((id) => (id === "badminton-court" && p.id === "old-boys-hostel" ? ringsOf(id) : []));
    return { ...area(around([p.ring, ...inside]), 7), high: Math.min(BACK.high, slopeAt(p.at) + RAISED) };
  }),
  ...places.filter((p) => p.ring && p.kind !== "garden" && !HOSTELS.includes(p.id) && !["badminton-court", "tennis-court", "cricket-nets"].includes(p.id))
    .flatMap((p) => [p.ring, p.wing, yards[p.id]?.ring].filter(Boolean).map((ring) => ({ ...area(ring, 5), high: groundAt(p.at, roomAt(p.at)) }))),
];

export function levelAt(p) {
  const room = roomAt(p), up = onTerrace(p);
  let high = groundAt(p, room), sum = 1;
  for (const pad of pads) {
    let k = share(p, pad, room);
    if (!k) continue;
    if (up && !isIn(p, pad.ring)) k *= 1 - up; // no ditch between the terrace and the places below it
    const weight = k / (1.0001 - k); // next to a place its own height counts alone
    high += weight * pad.high; sum += weight;
  }
  return high / sum + bumps(p);
}
// Uneven ground between the rocks, level again at the road and the hostel
function bumps(p) {
  if (!rocky || p[0] < 134 || p[0] > 190 || p[1] < 153 || p[1] > 206 || !isIn(p, rocky)) return 0;
  const k = ease(Math.min(1, Math.max(0, toEdge(p, rocky) - 2.8) / 3));
  return k * (0.55 * Math.sin(p[0] * 0.9 + p[1] * 0.35) + 0.5 * Math.sin(p[1] * 1.15 - p[0] * 0.3) + 0.4 * Math.sin((p[0] + p[1]) * 1.9) + 0.5);
}
// The height a place stands at
const bases = new Map();
export const baseOf = (place) => {
  if (!bases.has(place.id)) bases.set(place.id, levelAt(place.at));
  return bases.get(place.id);
};
