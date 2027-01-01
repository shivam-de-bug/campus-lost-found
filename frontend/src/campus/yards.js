// Ground beside two buildings that the project owner described: the generators and the plantation at the ends of the
// Service Block, and the air duct at the Student Centre. Exact spots and sizes are estimates.
import { placeById } from "./places";

const service = placeById.get("service-block")?.ring, centre = placeById.get("student-centre")?.ring;
// Rocky ground between the Old Boys Hostel and the sloping road on its left, as the project owner describes it. Its edges lie under them.
export const rocky = placeById.get("old-boys-hostel") && [[189.3, 159.7], [183.9, 164.2], [180.1, 169.2], [175.4, 175.9], [156.1, 205.9], [140.1, 197.4], [134.5, 190.7], [142, 181.7], [148.7, 177.1], [181, 155.5], [187.4, 153.6], [189.3, 159.7]];
// The seats of the amphitheatre, in metres: its floor, and the rows that go up behind it
export const SEATS = { floor: 0.2, from: 26, deep: 2.5, rows: 4, rise: 0.85 };
export const seatsTop = SEATS.floor + SEATS.rows * SEATS.rise;

// Metres from the middle of a side: `u` away from the building, `w` along the side
function beside(a, b, away) {
  const long = Math.hypot(b[0] - a[0], b[1] - a[1]), t = [(b[0] - a[0]) / long, (b[1] - a[1]) / long], n = [t[1] * away, -t[0] * away];
  return (u, w) => [(a[0] + b[0]) / 2 + n[0] * u + t[0] * w, (a[1] + b[1]) / 2 + n[1] * u + t[1] * w];
}
const box = (at, [u0, u1, w0, w1]) => [at(u0, w0), at(u1, w0), at(u1, w1), at(u0, w1), at(u0, w0)];

// The south end, towards the Library
export const generatorYard = service && (() => { const at = beside(service[2], service[3], 1); return { at, ring: box(at, [0.6, 7.2, -5.2, 4.2]) }; })();
// The north end, towards the East Gate
export const plantation = service && [[60, -189.5], [57.8, -186], [56.6, -179.4], [79, -174.6], [84, -176], [80.5, -187.5], [67.2, -183.8], [60, -189.5]];
// The long wall towards the boundary road, near the Lecture Hall Complex. `along` is from the far end of that wall.
export const duct = centre?.length === 13 && (() => {
  const [a, b] = [centre[11], centre[12]], long = Math.hypot(b[0] - a[0], b[1] - a[1]);
  return { wall: 11, along: long - 8, ring: box(beside(a, b, 1), [0, 5, long / 2 - 12, long / 2 - 3.5]) };
})();

// The entry of the Girls Hostel from the road past the football ground, as the project owner marked it: stairs along the wall
// up to a landing with a door, where a guard sits. `at(s, o)` is `s` metres along the wall and `o` metres in front of it.
const girls = placeById.get("girls-hostel")?.ring;
export const hostelEntry = girls?.length === 23 && (() => {
  const [a, b] = [girls[10], girls[9]], long = Math.hypot(b[0] - a[0], b[1] - a[1]), t = [(b[0] - a[0]) / long, (b[1] - a[1]) / long], n = [-t[1], t[0]];
  return {
    at: (s, o) => [a[0] + t[0] * s + n[0] * o, a[1] + t[1] * s + n[1] * o],
    spot: (p) => [(p[0] - a[0]) * t[0] + (p[1] - a[1]) * t[1], (p[0] - a[0]) * n[0] + (p[1] - a[1]) * n[1]],
    turn: Math.atan2(t[1], t[0]), long, foot: 0.6, landing: 6.6, wide: 2.3, road: 5.95,
  };
})();
export const isAtEntry = (p, more = 0) => { if (!hostelEntry) return false; const [s, o] = hostelEntry.spot(p); return s > -2.2 - more && s < hostelEntry.long + 0.5 + more && o > -0.5 && o < 3.2 + more; };

// What nobody walks through there, for the game: the wall beside the stairs and the one at the end of the landing
const strip = (s0, s1, o0, o1) => [[s0, o0], [s1, o0], [s1, o1], [s0, o1], [s0, o0]].map((p) => hostelEntry.at(...p));
export const entryWalls = hostelEntry ? [strip(hostelEntry.foot + 0.3, hostelEntry.long + 0.25, hostelEntry.wide, hostelEntry.wide + 0.25), strip(hostelEntry.long, hostelEntry.long + 0.25, 1.3, hostelEntry.wide + 0.25)] : [];

// The rack with a bronze plate for every batch, at the corner of the same hostel by the road junction. It looks at the road.
export const rack = girls && (() => {
  const at = [98.3, 56.8], f = [-0.71, -0.704]; // `f` points to the road
  return { at: (u, v) => [at[0] - f[1] * u + f[0] * v, at[1] + f[0] * u + f[1] * v], middle: at, ring: [[-4.9, -2.9], [4.9, -2.9], [4.9, 4.3], [-4.9, 4.3], [-4.9, -2.9]].map(([u, v]) => [at[0] - f[1] * u + f[0] * v, at[1] + f[0] * u + f[1] * v]), turn: Math.atan2(f[0], -f[1]) };
})();
export const isAtRack = (p, more = 0) => Boolean(rack) && Math.hypot(p[0] - rack.middle[0], p[1] - rack.middle[1]) < 6 + more;
export const rackFoot = rack ? [[-3.6, -2], [3.6, -2], [3.6, 1.5], [-3.6, 1.5], [-3.6, -2]].map(([u, v]) => rack.at(u, v)) : null;

// Between the Girls Hostel and the Student Centre: rocks and planting mixed, as the project owner says. The bare patches are estimates.
const patch = (x, y, r) => Array.from({ length: 19 }, (_, i) => { const w = ((i % 18) * Math.PI) / 9, k = r * (1 + 0.16 * Math.sin(w * 3 + x) + 0.1 * Math.cos(w * 5 + y)); return [x + k * 1.25 * Math.cos(w), y + k * 0.85 * Math.sin(w)]; });
export const grove = girls && [[94, 59], [101, 47], [110, 40.5], [128, 35.5], [149, 28], [157, 50], [150, 57], [143.4, 59], [97, 65], [94, 59]];
export const rockyPatches = grove ? [patch(112, 51.5, 5.6), patch(127.5, 45.5, 6), patch(143, 48.5, 5), patch(146.5, 36.5, 3.9), patch(136, 39.5, 3)] : [];
