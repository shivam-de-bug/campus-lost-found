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
