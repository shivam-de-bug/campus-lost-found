// Where the camera of the 3D map stands. `turn` is the way round the campus (0: seen from the south),
// `tilt` the angle from straight above, `zoom` the pixels per metre. There is no perspective.
import { Vector3 } from "three";
import { isKiosk } from "./kiosks";
import { baseOf } from "./levels";
import { heightOf, places, wall } from "./places";

export const TILT = Math.acos(1 / Math.sqrt(3)); // isometric
export const MAX_ZOOM = 70; // as close as one can go
const NEAR = 9, NEAR_KIOSK = 36; // how close the map goes by itself
export const LOWEST = 1.32; // a low side view; any lower and the buildings hide each other
export const STEADY = 1.1; // the lowest the camera is when it moves to something by itself
const AWAY = 900;

const corners = [
  ...wall.ring.map(([x, y]) => [x, 0, -y]),
  ...places.filter((p) => p.kind === "building").flatMap((p) => p.ring.map(([x, y]) => [x, baseOf(p) + heightOf(p), -y])),
];

export const standAt = ({ x, z, turn, tilt }) => new Vector3(
  x + AWAY * Math.sin(tilt) * Math.sin(turn), AWAY * Math.cos(tilt), z + AWAY * Math.sin(tilt) * Math.cos(turn));

// The view that shows the whole campus in the part of the screen that `room` leaves free
export function wholeView(turn, size, room, lean = TILT) {
  const tilt = Math.min(lean, STEADY);
  const sin = Math.sin(turn), cos = Math.cos(turn), flat = Math.cos(tilt), up = Math.sin(tilt);
  const across = corners.map(([x, , z]) => x * cos - z * sin);
  const along = corners.map(([x, y, z]) => y * up - (x * sin + z * cos) * flat);
  const [left, right, low, high] = [Math.min(...across), Math.max(...across), Math.min(...along), Math.max(...along)];
  const zoom = Math.max(0.1, Math.min((size.width - room.left - room.right) / (right - left), (size.height - room.top - room.bottom) / (high - low)));
  return { ...groundAt((left + right) / 2, (low + high) / 2, turn, tilt), turn, tilt, zoom };
}

// How far the middle of the free space is from the middle of the screen, to the right and down. The picture is
// shifted by this, so that the map turns around the middle of what is seen.
export const shiftOf = (room) => [(room.left - room.right) / 2, (room.top - room.bottom) / 2];

// The ground point that lies at a point of the picture
function groundAt(a, along, turn, tilt) {
  const f = along / Math.cos(tilt);
  return { x: a * Math.cos(turn) - f * Math.sin(turn), z: -a * Math.sin(turn) - f * Math.cos(turn) };
}

// The view of somebody who stands `high` at a point, for the game
export function followView({ at: [x, y], high, turn, zoom }, tilt) {
  const across = x * Math.cos(turn) + y * Math.sin(turn), along = (high + 1) * Math.sin(tilt) - (x * Math.sin(turn) - y * Math.cos(turn)) * Math.cos(tilt);
  return { ...groundAt(across, along, turn, tilt), turn, tilt, zoom };
}

// Closer or further away, around the middle of what `cover` leaves free
export function zoomView(v, zoom, room, cover) {
  const [right, down] = shiftOf(room), f = 1 / v.zoom - 1 / zoom;
  const by = groundAt(((cover.left || 0) / 2 - right) * f, -(((cover.top || 0) - (cover.bottom || 0)) / 2 - down) * f, v.turn, v.tilt);
  return { ...v, x: v.x + by.x, z: v.z + by.z, zoom };
}

export function placeView(place, from, size, room, cover, least) {
  const now = { ...from, tilt: Math.min(from.tilt, STEADY) };
  const b = place.box, east = b.right - b.left, north = b.top - b.bottom;
  const small = isKiosk(place.id), side = place.whole ? Math.hypot(east, north, 45) : Math.max(east, north, small ? 13 : 45), tall = place.levels ? heightOf(place) : 0;
  const wide = size.width - (cover.left || 0), high = size.height - (cover.bottom || 0) - (cover.top || 0);
  const zoom = Math.min(place.whole ? NEAR / 2 : small ? NEAR_KIOSK : NEAR, Math.max(place.whole ? least * (cover.top ? 0.45 : 0.7) : least, (Math.min(wide, high) / (side + tall)) * (place.whole ? 0.85 : small ? 0.8 : 0.5)));
  const [x, y] = place.ring ? [(b.left + b.right) / 2, (b.bottom + b.top) / 2] : place.at;
  const across = x * Math.cos(now.turn) + y * Math.sin(now.turn);
  const along = (baseOf(place) + tall / 2) * Math.sin(now.tilt) - (x * Math.sin(now.turn) - y * Math.cos(now.turn)) * Math.cos(now.tilt);
  const [right, down] = shiftOf(room); // the place goes to the middle of what `cover` leaves free
  const a = across - ((cover.left || 0) / 2 - right) / zoom, u = along + (((cover.top || 0) - (cover.bottom || 0)) / 2 - down) / zoom;
  return { ...now, ...groundAt(a, u, now.turn, now.tilt), zoom };
}
