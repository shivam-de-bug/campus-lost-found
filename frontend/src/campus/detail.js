// Whether the 3D map is seen from so far that plants, people and vehicles can be drawn with fewer triangles
const FAR = 6.4, NEAR = 7; // pixels a metre; between them it stays as it is
const all = new Set();
let isFar = false;
export function onDetail(f) { all.add(f); f(isFar); return () => { all.delete(f); }; }
export function seeFrom(camera) {
  const now = !camera.isPerspectiveCamera && camera.zoom < (isFar ? NEAR : FAR);
  if (now === isFar) return;
  isFar = now;
  all.forEach((f) => f(now));
}
