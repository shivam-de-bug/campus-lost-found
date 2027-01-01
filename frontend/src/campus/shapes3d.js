// Round shapes for people and vehicles. They look along x. `fine` is how smooth they are: 1 for the player, less for crowds.
import { BoxGeometry, BufferGeometry, CatmullRomCurve3, Color, CylinderGeometry, Float32BufferAttribute, LatheGeometry, Quaternion, SphereGeometry, TorusGeometry, TubeGeometry, Vector2, Vector3 } from "three";

export function painted(geometry, colour) {
  const g = geometry.index ? geometry.toNonIndexed() : geometry, c = new Color(colour);
  g.deleteAttribute("uv");
  g.setAttribute("color", new Float32BufferAttribute(Array.from({ length: g.attributes.position.count }, () => [c.r, c.g, c.b]).flat(), 3));
  return g;
}
const UP = new Vector3(0, 1, 0);
const power = (v, n) => Math.sign(v) * Math.abs(v) ** n;
// Every value of the rows at a place in between, on a soft curve
function between(rows, t) {
  const at = Math.min(rows.length - 1.000001, Math.max(0, t)), i = Math.floor(at), k = at - i, row = (n) => rows[Math.min(rows.length - 1, Math.max(0, n))];
  return rows[i].map((_, c) => {
    const [a, b, d, e] = [row(i - 1)[c], row(i)[c], row(i + 1)[c], row(i + 2)[c]];
    const v = 0.5 * (2 * b + (d - a) * k + (2 * a - 5 * b + 4 * d - e) * k * k + (3 * b - a - 3 * d + e) * k * k * k);
    return Math.min(Math.max(b, d), Math.max(Math.min(b, d), v)); // never beyond its neighbours
  });
}

export function shapesOf(fine) {
  const n = (most, least = 5) => Math.max(least, Math.round(most * fine));
  const box = (colour, [long, high, wide], [x, y, z] = [0, 0, 0], tilt = 0) => painted(new BoxGeometry(long, high, wide).rotateZ(tilt).translate(x, y, z), colour);
  const ball = (colour, r, x, y, z, [a, b, c] = [1, 1, 1], tilt = 0) => painted(new SphereGeometry(r, n(18, 7), n(13, 5)).scale(a, b, c).rotateZ(tilt).translate(x, y, z), colour);
  // From one point to another, with round ends
  const limb = (colour, from, to, r, end = r * 0.9, isRound = true) => {
    const a = new Vector3(...from), b = new Vector3(...to), way = b.clone().sub(a), long = way.length(), bend = isRound && fine > 0.45 ? [0.35, 0.8] : [];
    const side = [...(isRound ? [[0, -r * 0.9]] : [[0, 0]]), ...bend.map((k) => [r * Math.sin(k * 1.57), -r * 0.9 * Math.cos(k * 1.57)]), [r, 0], [end, long], ...[...bend].reverse().map((k) => [end * Math.sin(k * 1.57), long + end * 0.9 * Math.cos(k * 1.57)]), [0, isRound ? long + end * 0.9 : long]];
    return painted(new LatheGeometry(side.map(([x, y]) => new Vector2(x, y)), n(14, 5)).applyQuaternion(new Quaternion().setFromUnitVectors(UP, way.normalize())).translate(...a.toArray()), colour);
  };
  const tube = (colour, points, r, steps = 14) => painted(new TubeGeometry(new CatmullRomCurve3(points.map((p) => new Vector3(...p))), n(steps, 4), r, n(9, 5)), colour);
  // Turned around an upright line: [radius, height] from below
  const turned = (colour, points, [wide, deep] = [1, 1], [x, z] = [0, 0], steps = 3) => {
    const rows = fine > 0.6 && steps > 1 ? Array.from({ length: (points.length - 1) * steps + 1 }, (_, i) => between(points, i / steps)) : points;
    return painted(new LatheGeometry(rows.map(([r, y]) => new Vector2(Math.max(r, 0.0001), y)), n(20, 8)).scale(deep, 1, wide).translate(x, 0, z), colour);
  };
  const ring = (colour, r, thick, at, [a, b, c] = [1, 1, 1], turn = 0) => painted(new TorusGeometry(r, thick, n(9, 5), n(28, 12)).rotateY(turn).scale(a, b, c).translate(...at), colour);
  const disc = (colour, r, wide, [x, y, z], sides = 24) => painted(new CylinderGeometry(r, r, wide, n(sides, 10)).rotateX(Math.PI / 2).translate(x, y, z), colour);
  // A body along x. Every row: [x, lowest, highest, half its width at the bottom, and at the top, how square it is (2 is round)]
  const hull = (colour, rows, steps = 3, at = [0, 0, 0]) => {
    const sides = n(28, 12) & ~1, count = Math.max(rows.length, Math.round((rows.length - 1) * Math.max(1, steps * fine)) + 1), list = Array.from({ length: count }, (_, i) => between(rows, (i * (rows.length - 1)) / (count - 1))), points = [], index = [];
    for (const [x, low, high, wide, narrow, square] of list) for (let i = 0; i < sides; i += 1) {
      const w = ((i + 0.5) / sides) * 2 * Math.PI, y = power(Math.sin(w), 2 / square), z = power(Math.cos(w), 2 / square);
      points.push(x, (low + high) / 2 + (y * (high - low)) / 2, z * (wide + (narrow - wide) * (y + 1) / 2));
    }
    for (let k = 1; k < count; k += 1) for (let i = 0; i < sides; i += 1) { const a = (k - 1) * sides + i, b = (k - 1) * sides + ((i + 1) % sides), c = a + sides, d = b + sides; index.push(a, c, b, b, c, d); }
    for (const [k, s] of [[0, 1], [count - 1, -1]]) { // closed at both ends
      const [x, low, high] = list[k], middle = points.length / 3;
      points.push(x, (low + high) / 2, 0);
      for (let i = 0; i < sides; i += 1) { const a = k * sides + i, b = k * sides + ((i + 1) % sides); index.push(...(s > 0 ? [middle, a, b] : [middle, b, a])); }
    }
    const g = new BufferGeometry();
    g.setAttribute("position", new Float32BufferAttribute(points, 3)); g.setIndex(index); g.computeVertexNormals();
    return painted(g.translate(...at), colour);
  };
  // A soft block: as long, high and wide as asked, with its middle at a point
  const block = (colour, [long, high, wide], [x, y, z] = [0, 0, 0], square = 6) => {
    const l = long / 2, e = Math.min(long, high, wide) * 0.16, row = (at, k) => [at, y - (high / 2) * k, y + (high / 2) * k, (wide / 2) * k, (wide / 2) * k, square];
    return hull(colour, [row(x - l, 0.84), row(x - l + e * 0.4, 0.95), row(x - l + e, 1), row(x + l - e, 1), row(x + l - e * 0.4, 0.95), row(x + l, 0.84)], 1, [0, 0, z]);
  };
  return { box, ball, limb, tube, turned, ring, disc, hull, block, fine };
}
