// Small drawing kit for the 3D buildings. Points are metres east and north, heights are metres up.
import { BufferGeometry, CylinderGeometry, ExtrudeGeometry, Float32BufferAttribute, Matrix4, Path, Shape, SphereGeometry, Vector2, Vector3 } from "three";

export const between = (a, b, part) => [a[0] + (b[0] - a[0]) * part, a[1] + (b[1] - a[1]) * part];
const length = (a, b) => Math.hypot(b[0] - a[0], b[1] - a[1]);
// The point `metres` from a on the way to b
export const along = (a, b, metres) => between(a, b, metres / length(a, b));

const isLeftTurning = (ring) => ring.reduce((s, [x, y], i) => { const [p, q] = ring[(i + 1) % ring.length]; return s + x * q - p * y; }, 0) > 0;

export const prism = (ring, low, high) => new ExtrudeGeometry(new Shape(ring.map(([x, y]) => new Vector2(x, y))), { depth: high - low, bevelEnabled: false })
  .rotateX(-Math.PI / 2).translate(0, low, 0);

// The raised edge around a flat roof
export function parapet(ring, top, high = 0.6, thick = 0.45) {
  const turn = isLeftTurning(ring) ? 1 : -1, n = ring.length;
  const inward = (a, b) => { const long = length(a, b); return [(-(b[1] - a[1]) / long) * turn, ((b[0] - a[0]) / long) * turn]; };
  const inner = ring.map((p, i) => {
    const a = inward(ring[(i + n - 1) % n], p), b = inward(p, ring[(i + 1) % n]), k = thick / Math.max(0.3, 1 + a[0] * b[0] + a[1] * b[1]);
    return new Vector2(p[0] + (a[0] + b[0]) * k, p[1] + (a[1] + b[1]) * k);
  });
  const shape = new Shape(ring.map(([x, y]) => new Vector2(x, y)));
  shape.holes.push(new Path(inner));
  return new ExtrudeGeometry(shape, { depth: high, bevelEnabled: false }).rotateX(-Math.PI / 2).translate(0, top, 0);
}

const NONE = [0, 0, 0, 0], WITH_PANES = new Set(["window", "lit", "glass", "opening"]);
// Collects flat pieces by colour, so that all buildings together are only a few meshes
export function makePieces() {
  const byColour = new Map();
  let base = 0; // the height of the ground under what is drawn now
  const add = (colour, corners, normal, pane) => { // `pane`: for every corner its place on a window, [across, up, width, height]
    if (!byColour.has(colour)) byColour.set(colour, { at: [], normal: [], pane: [] });
    const own = byColour.get(colour);
    for (const i of [0, 1, 2, 0, 2, 3]) { const [x, y, z] = corners[i]; own.at.push(x, y + base, z); own.normal.push(...normal); own.pane.push(...(pane ? pane[i] : NONE)); }
  };
  const addGeometry = (colour, geometry) => {
    const g = geometry.index ? geometry.toNonIndexed() : geometry;
    if (!byColour.has(colour)) byColour.set(colour, { at: [], normal: [], pane: [] });
    const own = byColour.get(colour);
    g.attributes.position.array.forEach((v, i) => own.at.push(i % 3 === 1 ? v + base : v));
    for (const v of g.attributes.normal.array) own.normal.push(v);
    for (let i = 0; i < g.attributes.position.count; i += 1) own.pane.push(...NONE);
  };
  // A flat face between four points of the 3D map, seen from above
  const face = (colour, corners) => {
    const [a, b, , d] = corners, u = b.map((v, i) => v - a[i]), w = d.map((v, i) => v - a[i]);
    const n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]], long = Math.hypot(...n), up = n[1] > 0 ? 1 : -1;
    add(colour, up > 0 ? corners : [...corners].reverse(), n.map((v) => (v / long) * up));
  };
  return {
    standOn(high) { base = high; },
    // A row of solar panels between two lines, low at its southern side, with its frame and cells
    solarRow([p0, p1], [q0, q1], low) {
      const [[a, b], [c, d]] = p0[1] + p1[1] < q0[1] + q1[1] ? [[p0, p1], [q0, q1]] : [[q0, q1], [p0, p1]];
      const rise = length(a, c) * 0.42, long = length(a, b), count = Math.max(1, Math.round(long / 1.1));
      const at = (u, t, off = 0) => { const p = between(between(a, b, u), between(c, d, u), t); return [p[0], low + 0.35 + rise * t + off, -p[1]]; };
      const piece = (colour, u0, u1, t0, t1, off) => face(colour, [at(u0, t0, off), at(u1, t0, off), at(u1, t1, off), at(u0, t1, off)]);
      const edge = 0.07 / long, rim = 0.07 / length(a, c);
      piece("solar", 0, 1, 0, 1, 0);
      for (let i = 0; i <= count; i += 1) piece("cell", Math.max(0, i / count - edge), Math.min(1, i / count + edge), 0, 1, 0.04);
      for (const t of [0, 0.25, 0.5, 0.75, 1]) piece("cell", 0, 1, Math.max(0, t - rim * (t % 1 ? 0.5 : 1)), Math.min(1, t + rim * (t % 1 ? 0.5 : 1)), 0.05);
      // It is open behind: one sees its pale underside and the rods it stands on, two long ones at the back and two short ones in front
      const tilt = Math.hypot(1, 0.42), lean = [((c[0] - a[0]) / length(a, c)) * (0.42 / tilt), -1 / tilt, -((c[1] - a[1]) / length(a, c)) * (0.42 / tilt)];
      const isLeft = (b[0] - a[0]) * (c[1] - a[1]) > (b[1] - a[1]) * (c[0] - a[0]), turned = (corners) => (isLeft ? corners : [...corners].reverse());
      add("trim", turned([at(0, 1, -0.02), at(1, 1, -0.02), at(1, 0, -0.02), at(0, 0, -0.02)]), lean);
      const t = [(b[0] - a[0]) / long, (a[1] - b[1]) / long], R = 0.05;
      for (const u of [0.14, 0.86]) for (const v of [0.92, 0.08]) {
        const [x, top, z] = at(u, v), corner = (i, j, y) => [x + (t[0] * i - t[1] * j) * R, y, z + (t[1] * i + t[0] * j) * R];
        for (const [i, j] of [[1, 0], [0, 1], [-1, 0], [0, -1]]) { const [e, f] = [[i - j, j + i], [i + j, j - i]]; add("frame", [corner(...e, low), corner(...f, low), corner(...f, top), corner(...e, top)], [t[0] * i - t[1] * j, 0, t[1] * i + t[0] * j]); }
      }
    },
    solid: (colour, ring, low, high) => addGeometry(colour, prism(ring, low, high)),
    shape: addGeometry,
    drum: (colour, [x, y], r, low, high) => addGeometry(colour, new CylinderGeometry(r, r, high - low, 20).translate(x, (low + high) / 2, -y)),
    dome: (colour, [x, y], r, low) => addGeometry(colour, new SphereGeometry(r, 20, 8, 0, Math.PI * 2, 0, Math.PI / 2).translate(x, low, -y)),
    // One wall of a ring, drawn on from the outside. `u` runs along the wall, `d` is how far a piece stands out.
    wall(ring, i) {
      const a = ring[i], b = ring[(i + 1) % ring.length], long = length(a, b), t = [(b[0] - a[0]) / long, (b[1] - a[1]) / long];
      const n = isLeftTurning(ring) ? [t[1], -t[0]] : [-t[1], t[0]];
      const at = (u, h, d) => [a[0] + t[0] * u + n[0] * d, h, -(a[1] + t[1] * u + n[1] * d)];
      const turned = (corners) => (isLeftTurning(ring) ? corners : [...corners].reverse());
      const face = [n[0], 0, -n[1]], side = [t[0], 0, -t[1]];
      const panel = (colour, u0, u1, h0, h1, d = 0.08) => add(colour, turned([at(u0, h0, d), at(u1, h0, d), at(u1, h1, d), at(u0, h1, d)]), face, turned([[0, 0], [u1 - u0, 0], [u1 - u0, h1 - h0], [0, h1 - h0]].map((p) => [...p, u1 - u0, h1 - h0])));
      return {
        long, panel,
        left: (u) => (isLeftTurning(ring) ? u : long - u), // for `plate`
        // A plate of any outline, from `from` to `d` metres in front of the wall. Here `u` runs from left to right as seen from outside.
        plate(colour, points, from, d) {
          const out = new Vector3(...face), up = new Vector3(0, 1, 0), start = isLeftTurning(ring) ? a : b;
          const onto = new Matrix4().makeBasis(up.clone().cross(out), up, out).setPosition(start[0], 0, -start[1]);
          addGeometry(colour, new ExtrudeGeometry(new Shape(points.map(([x, y]) => new Vector2(x, y))), { depth: d - from, bevelEnabled: false }).translate(0, 0, from).applyMatrix4(onto));
        },
        // `from`: where the piece starts, for one that stands free of the wall, such as a railing
        block(colour, u0, u1, h0, h1, d, from = 0) {
          panel(colour, u0, u1, h0, h1, d);
          if (from) add(colour, turned([at(u1, h0, from), at(u0, h0, from), at(u0, h1, from), at(u1, h1, from)]), face.map((v) => -v));
          add(colour, turned([at(u0, h1, d), at(u1, h1, d), at(u1, h1, from), at(u0, h1, from)]), [0, 1, 0]);
          add(colour, turned([at(u0, h0, from), at(u1, h0, from), at(u1, h0, d), at(u0, h0, d)]), [0, -1, 0]);
          add(colour, turned([at(u1, h0, d), at(u1, h0, from), at(u1, h1, from), at(u1, h1, d)]), side);
          add(colour, turned([at(u0, h0, from), at(u0, h0, d), at(u0, h1, d), at(u0, h1, from)]), side.map((v) => -v));
        },
      };
    },
    geometries: () => [...byColour].map(([colour, { at, normal, pane }]) => {
      const geometry = new BufferGeometry();
      geometry.setAttribute("position", new Float32BufferAttribute(at, 3));
      geometry.setAttribute("normal", new Float32BufferAttribute(normal, 3));
      if (WITH_PANES.has(colour)) geometry.setAttribute("pane", new Float32BufferAttribute(pane, 4));
      return { colour, geometry };
    }),
  };
}
