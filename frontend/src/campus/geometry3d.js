// Solid shapes made from the shared campus data: x is east, y is up and -z is north, all in metres.
// Made once, when the 3D map is first opened.
import { BufferGeometry, CircleGeometry, EdgesGeometry, Float32BufferAttribute, Mesh, Raycaster, Shape, ShapeGeometry, Vector2, Vector3 } from "three";
import { masses } from "./buildings3d";
import { cornerEdges, corners } from "./corners";
import { aprons } from "./landscape";
import { baseOf } from "./levels";
import { paths, places, waysOut, widthOf } from "./places";
import { settle, skirt } from "./terrain3d";

const shapeOf = (ring) => new Shape(ring.slice(0, -1).map(([x, y]) => new Vector2(x, y)));
const lay = (geometry) => geometry.rotateX(-Math.PI / 2); // from the drawing plane onto the ground

// A band along a line, with round joints and ends
function bands(list, extra) {
  const points = [];
  // Adds a triangle, without the part that would reach out of the campus
  const add = (corners, cut) => {
    let left = corners;
    if (cut) {
      const [[ax, ay], [bx, by]] = cut, side = ([x, y]) => (bx - ax) * (y - ay) - (by - ay) * (x - ax);
      left = corners.flatMap((p, i) => {
        const q = corners[(i + 1) % corners.length], s = side(p), r = side(q), k = s / (s - r);
        return [...(s >= 0 ? [p] : []), ...(s * r < 0 ? [[p[0] + (q[0] - p[0]) * k, p[1] + (q[1] - p[1]) * k]] : [])];
      });
    }
    for (let i = 2; i < left.length; i += 1) for (const [x, y] of [left[0], left[i - 1], left[i]]) points.push(x, 0, -y);
  };
  const corner = new CircleGeometry(1, 20), at = corner.attributes.position, index = corner.index.array;
  for (const path of list) {
    const r = (widthOf(path) + extra) / 2, cut = waysOut.get(path);
    path.line.forEach(([x, y], i) => {
      const round = (n) => [x + at.getX(index[n]) * r, y + at.getY(index[n]) * r];
      for (let n = 0; n < index.length; n += 3) add([round(n), round(n + 1), round(n + 2)], cut);
      if (!i) return;
      const [px, py] = path.line[i - 1], long = Math.hypot(x - px, y - py) || 1;
      const nx = (-(y - py) / long) * r, ny = ((x - px) / long) * r;
      const [a, b, c, d] = [[px + nx, py + ny], [px - nx, py - ny], [x - nx, y - ny], [x + nx, y + ny]];
      add([a, b, c], cut); add([a, c, d], cut);
    });
  }
  corner.dispose();
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new Float32BufferAttribute(points, 3));
  geometry.setAttribute("normal", new Float32BufferAttribute(points.map((_, i) => (i % 3 === 1 ? 1 : 0)), 3));
  return geometry;
}

const campusPaths = paths.filter((p) => !p.outside);
// Ways with the round corners between them
function ways(list, extra, rings) {
  const geometry = bands(list, extra), points = rings.flatMap(({ ring }) => ring.slice(2).flatMap((q, i) => [ring[0], q, ring[i + 1]].flatMap(([x, y]) => [x, 0, -y]))), all = [...geometry.attributes.position.array, ...points];
  geometry.setAttribute("position", new Float32BufferAttribute(all, 3));
  geometry.setAttribute("normal", new Float32BufferAttribute(all.map((_, i) => (i % 3 === 1 ? 1 : 0)), 3));
  return settle(geometry);
}
export const LAND_DEPTH = 5;
export const land = skirt(LAND_DEPTH);
export const roadEdges = ways(campusPaths, 1.4, cornerEdges);
export const roads = ways(campusPaths.filter((p) => p.kind === "road"), 0, corners.filter((c) => !c.isFoot));
export const footpaths = ways(campusPaths.filter((p) => p.kind === "footpath"), 0, corners.filter((c) => c.isFoot));

export const apronShapes = aprons.map(({ colour, ring, high = 0.07 }) => ({ colour, geometry: settle(lay(new ShapeGeometry(shapeOf(ring))).translate(0, high, 0)) }));

const LAYER = { garden: 0.1, pitch: 0.1, court: 0.2, sand: 0.2, paved: 0.2 };
export const grounds = places.filter((p) => p.ring && p.kind !== "building")
  .map((place) => ({ place, geometry: settle(lay(new ShapeGeometry(shapeOf(place.ring))).translate(0, LAYER[place.kind], 0)) }));

// The walls and the flat roofs of a building apart, so that the roofs can be lighter. Walls are a little darker near the ground.
function split(geometry, base) {
  const { position, normal } = geometry.attributes, parts = [[], []];
  geometry.computeBoundingBox();
  const { min, max } = geometry.boundingBox;
  for (let i = 0; i < position.count; i += 3) parts[normal.getY(i) > 0.5 ? 1 : 0].push(i, i + 1, i + 2);
  return parts.map((list) => {
    const own = new BufferGeometry();
    const read = (from) => new Float32BufferAttribute(list.flatMap((i) => [from.getX(i), from.getY(i), from.getZ(i)]), 3);
    own.setAttribute("position", read(position));
    own.setAttribute("normal", read(normal));
    // How far above the ground floor and below the upper end of its wall a point lies, for the soft shade there
    own.setAttribute("rise", new Float32BufferAttribute(list.flatMap((i, n) => { const up = position.getY(i), three = n - (n % 3); return [up - base, Math.max(...[0, 1, 2].map((k) => position.getY(list[three + k]))) - up]; }), 2));
    own.setAttribute("color", new Float32BufferAttribute(list.flatMap((i) => Array(3).fill(normal.getY(i) > 0.5 ? 1 : 0.76 + 0.26 * ((position.getY(i) - min.y) / (max.y - min.y)))), 3));
    return own;
  });
}
export const buildings = masses.map((m) => {
  const geometry = m.geometry.index ? m.geometry.toNonIndexed() : m.geometry, [walls, roofs] = split(geometry, baseOf(m.place));
  return { ...m, geometry, walls, roofs, edges: new EdgesGeometry(geometry, 20) };
});

// A band around a place, to show that it is selected
export const ribbon = (line, wide, high) => settle(bands([{ line, width: 0 }], wide)).translate(0, high, 0);
export const ringAround = (place) => settle(bands([...[place.ring, place.wing].filter(Boolean).map((line) => ({ line, width: 0 }))], 10));

// Whether a building stands between a point and the camera, which looks along `direction`
const solids = buildings.map(({ geometry }) => new Mesh(geometry));
const ray = new Raycaster();
export function isBehind([x, y], height, direction) {
  ray.set(new Vector3(x, height + 1, -y), direction.clone().negate());
  return ray.intersectObjects(solids, false).length > 0;
}
