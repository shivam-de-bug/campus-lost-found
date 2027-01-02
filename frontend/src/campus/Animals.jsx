import { Fragment, memo, useEffect, useMemo, useRef } from "react";
import { askPicture, onBeat } from "./beat";
import { isChanged } from "./stillness";
import { useThree } from "@react-three/fiber";
import { BufferGeometry, CatmullRomCurve3, Color, ConeGeometry, CylinderGeometry, DoubleSide, Euler, Float32BufferAttribute, IcosahedronGeometry, InstancedBufferAttribute, Matrix4, Object3D, Quaternion, TubeGeometry, Vector3, InstancedMesh } from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { leafy } from "./foliage";
import { isBehind } from "./geometry3d";
import { trees } from "./landscape";
import { crownTint, leafBall, treeParts } from "./landscape3d";
import { levelAt } from "./levels";
import { surfaceAt } from "./surface";
import { player } from "./traffic";
import { BIRDS as KINDS, birdOf, flyerOf, moveFlock, moveGroup, moveMonkey, newFlock, newGroup, newMonkey, pokeMonkey, scare } from "./wildlife";

// Small models that look along x. Every part has its own colour.
function part(geometry, colour) {
  const g = geometry.index ? geometry.toNonIndexed() : geometry, c = new Color(colour);
  g.deleteAttribute("uv");
  g.setAttribute("color", new Float32BufferAttribute(Array.from({ length: g.attributes.position.count }, () => [c.r, c.g, c.b]).flat(), 3));
  return g;
}
const ball = (r, x, y, z, [a, b, c] = [1, 1, 1]) => new IcosahedronGeometry(r, 1).scale(a, b, c).translate(x, y, z);
// A limb from one point to another, and a tail along some points
const limb = (from, to, r = 0.075) => {
  const a = new Vector3(...from), b = new Vector3(...to), way = b.clone().sub(a), long = way.length();
  return new CylinderGeometry(r * 0.85, r, long, 6).applyQuaternion(new Quaternion().setFromUnitVectors(new Vector3(0, 1, 0), way.normalize())).translate(...a.add(b).multiplyScalar(0.5).toArray());
};
const tail = (...points) => new TubeGeometry(new CatmullRomCurve3(points.map((q) => new Vector3(...q))), 14, 0.05, 5);
const FUR = "#94714a", PALE = "#cfb48a", FACE = "#dc9480", DARK = "#2a1c14";
// Head with a pale ring around a pink face, a snout, eyes and round ears
const head = (x, y) => [
  part(ball(0.29, x, y, 0, [0.95, 1, 1]), FUR), part(ball(0.235, x + 0.12, y - 0.01, 0, [0.8, 1, 1]), PALE), part(ball(0.17, x + 0.22, y - 0.03, 0, [0.75, 1, 1]), FACE), part(ball(0.09, x + 0.33, y - 0.1, 0), FACE),
  ...[1, -1].flatMap((s) => [part(ball(0.115, x - 0.02, y + 0.06, s * 0.3, [0.5, 1, 1]), FACE), part(ball(0.042, x + 0.33, y + 0.04, s * 0.075), DARK)]),
];
// What bends: 1 to 4 are the legs (left and right in front, left and right behind), 5 the tail, 6 the head, 7 an arm; and the joint
const bends = (bone, x, y, g) => { g.setAttribute("bone", new Float32BufferAttribute(Array.from({ length: g.attributes.position.count }, () => [bone, x * 0.95, y * 0.95]).flat(), 3)); return g; };
const jointed = (list) => mergeGeometries(list.map((g) => (g.attributes.bone ? g : bends(0, 0, 0, g)))).scale(0.95, 0.95, 0.95);
// `act` of each monkey: where it is in its stride, how wide that is, where it looks, and how much it scratches its head
function bendsMonkey(shader) {
  shader.vertexShader = shader.vertexShader.replace("void main() {", `attribute vec3 bone;
attribute vec4 act;
vec2 turned(vec2 p, float a) { float c = cos(a), s = sin(a); return vec2(c * p.x - s * p.y, s * p.x + c * p.y); }
void main() {`).replace("#include <begin_vertex>", `#include <begin_vertex>
  if (bone.x > 6.5) transformed.xy = bone.yz + turned(transformed.xy - bone.yz, act.w * (1.75 + 0.16 * sin(act.x * 40.0 + act.z * 60.0)));
  else if (bone.x > 5.5) transformed.xz = vec2(bone.y, 0.0) + turned(transformed.xz - vec2(bone.y, 0.0), act.z);
  else if (bone.x > 4.5) transformed.xz = vec2(bone.y, 0.0) + turned(transformed.xz - vec2(bone.y, 0.0), 0.35 * act.y * sin(act.x) + 0.3 * act.z);
  else if (bone.x > 0.5) { float late = bone.x < 1.5 ? 0.0 : bone.x < 2.5 ? 0.6 : bone.x < 3.5 ? 2.9 : 3.5; transformed.xy = bone.yz + turned(transformed.xy - bone.yz, 0.85 * act.y * sin(act.x + late)); }`);
}
const monkey = (g, count) => g.setAttribute("act", new InstancedBufferAttribute(new Float32Array(count * 4), 4));
const pair = (make) => [make(1), make(-1)].flat();
const runner = jointed([
  part(ball(0.27, 0.22, 0.78, 0, [1.15, 0.9, 0.85]), FUR), part(ball(0.27, -0.22, 0.76, 0, [1.2, 0.85, 0.8]), FUR), part(ball(0.2, 0, 0.67, 0, [1.9, 0.8, 0.8]), PALE),
  ...pair((s) => { const front = s > 0 ? 2 : 1, back = front + 2; return [bends(front, 0.34, 0.74, part(limb([0.34, 0.74, s * 0.16], [0.5, 0.04, s * 0.18]), FUR)), bends(back, -0.36, 0.72, part(limb([-0.36, 0.72, s * 0.16], [-0.44, 0.04, s * 0.2], 0.09), FUR)), bends(front, 0.34, 0.74, part(ball(0.075, 0.54, 0.05, s * 0.18), FACE)), bends(back, -0.36, 0.72, part(ball(0.08, -0.4, 0.05, s * 0.2), FACE))]; }),
  ...head(0.62, 1.02).map((g) => bends(6, 0.55, 1, g)), bends(5, -0.45, 0.82, part(tail([-0.45, 0.82, 0], [-0.85, 0.95, 0], [-1.05, 1.35, 0], [-0.9, 1.75, 0], [-0.65, 1.7, 0]), FUR)),
]);
const sitter = jointed([
  part(ball(0.34, -0.05, 0.34, 0, [0.95, 0.95, 1]), FUR), part(ball(0.26, 0, 0.72, 0, [0.9, 1.15, 0.95]), FUR), part(ball(0.23, 0.13, 0.52, 0, [0.75, 1.35, 0.85]), PALE),
  ...pair((s) => [...[part(limb([0, 0.86, s * 0.24], [0.34, 0.5, s * 0.3], 0.07), FUR), part(ball(0.075, 0.36, 0.48, s * 0.3), FACE)].map((g) => (s > 0 ? bends(7, 0, 0.86, g) : g)), part(limb([0, 0.2, s * 0.24], [0.36, 0.42, s * 0.32], 0.1), FUR), part(limb([0.36, 0.42, s * 0.32], [0.42, 0.05, s * 0.28], 0.075), FUR), part(ball(0.08, 0.48, 0.05, s * 0.28), FACE)]),
  ...head(0.06, 1.2).map((g) => bends(6, 0.06, 1.2, g)), part(tail([-0.3, 0.15, 0], [-0.65, 0.12, 0.1], [-0.95, 0.3, 0.2], [-1, 0.65, 0.2], [-0.82, 0.8, 0.15]), FUR),
]);
// A bird on two legs: body, head, beak, tail, belly, and what only this kind has
const birdBody = ({ body, head, beak, tail, belly = body, legs = "#c9785a", long = 0.6, more = [] }) => mergeGeometries([
  part(ball(0.27, 0, 0.44, 0, [1.45, 0.9, 0.85]).rotateZ(0.12), body), part(ball(0.22, 0.12, 0.37, 0, [1.3, 0.85, 0.85]), belly), part(ball(0.17, 0.42, 0.72, 0), head), part(limb([0.24, 0.52, 0], [0.4, 0.7, 0], 0.12), head),
  part(new ConeGeometry(0.055, 0.22, 5).rotateZ(-Math.PI / 2).translate(0.65, 0.7, 0), beak), ...pair((s) => [part(ball(0.03, 0.52, 0.76, s * 0.13), DARK), part(limb([0.02, 0, s * 0.1], [0, 0.28, s * 0.1], 0.025), legs)]),
  part(new ConeGeometry(0.15, long, 4).rotateZ(Math.PI / 2).scale(1, 0.3, 1).translate(-0.28 - long / 2, 0.4, 0), tail),
  ...pair((s) => part(ball(0.2, -0.08, 0.47, s * 0.17, [1.75, 0.75, 0.4]), body)), ...more,
]);
const WHITE = "#fbfbf7";
const flying = (colour, beak) => mergeGeometries([part(ball(0.25, 0, 0.4, 0, [1.7, 0.75, 0.75]), colour), part(limb([0.3, 0.42, 0], [0.55, 0.6, 0], 0.09), colour), part(ball(0.13, 0.55, 0.62, 0), colour), part(new ConeGeometry(0.05, 0.34, 5).rotateZ(-Math.PI / 2).translate(0.82, 0.6, 0), beak), part(limb([-0.35, 0.38, 0], [-0.95, 0.34, 0], 0.035), DARK)]);
const BODIES = {
  pigeon: birdBody({ body: "#8d99a8", head: "#56697c", beak: "#4a4a4a", tail: "#56616e", more: [part(ball(0.14, 0.32, 0.6, 0), "#4f8577")] }),
  myna: birdBody({ body: "#85593d", head: "#231c1b", beak: "#f2b01e", tail: "#2c2220", belly: "#a67c5d", legs: "#e7a92a", more: pair((s) => part(ball(0.05, 0.47, 0.74, s * 0.115), "#f2b01e")) }),
  parakeet: birdBody({ body: "#5fb336", head: "#79c648", beak: "#d8392f", tail: "#3f8f45", belly: "#8fcf5a", long: 1.15 }),
  crow: birdBody({ body: "#22242a", head: "#22242a", beak: "#15161a", tail: "#1b1c21", belly: "#5d5f66", legs: "#15161a", more: [part(ball(0.15, 0.27, 0.58, 0), "#6c6e75")] }),
  sparrow: birdBody({ body: "#94683f", head: "#7d6a5a", beak: "#3b332c", tail: "#6d4c30", belly: "#d9cdb8", long: 0.45 }),
  // A white egret stands on long legs with its neck in a curve
  egret: mergeGeometries([part(ball(0.25, -0.05, 0.85, 0, [1.6, 0.85, 0.75]), WHITE), part(new TubeGeometry(new CatmullRomCurve3([[0.25, 0.92, 0], [0.45, 1.1, 0], [0.3, 1.3, 0], [0.38, 1.5, 0]].map((q) => new Vector3(...q))), 10, 0.06, 6), WHITE),
    part(ball(0.1, 0.42, 1.52, 0, [1.3, 0.9, 0.9]), WHITE), part(new ConeGeometry(0.04, 0.3, 5).rotateZ(-Math.PI / 2).translate(0.66, 1.5, 0), "#f2b01e"), ...pair((s) => part(limb([0, 0, s * 0.08], [0, 0.75, s * 0.08], 0.025), DARK))]),
  flyer: flying(WHITE, "#f2b01e"),
};
// One wing, from the body (z = 0) outwards
const wing = (side) => {
  const g = new BufferGeometry(), [a, b, c, d] = [[0.28, 0], [-0.3, 0], [-0.3, 1.05], [0.02, 1.3]].map(([x, z]) => [x, 0, z * side]);
  g.setAttribute("position", new Float32BufferAttribute([...a, ...b, ...c, ...a, ...c, ...d], 3));
  g.setAttribute("normal", new Float32BufferAttribute(Array.from({ length: 6 }, () => [0, 1, 0]).flat(), 3));
  return g;
};
const wings = [wing(1), wing(-1)];
const WING = Object.fromEntries(Object.entries({ pigeon: "#a9b4c1", egret: "#ffffff", parakeet: "#63b835", myna: "#4a3427", crow: "#2b2d33", sparrow: "#8a623c" }).map(([k, c]) => [k, new Color(c)]));
const leaf = new BufferGeometry();
leaf.setAttribute("position", new Float32BufferAttribute([-0.22, 0, 0, 0, 0, 0.13, 0.22, 0, 0, -0.22, 0, 0, 0.22, 0, 0, 0, 0, -0.13], 3));
leaf.setAttribute("normal", new Float32BufferAttribute(Array.from({ length: 6 }, () => [0, 1, 0]).flat(), 3));
const spotShade = new CylinderGeometry(0.75, 0.75, 0.01, 14), touch = new IcosahedronGeometry(1, 1);

const weak = navigator.hardwareConcurrency <= 4 || navigator.deviceMemory <= 4;
const MONKEYS = weak ? 3 : 6, GROUPS = weak ? 5 : 8, SPRIGS = 5, BIRDS = GROUPS * 7, FLYERS = 12, LEAVES = 48, SHAKES = 5; // pixels a metre, from where one can see that a tree shakes
monkey(runner, MONKEYS); monkey(sitter, MONKEYS);
const SETS = ["bent", "runners", "sitters", ...Object.keys(BODIES), "right", "left", "leaves", "sprigs", "shades", "touch"];
const holder = new Object3D(), joint = new Object3D(), gone = new Matrix4().makeScale(0, 0, 0);
holder.rotation.order = "YZX";
const place = (at, high, turn, tip, size) => {
  holder.position.set(at[0], high, -at[1]); holder.rotation.set(0, turn, tip); holder.scale.setScalar(Math.max(size, 0.001)); holder.updateMatrix();
  return holder.matrix;
};
const shadeNow = new Color(), both = new Matrix4(), tilt = new Matrix4(), away = new Matrix4(), bend = new Euler();

// The animals of the 3D map. The map is only drawn again while one that can be seen moves.
// `treeMeshes` holds the drawn trees, so that a tree can be shaken. A tap makes a monkey climb or shake, and birds fly off.
export default memo(function Animals({ colours, treeMeshes, moves }) {
  const get = useThree((s) => s.get), parts = useRef({});
  const life = useRef(null);
  const keep = useMemo(() => Object.fromEntries(SETS.map((n) => [n, (el) => { parts.current[n] = el; }])), []);

  useEffect(() => {
    life.current ??= { monkeys: Array.from({ length: MONKEYS }, newMonkey), groups: Array.from({ length: GROUPS }, (_, i) => newGroup(i)), flock: newFlock(), leaves: [], shaken: new Set() };
    const { monkeys, groups, flock, leaves, shaken } = life.current, m = parts.current, point = new Vector3();
    const all = SETS.slice(1).map((n) => m[n]);
    const onScreen = ([x, y], high, edge = 1) => { const p = point.set(x, high || levelAt([x, y]), -y).project(get().camera); return p.z < 1 && Math.abs(p.x) < edge && Math.abs(p.y) < edge; };
    const eyes = {
      isSeen: (at, high) => onScreen(at, high, 1.05),
      reach: (list) => {
        const looking = get().camera.getWorldDirection(new Vector3());
        for (let i = 0; i < 60; i += 1) { const one = list[Math.floor(Math.random() * list.length)]; if (onScreen(one.at, 0, 0.8) && !isBehind(one.at, levelAt(one.at) + 2, looking)) return one; }
        return null;
      },
      middle: () => { const t = get().controls?.target; return t ? [t.x, -t.z] : [0, 0]; },
    };
    // Leans a tree around its foot, or puts it back. A tree that leans is drawn here, and hidden among those that stand still,
    // so that the campus does not have to be drawn again for it.
    const bent = new Map(), group = parts.current.bent; // name of a mesh to the one with its leaning copies
    const bentOf = (name, mesh) => {
      if (!bent.has(name)) { const own = new InstancedMesh(mesh.geometry, mesh.material, MONKEYS); own.frustumCulled = false; own.receiveShadow = true; own.raycast = () => null; own.count = 0; group.add(own); bent.set(name, own); }
      const own = bent.get(name);
      own.geometry = mesh.geometry;
      return own;
    };
    const eachPart = (tree, f) => {
      for (const [name, n, base] of treeParts[trees.indexOf(tree)]) {
        const mesh = treeMeshes.current.get(name), at = mesh?.userData.slots ? mesh.userData.slots[n] : n;
        if (mesh && at >= 0) f(name, mesh, at, base);
      }
    };
    const leanTree = (tree, lean) => {
      const low = levelAt(tree.at);
      both.makeTranslation(tree.at[0], low, -tree.at[1]).multiply(tilt.makeRotationFromEuler(bend.set(lean[1], 0, lean[0]))).multiply(away.makeTranslation(-tree.at[0], -low, tree.at[1]));
      eachPart(tree, (name, mesh, at, base) => {
        if (mesh.instanceMatrix.array[at * 16 + 5] !== 0) { mesh.setMatrixAt(at, gone); mesh.instanceMatrix.needsUpdate = true; isChanged(); }
        const own = bentOf(name, mesh), n = own.count;
        if (n >= MONKEYS) return;
        own.count += 1; own.setMatrixAt(n, tilt.multiplyMatrices(both, base)); own.instanceMatrix.needsUpdate = true;
        if (mesh.instanceColor) { mesh.getColorAt(at, shadeNow); own.setColorAt(n, shadeNow); own.instanceColor.needsUpdate = true; }
      });
    };
    const standTree = (tree) => eachPart(tree, (name, mesh, at, base) => { mesh.setMatrixAt(at, base); mesh.instanceMatrix.needsUpdate = true; isChanged(); });
    // The colour of a tree's leaves as it is drawn
    const shadeOf = (tree) => { return shadeNow.set(colours.tree).multiply(crownTint(trees.indexOf(tree))); };
    const draw = () => {
      // A little larger when the whole campus is in the picture, so that they can be seen
      const { camera } = get(), zoom = camera.isPerspectiveCamera ? 34 : camera.zoom, big = 0.8 * Math.min(1.7, Math.max(1, 6 / zoom)), grown = Math.min(2.2, Math.max(1, 34 / zoom));
      const used = Object.fromEntries(Object.keys(BODIES).map((n) => [n, 0]));
      let wingsUsed = 0, shadesUsed = MONKEYS;
      const bird = (kind, tint, b, size) => {
        const body = place(b.at, b.high, b.turn, b.tip, size);
        m[kind].setMatrixAt(used[kind], body); used[kind] += 1;
        [m.right, m.left].forEach((mesh, i) => {
          if (b.flap === null) { mesh.setMatrixAt(wingsUsed, gone); return; }
          joint.position.set(0.05, 0.5, 0); joint.rotation.set(i ? b.flap : -b.flap, 0, 0); joint.scale.set(1, 1, Math.max(0.05, b.spread ?? 1)); joint.updateMatrix(); // folds its wings when it lands
          mesh.setMatrixAt(wingsUsed, both.multiplyMatrices(body, joint.matrix)); mesh.setColorAt(wingsUsed, tint);
        });
        wingsUsed += 1;
      };
      const leans = new Set();
      for (const own of bent.values()) own.count = 0;
      monkeys.forEach((k, i) => {
        const sits = ["sit", "perch", "shake", "appear"].includes(k.does), body = place(k.at, k.high, k.facing ?? k.turn, k.tip, k.size * big);
        for (const g of [runner, sitter]) { g.attributes.act.setXYZW(i, k.phase || 0, k.stride || 0, k.look || 0, k.scratch || 0); g.attributes.act.needsUpdate = true; }
        m.sitters.setMatrixAt(i, sits ? body : gone); m.runners.setMatrixAt(i, sits ? gone : body);
        m.shades.setMatrixAt(i, k.up || k.does === "climb" ? gone : place(k.at, surfaceAt(k.at) + 0.03, 0, 0, big));
        m.touch.setMatrixAt(i, place(k.at, k.high + big, 0, 0, 1.8 * big));
        // Leaves of the same tree around one that sits in it, so that it is in the tree and not on it
        const tint = k.up && shadeOf(k.tree);
        for (let n = 0; n < SPRIGS; n += 1) {
          const w = k.up ? k.seat.out + [0.75, -0.75, 1.7, -1.7, 3.1][n] : 0, r = [0.5, 0.52, 0.45, 0.45, 0.5][n] * big, size = [0.36, 0.32, 0.46, 0.48, 0.62][n] * big;
          m.sprigs.setMatrixAt(i * SPRIGS + n, k.up ? place([k.at[0] + Math.cos(w) * r, k.at[1] + Math.sin(w) * r], k.high + [-0.1, -0.06, 0, 0.04, 0.06][n] * big, w, 0, size) : gone);
          if (tint) m.sprigs.setColorAt(i * SPRIGS + n, tint);
        }
        if (k.lean && zoom > SHAKES && !leans.has(k.tree)) { leanTree(k.tree, k.lean); shaken.add(k.tree); leans.add(k.tree); }
      });
      for (const tree of shaken) if (!leans.has(tree)) { standTree(tree); shaken.delete(tree); }
      groups.forEach((g, i) => {
        g.birds.forEach((b, n) => { const f = birdOf(g, b, n); bird(g.kind === "egret" && f.flap !== null ? "flyer" : g.kind, WING[g.kind], f, KINDS[g.kind].size * (0.92 + b.tone * 0.16) * grown); if (f.flap === null && !g.spot.tree && g.does === "peck") { m.shades.setMatrixAt(shadesUsed, place(f.at, f.high + 0.02, 0, 0, KINDS[g.kind].size * 0.62 * grown)); shadesUsed += 1; } });
        m.touch.setMatrixAt(MONKEYS + i, g.does === "peck" ? place(g.at, g.rest[0].high, 0, 0, 2.8) : gone);
      });
      const kind = flock.green ? "parakeet" : "flyer";
      if (flock.does === "over") for (const b of flock.birds) { const f = flyerOf(flock, b); bird(kind, flock.green ? WING.parakeet : WING.egret, f, f.size * (flock.green ? 0.55 : 0.8) * grown); }
      for (const n of Object.keys(used)) m[n].count = used[n];
      m.shades.count = shadesUsed; m.right.count = wingsUsed; m.left.count = wingsUsed;
      leaves.forEach((l, i) => m.leaves.setMatrixAt(i, place([l.at[0] + Math.sin(l.t * 4 + l.sway) * 0.5, l.at[1] + Math.cos(l.t * 3 + l.sway) * 0.4], l.high, l.t * 3 + l.sway, Math.sin(l.t * 5 + l.sway) * 0.8, 1)));
      m.leaves.count = leaves.length;
      for (const mesh of all) { mesh.instanceMatrix.needsUpdate = true; if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true; mesh.boundingSphere = null; }
      askPicture(get());
    };
    const step = (dt) => {
      let moves = false;
      for (const k of monkeys) {
        const acts = moveMonkey(k, dt, eyes);
        if (acts && eyes.isSeen(k.at, k.high)) moves = true;
        if (k.does === "shake" && leaves.length < LEAVES && Math.random() < dt * 9) {
          const w = Math.random() * 6.28, r = Math.random() * k.tree.r, low = levelAt(k.tree.at);
          leaves.push({ at: [k.tree.at[0] + Math.cos(w) * r, k.tree.at[1] + Math.sin(w) * r], high: low + k.tree.high * (0.4 + Math.random() * 0.5), low: low + 0.3, t: 0, sway: w });
        }
      }
      for (let i = leaves.length - 1; i >= 0; i -= 1) { const l = leaves[i]; l.t += dt; l.high -= dt * 1.7; if (l.high < l.low) leaves.splice(i, 1); moves = true; }
      // Birds fly off when somebody comes close, or when their tree is shaken
      for (const g of groups) if (g.does === "peck" && ((player.size > 0 && !g.spot.tree && Math.hypot(player.at[0] - g.at[0], player.at[1] - g.at[1]) < 4.5) || (g.spot.tree && monkeys.some((k) => k.lean && k.tree === g.spot.tree)))) scare(g);
      for (const g of groups) if (moveGroup(g, dt, eyes) && (eyes.isSeen(g.at, 0) || (g.does === "fly" && eyes.isSeen(g.to, 0)))) moves = true;
      if (moveFlock(flock, dt, eyes)) moves = true;
      if (moves) draw();
    };
    draw();
    if (!moves) return undefined; // they are there, but keep still
    const end = onBeat(step);
    return () => { end(); for (const tree of shaken) standTree(tree); shaken.clear(); for (const own of bent.values()) { group.remove(own); own.dispose(); } };
  }, [get, treeMeshes, colours, moves]);

  const tap = (e) => {
    if (e.delta > 8) return;
    e.stopPropagation();
    const { monkeys, groups } = life.current;
    if (e.instanceId < MONKEYS) pokeMonkey(monkeys[e.instanceId]); else scare(groups[e.instanceId - MONKEYS]);
  };
  const lit = <meshLambertMaterial color={colours.flower} vertexColors />;
  const flock = (name, geometry, count) => <instancedMesh ref={keep[name]} args={[geometry, undefined, count]} frustumCulled={false} raycast={() => null}>{lit}</instancedMesh>;
  return (
    <>
      <group ref={keep.bent} />
      {[["runners", runner], ["sitters", sitter]].map(([name, geometry]) => <instancedMesh key={name} ref={keep[name]} args={[geometry, undefined, MONKEYS]} frustumCulled={false} raycast={() => null}><meshLambertMaterial color={colours.flower} vertexColors onBeforeCompile={bendsMonkey} /></instancedMesh>)}{Object.entries(BODIES).map(([name, geometry]) => <Fragment key={name}>{flock(name, geometry, BIRDS + FLYERS)}</Fragment>)}
      {["right", "left"].map((n, i) => (
        <instancedMesh key={n} ref={keep[n]} args={[wings[i], undefined, BIRDS + FLYERS]} frustumCulled={false} raycast={() => null}><meshLambertMaterial color={colours.flower} side={DoubleSide} /></instancedMesh>
      ))}
      <instancedMesh ref={keep.leaves} args={[leaf, undefined, LEAVES]} frustumCulled={false} raycast={() => null}><meshLambertMaterial color={colours.tree} side={DoubleSide} /></instancedMesh>
      <instancedMesh ref={keep.sprigs} args={[leafBall, undefined, MONKEYS * SPRIGS]} frustumCulled={false} raycast={() => null}><meshLambertMaterial {...leafy()} /></instancedMesh>
      <instancedMesh ref={keep.shades} args={[spotShade, undefined, MONKEYS + BIRDS]} frustumCulled={false} raycast={() => null}><meshBasicMaterial color="#000000" transparent opacity={0.18} depthWrite={false} /></instancedMesh>
      <instancedMesh ref={keep.touch} args={[touch, undefined, MONKEYS + GROUPS]} frustumCulled={false} onClick={tap}><meshBasicMaterial visible={false} /></instancedMesh>
    </>
  );
});
