import { memo, useEffect, useMemo, useRef } from "react";
import { useThree } from "@react-three/fiber";
import { BoxGeometry, BufferGeometry, CanvasTexture, CircleGeometry, Color, CylinderGeometry, DoubleSide, Float32BufferAttribute, InstancedBufferAttribute, Object3D, SRGBColorSpace, SphereGeometry, TorusGeometry, Vector3 } from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { askPicture, onBeat } from "./beat";
import { coarse } from "./coarse";
import { onDetail } from "./detail";
import { LIFT, SHOULDER, drives, handOf, lampsOn, tintWhite, walks, works } from "./gait";
import { BEAMS, beam, beamLook } from "./headlights";
import "./guests"; // who also join the list of players
import { isSpraying } from "./mist";
import { sapling } from "./people3d";
import { balls, play, players } from "./players";
import { mistGuns } from "./roofs3d";
import { painted } from "./shapes3d";
import { litter, saplings } from "./staff"; // who also joins the list of players
import { runTrains, trains } from "./trains";
import { KINDS, crowd, moveMover, newMover, stands, walkWith } from "./traffic";
import { MODELS, PAINTS } from "./vehicles3d";

const weak = navigator.hardwareConcurrency <= 4 || navigator.deviceMemory <= 4;
const COUNT = weak ? { car: 4, cab: 2, auto: 2, sweeper: 1, motorbike: 3, cycle: 2, rider: 3, courier: 2, person: 16 } : { car: 6, cab: 2, auto: 4, sweeper: 2, motorbike: 5, cycle: 5, rider: 6, courier: 5, person: 40 };
const WHEELBASE = { car: 2.44, cab: 2.7, sweeper: 1.25 }; // their front wheels are seen to turn
const isStaff = (name) => name.startsWith("staff");
// The model with room for the step of each one, and for what the staff do with their arms
function walking(name, count) { const g = MODELS[name].clone(); g.setAttribute("gait", new InstancedBufferAttribute(new Float32Array(count * 4), 4)); if (isStaff(name)) g.setAttribute("work", new InstancedBufferAttribute(new Float32Array(count * 4), 4)); return g; }
// A vehicle with room for how far each one has gone, which turns the wheels
function rolling(name, count) { const g = MODELS[name].clone(); g.setAttribute("rolled", new InstancedBufferAttribute(new Float32Array(count * 3), 3)); return g; }
const isOnFoot = (name) => name === "courier" || name.startsWith("person") || name.startsWith("sport") || isStaff(name);
// Students come in several looks, each with a mesh of its own
const PEOPLE = Object.keys(MODELS).filter((n) => n.startsWith("person"));
const ATHLETES = [...new Set(players.map((p) => p.look || p.kind))];
const MESHES = [...Object.entries(COUNT).flatMap(([kind, count]) => (kind === "person" ? PEOPLE : [kind]).map((name) => [name, count + players.filter((p) => p.look === name).length])), ...ATHLETES.filter((name) => !PEOPLE.includes(name)).map((name) => [name, players.length])].map(([name, count]) => [name, count, (isOnFoot(name) ? walking : rolling)(name, count)]);
// The same ones from far away. Both share the room for the steps.
const FAR = Object.fromEntries(MESHES.map(([name, , near]) => { const g = coarse(near, isOnFoot(name) || name === "cycle" ? 0.1 : 0.15); for (const n of ["gait", "work", "rolled"]) if (near.attributes[n]) g.setAttribute(n, near.attributes[n]); return [name, g]; }));
const NAMES = MESHES.map(([name]) => name);
const ALL = Object.values(COUNT).reduce((a, b) => a + b) + players.length, DRIVEN = Object.entries(COUNT).reduce((sum, [kind, n]) => sum + (KINDS[kind].walks ? 0 : n), 0);
// What players hold, pointing down from the hand, and the balls in their colours
const GEAR = {
  racket: mergeGeometries([painted(new CylinderGeometry(0.018, 0.018, 0.34, 5).translate(0, -0.14, 0), "#2b2f36"), painted(new TorusGeometry(0.145, 0.014, 4, 14).scale(1, 1.25, 1).translate(0, -0.47, 0), "#d9473a"), painted(new CircleGeometry(0.14, 12).scale(1, 1.25, 1).translate(0, -0.47, 0), "#f2f1ea")]),
  bat: mergeGeometries([painted(new CylinderGeometry(0.02, 0.02, 0.3, 6).translate(0, -0.1, 0), "#2f5fa8"), painted(new CylinderGeometry(0.06, 0.06, 0.56, 6).scale(1, 1, 0.5).translate(0, -0.5, 0), "#d9b57c")]),
  cup: mergeGeometries([painted(new CylinderGeometry(0.046, 0.034, 0.13, 10).translate(0.03, 0.02, 0), "#c8202b"), painted(new CylinderGeometry(0.049, 0.049, 0.018, 10).translate(0.03, 0.09, 0), "#fbf7ee")]),
  can: mergeGeometries([painted(new CylinderGeometry(0.11, 0.13, 0.27, 12).translate(0, -0.2, 0), "#2f86c5"), painted(new TorusGeometry(0.09, 0.012, 5, 12, Math.PI).translate(0, -0.07, 0), "#1f5f90"), painted(new CylinderGeometry(0.016, 0.026, 0.4, 7).rotateZ(-0.95).translate(0.25, -0.17, 0), "#1f5f90"), painted(new CylinderGeometry(0.055, 0.03, 0.05, 9).rotateZ(-0.95).translate(0.42, -0.05, 0), "#1f5f90")]),
  shears: mergeGeometries([...[-1, 1].flatMap((z) => [painted(new CylinderGeometry(0.014, 0.014, 0.3, 6).rotateX(z * 0.28).translate(0, -0.1, z * 0.04), "#c8302a"), painted(new CylinderGeometry(0.02, 0.006, 0.36, 4).scale(0.5, 1, 1).rotateX(-z * 0.09).translate(0, -0.43, z * 0.016), "#c3cad0")])]),
  trowel: mergeGeometries([painted(new CylinderGeometry(0.016, 0.016, 0.12, 6), "#c8302a"), painted(new CylinderGeometry(0.032, 0.008, 0.17, 5).scale(1, 1, 0.35).translate(0, -0.15, 0), "#b9c0c6")]),
  mower: mergeGeometries([
    painted(new BoxGeometry(0.56, 0.13, 0.46).translate(1.12, 0.2, 0), "#c8302a"), painted(new CylinderGeometry(0.12, 0.14, 0.15, 12).translate(1.15, 0.33, 0), "#2b2f36"), painted(new CylinderGeometry(0.055, 0.055, 0.05, 10).translate(1.15, 0.43, 0), "#9aa1a8"),
    ...[0.9, 1.36].flatMap((x) => [-0.26, 0.26].flatMap((z) => [painted(new CylinderGeometry(0.1, 0.1, 0.06, 14).rotateX(Math.PI / 2).translate(x, 0.1, z), "#1b1c1f"), painted(new CylinderGeometry(0.05, 0.05, 0.07, 10).rotateX(Math.PI / 2).translate(x, 0.1, z), "#cfd4d8")])),
    painted(new BoxGeometry(0.4, 0.27, 0.4).rotateZ(-0.16).translate(0.68, 0.33, 0), "#3a3d45"),
    ...[-0.2, 0.2].map((z) => painted(new CylinderGeometry(0.014, 0.014, 0.96, 6).rotateZ(Math.atan2(0.64, 0.72)).translate(0.63, 0.66, z), "#33373d")), painted(new CylinderGeometry(0.016, 0.016, 0.5, 6).rotateX(Math.PI / 2).translate(0.31, 1.02, 0), "#1b1c1f"),
  ]),
  broom: mergeGeometries([painted(new CylinderGeometry(0.014, 0.014, 1.25, 6).translate(0, -0.15, 0), "#b98a50"), painted(new CylinderGeometry(0.035, 0.17, 0.34, 10).scale(0.55, 1, 1).translate(0, -0.92, 0), "#d8b15c"), painted(new CylinderGeometry(0.042, 0.042, 0.06, 8).translate(0, -0.75, 0), "#7c3f2a")]),
};
// How far each is turned away from the arm
const HELD = { racket: 0.75, bat: 0.2 };
const HOLDERS = Object.keys(GEAR).map((name) => [name, players.filter((p) => p.gear === name)]).filter(([, list]) => list.length);
const ballShape = new SphereGeometry(1, 10, 8), BALLS = [[0.2, "#ffffff"], [0.4, "#d9762b"], [0.6, "#f3ead2"], [0.8, "#d8ee4a"], [1, "#a8231d"], [1.2, "#bfe6fb"]].map(([to, c]) => [to, new Color(c)]);
// A fallen leaf, a little folded along its middle
const leafShape = new BufferGeometry().setAttribute("position", new Float32BufferAttribute([1, 0, 0, 0.1, 0.16, 0.5, -1, 0, 0, 1, 0, 0, -1, 0, 0, 0.1, 0.16, -0.5], 3));
leafShape.computeVertexNormals();
const LEAF = ["#c98a2b", "#b5652a", "#d9ab3f", "#94702c", "#a84f27", "#8d8a36", "#5f9a3d"].map((c) => new Color(c)), BLOOM = ["#e8578a", "#f2c230", "#f4f4f2", "#9a63d1", "#e5533d"].map((c) => new Color(c));
const shade = new CylinderGeometry(0.5, 0.5, 0.01, 14);
const SHADE = { car: [4.4, 2.2], cab: [5, 2.3], auto: [3, 1.8], motorbike: [2, 0.8], cycle: [1.7, 0.6], rider: [2.2, 0.9], sweeper: [3, 1.8], trike: [2, 1.1], person: [0.9, 0.8], courier: [1.1, 0.8] };
const CABS = Array.from({ length: COUNT.cab }, (_, i) => `cab${i}`);
function cabTag() {
  const c = document.createElement("canvas"), pen = c.getContext("2d");
  c.width = 400; c.height = 120;
  pen.fillStyle = "#0b6b53"; pen.beginPath(); pen.roundRect(4, 4, 392, 112, 40); pen.fill();
  pen.fillStyle = "#ffffff"; pen.font = "600 60px Inter, system-ui, sans-serif"; pen.textAlign = "center"; pen.textBaseline = "middle"; pen.fillText("Metro cab", 200, 64);
  const map = new CanvasTexture(c);
  map.colorSpace = SRGBColorSpace; map.anisotropy = 4;
  return map;
}
const holder = new Object3D();
holder.rotation.order = "YZX";
const hand = new Object3D(), grip = new Object3D();
hand.rotation.order = "YZX"; grip.rotation.order = "YZX"; hand.add(grip);

// Students and couriers on foot, cars, autos, motorbikes, cycles and delivery riders. Only drawn again while one of them can be seen.
export default memo(function Movers({ colours, moves }) {
  const get = useThree((s) => s.get), parts = useRef({}), movers = useRef(null), cabName = useMemo(cabTag, []);
  const keep = useMemo(() => Object.fromEntries([...NAMES, ...Object.keys(GEAR), "shades", "balls", "beams", "litter", "saplings", ...CABS].map((n) => [n, (el) => { parts.current[n] = el; }])), []);

  useEffect(() => {
    // Some walk in twos
    movers.current ??= Object.entries(COUNT).flatMap(([kind, count]) => Array.from({ length: count }, () => newMover(kind, KINDS[kind].walks ? Math.random() * 0.25 : 0)))
      .map((m, i, all) => (m.kind === "person" && i % 4 === 1 && all[i - 1].kind === "person" ? { ...m, mate: all[i - 1] } : m));
    const own = movers.current, all = [...own, ...players], m = parts.current, point = new Vector3();
    const isSeen = ({ at }) => { const p = point.set(at[0], 3, -at[1]).project(get().camera); return get().camera.isPerspectiveCamera ? p.z < 0.99995 && Math.abs(p.x) < 1.6 : Math.abs(p.x) < 1.15 && Math.abs(p.y) < 1.2; };
    const still = !moves;
    let isTinted = false;
    crowd.list = all;
    const draw = () => {
      const zoom = get().camera.isPerspectiveCamera ? 10 : get().camera.zoom, used = Object.fromEntries(NAMES.map((n) => [n, 0]));
      const big = { person: Math.min(1.6, Math.max(1.05, 6 / zoom)), other: Math.min(1.25, Math.max(1, 4 / zoom)) };
      let shades = 0, beams = 0;
      // The names of the cabs, always as large on the screen; in the game as large as a real sign
      const isGame = get().camera.isPerspectiveCamera;
      own.filter((o) => o.cab).forEach((o, i) => {
        const tag = m[`cab${i}`], wide = isGame ? 1.9 : 84 / zoom;
        tag.visible = o.size > 0.9 && !(o.cab.away > 0) && (isGame || zoom > 4.5);
        tag.scale.set(wide, wide * 0.3, 1); tag.position.set(o.at[0], stands(o).high + 2.25 * big.other + wide * 0.2, -o.at[1]);
      });
      all.forEach((o, i) => {
        if (o.size < 0.01 || (!still && !isSeen(o))) return;
        const { high, tip } = stands(o), kind = o.kind, size = KINDS[kind].walks ? big.person * o.tall : big.other, name = o.look || (kind === "person" ? PEOPLE[i % PEOPLE.length] : kind);
        if (o.work) m[name].geometry.attributes.work.setXYZW(used[name], ...o.work);
        if (KINDS[kind].walks) m[name].geometry.attributes.gait.setXYZW(used[name], o.phase, o.gait, o.lift || 0, o.size);
        else {
          m[name].geometry.attributes.rolled.setXYZ(used[name], (o.rolled || 0) / size, WHEELBASE[kind] ? Math.atan(WHEELBASE[kind] * (o.curve || 0)) : 0, 1 - o.size);
          if (lampsOn.value && BEAMS[kind]) { const [from, big2] = BEAMS[kind]; holder.position.set(o.at[0] + Math.cos(o.turn) * from * size, high + 0.07, -(o.at[1] + Math.sin(o.turn) * from * size)); holder.rotation.set(0, o.turn, tip); holder.scale.setScalar(big2 * size * o.size); holder.updateMatrix(); m.beams.setMatrixAt(beams++, holder.matrix); }
        }
        holder.position.set(o.at[0], high, -o.at[1]); holder.rotation.set(o.lean || 0, o.turn, tip + (o.nod || 0)); holder.scale.setScalar(size); holder.updateMatrix();
        holder.rotation.x = 0;
        m[name].setMatrixAt(used[name], holder.matrix); m[name].setColorAt(used[name], PAINTS[kind][Math.floor(o.tint * PAINTS[kind].length)]); used[name] += 1;
        holder.position.y += 0.03; holder.scale.set(size * o.size * SHADE[kind][0], 1, size * o.size * SHADE[kind][1]); holder.updateMatrix();
        m.shades.setMatrixAt(shades, holder.matrix); shades += 1;
      });
      for (const n of NAMES) { m[n].count = used[n]; m[n].visible = used[n] > 0; if (!used[n]) continue; if (isStaff(n)) m[n].geometry.attributes.work.needsUpdate = true; (m[n].geometry.attributes.gait || m[n].geometry.attributes.rolled).needsUpdate = true; m[n].instanceMatrix.needsUpdate = true; if (m[n].instanceColor) m[n].instanceColor.needsUpdate = true; }
      m.beams.count = beams; m.beams.instanceMatrix.needsUpdate = true;
      balls.forEach((b, i) => { holder.position.set(b.at[0], b.high, -b.at[1]); holder.rotation.set(0, 0, 0); holder.scale.setScalar(b.r * Math.min(2, Math.max(1.15, 14 / zoom))); holder.updateMatrix(); m.balls.setMatrixAt(i, holder.matrix); m.balls.setColorAt(i, BALLS.find(([to]) => b.tint <= to)[1]); });
      m.balls.instanceMatrix.needsUpdate = true;
      litter.forEach((l, i) => { holder.position.set(l.at[0], l.high, -l.at[1]); holder.rotation.set(l.tip, l.turn, l.tip); holder.scale.setScalar(Math.max(0.0001, l.r) * Math.min(1.8, Math.max(1, 14 / zoom))); holder.updateMatrix(); m.litter.setMatrixAt(i, holder.matrix); if (!isTinted) m.litter.setColorAt(i, LEAF[Math.floor(l.tint * LEAF.length)]); });
      saplings.forEach((l, i) => { holder.position.set(l.at[0], l.high, -l.at[1]); holder.rotation.set(0, l.tint * 6, 0); holder.scale.setScalar(Math.max(0.0001, l.size * 1.25)); holder.updateMatrix(); m.saplings.setMatrixAt(i, holder.matrix); if (!isTinted) m.saplings.setColorAt(i, BLOOM[Math.floor(l.tint * BLOOM.length)]); });
      m.litter.instanceMatrix.needsUpdate = true; m.saplings.instanceMatrix.needsUpdate = true; isTinted = true;
      for (const [name, list] of HOLDERS) { // at the end of the right arm, as high as it is lifted
        list.forEach((p, i) => {
          const a = LIFT * Math.abs(p.lift) + 0.15;
          hand.position.set(p.at[0], p.high, -p.at[1]); hand.rotation.set(0, p.turn, 0); hand.scale.setScalar(name === "cup" && !p.holds ? 0.0001 : big.person * p.tall);
          grip.position.set(Math.sin(a) * 0.52, SHOULDER - Math.cos(a) * 0.52, 0.245); grip.rotation.set(0, 0, name === "cup" ? 0 : a + HELD[name]); // a cup is always held upright
          if (p.work) { // the staff hold their tools where the hand really is; a mower stands on the ground
            if (name === "mower") grip.position.set(0, 0, 0); else grip.position.set(...handOf(p));
            grip.rotation.set(0, p.yaw, p.pitch);
          }
          hand.updateMatrixWorld(true); m[name].setMatrixAt(i, grip.matrixWorld);
        });
        m[name].instanceMatrix.needsUpdate = true;
      }
      m.shades.count = shades; m.shades.instanceMatrix.needsUpdate = true;
      askPicture(get());
    };
    draw();
    const endDetail = onDetail((isFar) => { for (const [n, , near] of MESHES) m[n].geometry = isFar ? FAR[n] : near; });
    const leave = () => { crowd.list = []; endDetail(); };
    if (still) return leave; // they are there, but stand still
    const end = onBeat((dt) => {
      play(dt); runTrains(dt);
      for (const o of own) {
        if (o.mate) walkWith(o, dt, all); else moveMover(o, dt, all);
        if (!KINDS[o.kind].walks) o.rolled = (o.rolled || 0) + o.speed * dt;
      }
      if (all.some(isSeen) || trains.some((t) => (t.speed > 0 && t.rests <= 0) && t.cars.some((c) => !c.isOut && isSeen(c))) || (isSpraying() && mistGuns.some(isSeen))) draw();
    });
    return () => { end(); leave(); };
  }, [get, moves, colours]);

  return (
    <>
      {MESHES.map(([n, count, geometry]) => <instancedMesh key={n} ref={keep[n]} args={[geometry, undefined, count]} frustumCulled={false} raycast={() => null}><meshLambertMaterial color={colours.flower} vertexColors onBeforeCompile={isStaff(n) ? works : isOnFoot(n) ? walks : drives} /></instancedMesh>)}
      {HOLDERS.map(([name, list]) => <instancedMesh key={name} ref={keep[name]} args={[GEAR[name], undefined, list.length]} frustumCulled={false} raycast={() => null}><meshLambertMaterial vertexColors side={DoubleSide} /></instancedMesh>)}
      {CABS.map((n) => <sprite key={n} ref={keep[n]} visible={false} renderOrder={4} raycast={() => null}><spriteMaterial map={cabName} transparent depthWrite={false} fog={false} toneMapped={false} /></sprite>)}
      <instancedMesh ref={keep.balls} args={[ballShape, undefined, balls.length]} frustumCulled={false} raycast={() => null}><meshLambertMaterial /></instancedMesh>
      <instancedMesh ref={keep.litter} args={[leafShape, undefined, litter.length]} frustumCulled={false} raycast={() => null}><meshLambertMaterial side={DoubleSide} /></instancedMesh>
      <instancedMesh ref={keep.saplings} args={[sapling, undefined, saplings.length]} frustumCulled={false} raycast={() => null}><meshLambertMaterial vertexColors onBeforeCompile={tintWhite} /></instancedMesh>
      <instancedMesh ref={keep.beams} args={[beam, undefined, DRIVEN]} count={0} frustumCulled={false} renderOrder={3} raycast={() => null}><meshBasicMaterial {...beamLook} /></instancedMesh>
      <instancedMesh ref={keep.shades} args={[shade, undefined, ALL]} frustumCulled={false} raycast={() => null}><meshBasicMaterial color="#000000" transparent opacity={0.2} depthWrite={false} /></instancedMesh>
    </>
  );
});
