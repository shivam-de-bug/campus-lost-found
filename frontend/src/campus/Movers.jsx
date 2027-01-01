import { memo, useEffect, useMemo, useRef } from "react";
import { useThree } from "@react-three/fiber";
import { CylinderGeometry, InstancedBufferAttribute, Object3D, Vector3 } from "three";
import { tintWhite, walks } from "./gait";
import { surfaceAt } from "./surface";
import { KINDS, crowd, moveMover, newMover, player, stands } from "./traffic";
import { MODELS, PAINTS } from "./vehicles3d";

const weak = navigator.hardwareConcurrency <= 4 || navigator.deviceMemory <= 4;
const COUNT = weak ? { car: 4, auto: 2, motorbike: 3, cycle: 2, rider: 3, courier: 2, person: 16 } : { car: 7, auto: 4, motorbike: 5, cycle: 5, rider: 6, courier: 5, person: 40 };
const RATE = weak ? 20 : 30; // pictures a second
// The model with room for the step of each one
function walking(name, count) { const g = MODELS[name].clone(); g.setAttribute("gait", new InstancedBufferAttribute(new Float32Array(count * 2), 2)); return g; }
const isOnFoot = (name) => name === "courier" || name.startsWith("person");
// Students come in several looks, each with a mesh of its own
const PEOPLE = Object.keys(MODELS).filter((n) => n.startsWith("person"));
const MESHES = Object.entries(COUNT).flatMap(([kind, count]) => (kind === "person" ? PEOPLE : [kind]).map((name) => [name, count, isOnFoot(name) ? walking(name, count) : MODELS[name]]));
const NAMES = MESHES.map(([name]) => name);
const ALL = Object.values(COUNT).reduce((a, b) => a + b);
const shade = new CylinderGeometry(0.5, 0.5, 0.01, 14);
const SHADE = { car: [4.4, 2.2], auto: [3, 1.8], motorbike: [2, 0.8], cycle: [1.7, 0.6], rider: [2.2, 0.9], person: [0.9, 0.8], courier: [1.1, 0.8] };
const holder = new Object3D();
holder.rotation.order = "YZX";

// Students and couriers on foot, cars, autos, motorbikes, cycles and delivery riders. Only drawn again while one of them can be seen.
export default memo(function Movers({ colours, moves }) {
  const get = useThree((s) => s.get), parts = useRef({}), movers = useRef(null);
  const keep = useMemo(() => Object.fromEntries([...NAMES, "shades"].map((n) => [n, (el) => { parts.current[n] = el; }])), []);

  useEffect(() => {
    // Some walk in twos
    movers.current ??= Object.entries(COUNT).flatMap(([kind, count]) => Array.from({ length: count }, () => newMover(kind, KINDS[kind].walks ? Math.random() * 0.25 : 0)))
      .map((m, i, all) => (m.kind === "person" && i % 4 === 1 && all[i - 1].kind === "person" ? { ...m, mate: all[i - 1] } : m));
    const all = movers.current, m = parts.current, point = new Vector3();
    const isSeen = ({ at }) => { const p = point.set(at[0], 3, -at[1]).project(get().camera); return get().camera.isPerspectiveCamera ? p.z < 0.99995 && Math.abs(p.x) < 1.6 : Math.abs(p.x) < 1.15 && Math.abs(p.y) < 1.2; };
    const still = !moves;
    crowd.list = all;
    const draw = () => {
      const zoom = get().camera.isPerspectiveCamera ? 10 : get().camera.zoom, used = Object.fromEntries(NAMES.map((n) => [n, 0]));
      const big = { person: Math.min(1.6, Math.max(1.05, 6 / zoom)), other: Math.min(1.25, Math.max(1, 4 / zoom)) };
      let shades = 0;
      all.forEach((o, i) => {
        if (!still && !isSeen(o)) return;
        const { high, tip } = stands(o), kind = o.kind, size = Math.max(0.001, o.size * (KINDS[kind].walks ? big.person * o.tall : big.other)), name = kind === "person" ? PEOPLE[i % PEOPLE.length] : kind;
        if (KINDS[kind].walks) m[name].geometry.attributes.gait.setXY(used[name], o.phase, o.gait);
        holder.position.set(o.at[0], high, -o.at[1]); holder.rotation.set(0, o.turn, tip); holder.scale.setScalar(size); holder.updateMatrix();
        m[name].setMatrixAt(used[name], holder.matrix); m[name].setColorAt(used[name], PAINTS[kind][Math.floor(o.tint * PAINTS[kind].length)]); used[name] += 1;
        holder.position.y += 0.03; holder.scale.set(size * SHADE[kind][0], 1, size * SHADE[kind][1]); holder.updateMatrix();
        m.shades.setMatrixAt(shades, holder.matrix); shades += 1;
      });
      for (const n of NAMES) { m[n].count = used[n]; if (m[n].geometry.attributes.gait) m[n].geometry.attributes.gait.needsUpdate = true; m[n].instanceMatrix.needsUpdate = true; if (m[n].instanceColor) m[n].instanceColor.needsUpdate = true; }
      m.shades.count = shades; m.shades.instanceMatrix.needsUpdate = true;
      get().invalidate();
    };
    draw();
    const leave = () => { crowd.list = []; };
    if (still) return leave; // they are there, but stand still
    let last = performance.now(), ask = requestAnimationFrame(function next(now) {
      ask = requestAnimationFrame(next);
      if (now - last < (player.size > 0 ? 0 : 1000 / RATE - 2)) return; // in the game with every picture, as the map moves along
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      for (const o of all) {
        if (o.mate) { const a = o.mate, s = 0.68, at = [a.at[0] + Math.sin(a.turn) * s, a.at[1] - Math.cos(a.turn) * s]; Object.assign(o, { way: a.way, speed: a.speed, phase: a.phase + 1.9, gait: a.gait, turn: a.turn, size: a.size, at, high: o.high + (surfaceAt(at) - o.high) * Math.min(1, dt * 10) }); } else moveMover(o, dt, all);
      }
      if (all.some(isSeen)) draw();
    });
    return () => { cancelAnimationFrame(ask); leave(); };
  }, [get, moves]);

  return (
    <>
      {MESHES.map(([n, count, geometry]) => <instancedMesh key={n} ref={keep[n]} args={[geometry, undefined, count]} frustumCulled={false} raycast={() => null}><meshLambertMaterial color={colours.flower} vertexColors onBeforeCompile={isOnFoot(n) ? walks : tintWhite} /></instancedMesh>)}
      <instancedMesh ref={keep.shades} args={[shade, undefined, ALL]} frustumCulled={false} raycast={() => null}><meshBasicMaterial color="#000000" transparent opacity={0.2} depthWrite={false} /></instancedMesh>
    </>
  );
});
