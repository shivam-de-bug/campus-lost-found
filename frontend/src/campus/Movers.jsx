import { memo, useEffect, useMemo, useRef } from "react";
import { useThree } from "@react-three/fiber";
import { CylinderGeometry, Object3D, Vector3 } from "three";
import { KINDS, moveMover, newMover, stands } from "./traffic";
import { MODELS, PAINTS } from "./vehicles3d";

const weak = navigator.hardwareConcurrency <= 4 || navigator.deviceMemory <= 4;
const COUNT = weak ? { car: 4, auto: 2, motorbike: 3, cycle: 2, rider: 3, courier: 2, person: 16 } : { car: 7, auto: 4, motorbike: 5, cycle: 5, rider: 6, courier: 5, person: 40 };
const RATE = weak ? 20 : 30; // pictures a second
const MESHES = { car: COUNT.car, auto: COUNT.auto, motorbike: COUNT.motorbike, cycle: COUNT.cycle, rider: COUNT.rider, stepA: COUNT.person, stepB: COUNT.person, still: COUNT.person, courierA: COUNT.courier, courierB: COUNT.courier, courierStill: COUNT.courier };
const STEPS = { person: ["still", "stepA", "stepB"], courier: ["courierStill", "courierA", "courierB"] };
const ALL = Object.values(COUNT).reduce((a, b) => a + b);
const shade = new CylinderGeometry(0.5, 0.5, 0.01, 14);
const SHADE = { car: [4.4, 2.2], auto: [3, 1.8], motorbike: [2, 0.8], cycle: [1.7, 0.6], rider: [2.2, 0.9], person: [0.9, 0.8], courier: [1.1, 0.8] };
const holder = new Object3D();
holder.rotation.order = "YZX";

// Students and couriers on foot, cars, autos, motorbikes, cycles and delivery riders. Only drawn again while one of them can be seen.
export default memo(function Movers({ colours }) {
  const get = useThree((s) => s.get), parts = useRef({}), movers = useRef(null);
  const keep = useMemo(() => Object.fromEntries([...Object.keys(MESHES), "shades"].map((n) => [n, (el) => { parts.current[n] = el; }])), []);

  useEffect(() => {
    // Some walk in twos
    movers.current ??= Object.entries(COUNT).flatMap(([kind, count]) => Array.from({ length: count }, () => newMover(kind, KINDS[kind].walks ? Math.random() * 0.25 : 0)))
      .map((m, i, all) => (m.kind === "person" && i % 4 === 1 && all[i - 1].kind === "person" ? { ...m, mate: all[i - 1] } : m));
    const all = movers.current, m = parts.current, point = new Vector3();
    const isSeen = ({ at }) => { const p = point.set(at[0], 3, -at[1]).project(get().camera); return Math.abs(p.x) < 1.05 && Math.abs(p.y) < 1.1; };
    const draw = () => {
      const zoom = get().camera.zoom, used = Object.fromEntries(Object.keys(MESHES).map((n) => [n, 0]));
      const big = { person: Math.min(1.6, Math.max(1.05, 6 / zoom)), other: Math.min(1.25, Math.max(1, 4 / zoom)) };
      all.forEach((o, i) => {
        const { high, tip } = stands(o), kind = o.kind, size = Math.max(0.001, o.size * (KINDS[kind].walks ? big.person : big.other));
        const name = STEPS[kind]?.[o.speed === 0 ? 0 : 1 + (Math.floor(o.step / 0.62) % 2)] ?? kind;
        holder.position.set(o.at[0], high, -o.at[1]); holder.rotation.set(0, o.turn, tip); holder.scale.setScalar(size); holder.updateMatrix();
        m[name].setMatrixAt(used[name], holder.matrix); m[name].setColorAt(used[name], PAINTS[kind][Math.floor(o.tint * PAINTS[kind].length)]); used[name] += 1;
        holder.position.y += 0.03; holder.scale.set(size * SHADE[kind][0], 1, size * SHADE[kind][1]); holder.updateMatrix();
        m.shades.setMatrixAt(i, holder.matrix);
      });
      for (const n of Object.keys(MESHES)) { m[n].count = used[n]; m[n].instanceMatrix.needsUpdate = true; if (m[n].instanceColor) m[n].instanceColor.needsUpdate = true; }
      m.shades.instanceMatrix.needsUpdate = true;
      get().invalidate();
    };
    draw();
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return undefined; // they are there, but stand still
    let last = performance.now(), ask = requestAnimationFrame(function next(now) {
      ask = requestAnimationFrame(next);
      if (now - last < 1000 / RATE - 2) return;
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      for (const o of all) {
        if (o.mate) { const a = o.mate, s = 0.62; Object.assign(o, { way: a.way, speed: a.speed, step: a.step + 0.3, turn: a.turn, size: a.size, at: [a.at[0] - Math.sin(a.turn) * s, a.at[1] + Math.cos(a.turn) * s] }); } else moveMover(o, dt, all);
      }
      if (all.some(isSeen)) draw();
    });
    return () => cancelAnimationFrame(ask);
  }, [get]);

  return (
    <>
      {Object.entries(MESHES).map(([n, count]) => <instancedMesh key={n} ref={keep[n]} args={[MODELS[n], undefined, count]} frustumCulled={false} raycast={() => null}><meshLambertMaterial color={colours.flower} vertexColors /></instancedMesh>)}
      <instancedMesh ref={keep.shades} args={[shade, undefined, ALL]} frustumCulled={false} raycast={() => null}><meshBasicMaterial color="#000000" transparent opacity={0.2} depthWrite={false} /></instancedMesh>
    </>
  );
});
