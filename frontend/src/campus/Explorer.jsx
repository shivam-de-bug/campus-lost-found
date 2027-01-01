import { useEffect, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import { ConeGeometry, CylinderGeometry, DoubleSide, Color, GreaterDepth, InstancedBufferAttribute, RingGeometry, Vector3 } from "three";
import { amphitheatre } from "./amphitheatre3d";
import { SIZE } from "./explore";
import { tintWhite, walks } from "./gait";
import { landmark } from "./landmark3d";
import { baseOf, levelAt } from "./levels";
import { placeById } from "./places";
import { closeHole, moveHole } from "./seeThrough";
import { showNear } from "./near";
import { MODELS, THINGS } from "./vehicles3d";

const shade = new CylinderGeometry(0.5, 0.5, 0.01, 16), halo = new RingGeometry(1.25, 1.6, 32).rotateX(-Math.PI / 2), beam = new CylinderGeometry(0.9, 0.9, 9, 20, 1, true).translate(0, 4.5, 0);
const arrow = new ConeGeometry(0.7, 1.5, 3).rotateZ(-Math.PI / 2).scale(1, 0.15, 1);
const SHADE = { foot: [0.9, 0.8], cycle: [1.7, 0.6], motorbike: [2, 0.8], auto: [3, 1.8], car: [4.4, 2.2] };
const SHIRT = "#10b981", OWN = new Color(SHIRT), PLAIN = new Color("#ffffff");
const walker = MODELS.person.clone();
walker.setAttribute("gait", new InstancedBufferAttribute(new Float32Array(2), 2));
const LOOKS = { foot: walker, cycle: MODELS.cycle, motorbike: MODELS.motorbike, auto: MODELS.auto, car: MODELS.car };

// One can walk on the steps and the stage of the amphitheatre and around the sign: how high they are at a point
// Their triangles are sorted by metre of ground, so that only a few have to be looked at.
const climbable = [["amphitheatre", amphitheatre], ["iiitd-sign", landmark]].map(([id, parts]) => {
  const place = placeById.get(id);
  return { box: place.box, base: baseOf(place), parts, metres: null };
});
function sortMetres(parts) {
  const metres = new Map();
  for (const { geometry } of parts) {
    const p = geometry.attributes.position, index = geometry.index?.array, total = index ? index.length : p.count;
    for (let i = 0; i < total; i += 3) {
      const t = [0, 1, 2].flatMap((n) => { const v = index ? index[i + n] : i + n; return [p.getX(v), p.getY(v), p.getZ(v)]; });
      for (let x = Math.floor(Math.min(t[0], t[3], t[6])); x <= Math.max(t[0], t[3], t[6]); x += 1) for (let z = Math.floor(Math.min(t[2], t[5], t[8])); z <= Math.max(t[2], t[5], t[8]); z += 1) {
        const key = x * 4096 + z;
        if (metres.has(key)) metres.get(key).push(t); else metres.set(key, [t]);
      }
    }
  }
  return metres;
}
function floorAt([x, y]) {
  const own = climbable.find(({ box }) => x > box.left - 2 && x < box.right + 2 && y > box.bottom - 2 && y < box.top + 2);
  if (!own) return undefined;
  own.metres ??= sortMetres(own.parts);
  const z = -y;
  let high = -Infinity;
  for (const [ax, ay, az, bx, by, bz, cx, cy, cz] of own.metres.get(Math.floor(x) * 4096 + Math.floor(z)) || []) {
    const whole = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz);
    if (Math.abs(whole) < 1e-9) continue; // an upright wall
    const a = ((bz - cz) * (x - cx) + (cx - bx) * (z - cz)) / whole, b = ((cz - az) * (x - cx) + (ax - cx) * (z - cz)) / whole;
    if (a >= 0 && b >= 0 && a + b <= 1) high = Math.max(high, a * ay + b * by + (1 - a - b) * cy);
  }
  return high > -Infinity ? high + own.base + 0.02 : undefined;
}

// The ground that is on the screen: its middle, and how far it reaches
const MARGIN = 26; // metres more, for what is tall and for the way until it is looked up again
const corner = new Vector3(), looking = new Vector3();
function groundSeen(camera, high) {
  camera.getWorldDirection(looking);
  const ends = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([x, y]) => { corner.set(x, y, 0).unproject(camera); const k = (high - corner.y) / looking.y; return [corner.x + looking.x * k, corner.z + looking.z * k]; });
  const at = [0, 1].map((i) => ends.reduce((sum, e) => sum + e[i], 0) / 4);
  return { at, r: Math.max(...ends.map((e) => Math.hypot(e[0] - at[0], e[1] - at[1]))) + MARGIN };
}
const SPREAD = 190; // metres; a view wider than this shows most of the campus anyway

// The player, what they look for or carry, and an arrow that shows the way
export default function Explorer({ game, colours }) {
  const me = useRef(null), looks = useRef({}), under = useRef(null), points = useRef(null), goal = useRef(null), things = useRef({}), time = useRef(0);

  useEffect(() => { game.setFloor(floorAt); return () => { game.leave(); closeHole(); showNear(null); }; }, [game]);

  // Before the camera is moved, so that both belong to the same moment
  useFrame(({ invalidate }, delta) => {
    const dt = Math.min(delta, 0.05);
    for (let left = dt; left > 0; left -= 0.02) game.step(Math.min(left, 0.02)); // short steps, so that nobody jumps through a wall
    game.think();
    time.current += dt;
    const { at, turn, tip, lean, high, phase, gait } = game.me, { ride, errand } = game.view;
    me.current.position.set(at[0], high, -at[1]); me.current.rotation.set(lean, turn, tip, "YZX"); me.current.scale.setScalar(ride === "foot" ? SIZE.foot : SIZE.other);
    const steps = looks.current.foot.children[0].geometry.attributes.gait;
    steps.setXY(0, phase, gait); steps.needsUpdate = true;
    for (const [name, el] of Object.entries(looks.current)) if (el) el.visible = name === ride;
    under.current.position.set(at[0], high + 0.03, -at[1]); under.current.rotation.y = turn; under.current.scale.set(SHADE[ride][0], 1, SHADE[ride][1]);

    const { aim } = game, far = aim ? Math.hypot(aim[0] - at[0], aim[1] - at[1]) : 0;
    points.current.visible = far > 2;
    if (far > 2) {
      const way = Math.atan2(aim[1] - at[1], aim[0] - at[0]), off = ride === "foot" ? 2 : ride === "car" ? 3.6 : 2.8;
      points.current.position.set(at[0] + Math.cos(way) * off, high + 0.35, -(at[1] + Math.sin(way) * off)); points.current.rotation.y = way;
    }
    const to = errand.has ? placeById.get(errand.to) : null, spot = to ? to.entrances?.[0]?.at || to.at : errand.at;
    goal.current.visible = !to;
    if (!to) goal.current.position.set(spot[0], levelAt(spot) + 0.6, -spot[1]);
    for (const [name, el] of Object.entries(things.current)) if (el) {
      el.visible = name === errand.thing;
      if (!el.visible) continue;
      if (errand.has) el.position.set(at[0], high + (ride === "foot" ? 2.1 : 2.3), -at[1]); // carried
      else el.position.set(spot[0], levelAt(spot) + 1 + Math.sin(time.current * 2.5) * 0.15, -spot[1]);
      el.rotation.y = time.current * 1.2;
      el.scale.setScalar(errand.has ? 1 : 1.9);
    }
    invalidate();
  }, -1);

  const area = useRef(null);
  useFrame((state) => { // after the camera has moved
    moveHole(state, game.me.at, game.me.high);
    const now = groundSeen(state.camera, game.me.high), last = area.current;
    if (now.r > SPREAD) { if (last) { area.current = null; showNear(null); } } else if (!last || Math.hypot(now.at[0] - last.at[0], now.at[1] - last.at[1]) > 8 || now.r > last.r + 4 || now.r < last.r - 20) { area.current = now; showNear(now); }
  });

  return (
    <>
      <group ref={me}>
        {Object.entries(LOOKS).map(([ride, geometry]) => (
          <group key={ride} ref={(el) => { looks.current[ride] = el; }} visible={false}>
            {/* First its outline where something hides it, then the model itself */}
            <instancedMesh args={[geometry, undefined, 1]} frustumCulled={false} renderOrder={8} raycast={() => null}><meshBasicMaterial onBeforeCompile={ride === "foot" ? walks : tintWhite} color={SHIRT} transparent opacity={0.55} depthFunc={GreaterDepth} depthWrite={false} /></instancedMesh>
            <instancedMesh ref={(el) => { el?.setColorAt(0, ride === "auto" ? PLAIN : OWN); }} args={[geometry, undefined, 1]} frustumCulled={false} renderOrder={9} raycast={() => null}><meshLambertMaterial onBeforeCompile={ride === "foot" ? walks : tintWhite} vertexColors transparent /></instancedMesh>
          </group>
        ))}
      </group>
      <mesh ref={under} geometry={shade} raycast={() => null}><meshBasicMaterial color="#000000" transparent opacity={0.25} depthWrite={false} /></mesh>
      <mesh ref={points} geometry={arrow} renderOrder={10} raycast={() => null}><meshBasicMaterial color={colours.route} transparent depthTest={false} depthWrite={false} /></mesh>
      <group ref={goal}>
        <mesh geometry={halo} renderOrder={7} raycast={() => null}><meshBasicMaterial color={colours.ring} transparent opacity={0.9} depthTest={false} depthWrite={false} /></mesh>
        <mesh geometry={beam} renderOrder={7} raycast={() => null}><meshBasicMaterial color={colours.ring} transparent opacity={0.3} side={DoubleSide} depthTest={false} depthWrite={false} /></mesh>
      </group>
      {Object.entries(THINGS).map(([name, geometry]) => <mesh key={name} ref={(el) => { things.current[name] = el; }} geometry={geometry} visible={false} raycast={() => null}><meshLambertMaterial vertexColors /></mesh>)}
    </>
  );
}
