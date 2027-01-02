import { useEffect, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import { ConeGeometry, CylinderGeometry, DoubleSide, Color, GreaterDepth, InstancedBufferAttribute, RingGeometry, Vector3 } from "three";
import { amphitheatre } from "./amphitheatre3d";
import Cockpit from "./Cockpit";
import { SIZE } from "./explore";
import { acts, drives, lampsOn } from "./gait";
import { listen } from "./engines";
import { BEAMS, beam as roadLight, beamLook } from "./headlights";
import { landmark } from "./landmark3d";
import { baseOf, levelAt } from "./levels";
import { placeById } from "./places";
import { closeHole, moveHole } from "./seeThrough";
import { showNear } from "./near";
import { SEES } from "./streetCamera";
import { PLAYERS, THINGS, bagAt } from "./vehicles3d";

const shade = new CylinderGeometry(0.5, 0.5, 0.01, 16), halo = new RingGeometry(1.25, 1.6, 32).rotateX(-Math.PI / 2), beam = new CylinderGeometry(0.9, 0.9, 9, 20, 1, true).translate(0, 4.5, 0);
const arrow = new ConeGeometry(0.7, 1.5, 3).rotateZ(-Math.PI / 2).scale(1, 0.15, 1);
const SHADE = { foot: [0.9, 0.8], cycle: [1.7, 0.6], motorbike: [2, 0.8], auto: [3, 1.8], car: [4.4, 2.2] };
const SHIRT = "#10b981", OWN = new Color(SHIRT), PLAIN = new Color("#ffffff");
const walker = PLAYERS.foot;
walker.setAttribute("gait", new InstancedBufferAttribute(new Float32Array(2), 2));
walker.setAttribute("act", new InstancedBufferAttribute(new Float32Array(3), 3));
for (const [ride, g] of Object.entries(PLAYERS)) if (ride !== "foot") g.setAttribute("rolled", new InstancedBufferAttribute(new Float32Array(2), 2));
const LOOKS = PLAYERS;
const ease = (k) => k * k * (3 - 2 * k), part = (t, from, to) => ease(Math.min(1, Math.max(0, (t - from) / (to - from))));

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
  const me = useRef(null), looks = useRef({}), under = useRef(null), points = useRef(null), goal = useRef(null), glow = useRef(null), things = useRef({}), time = useRef(0), rolled = useRef(0), steer = useRef({ now: 0, turn: 0 }), ahead = useRef(null);

  useEffect(() => { game.setFloor(floorAt); return () => { game.leave(); closeHole(); showNear(null); }; }, [game]);

  // Before the camera is moved, so that both belong to the same moment
  useFrame(({ camera, invalidate }, delta) => {
    const dt = Math.min(delta, 0.05);
    for (let left = dt; left > 0; left -= 0.02) game.step(Math.min(left, 0.02)); // short steps, so that nobody jumps through a wall
    game.think();
    listen(game, camera);
    rolled.current += game.me.speed * dt;
    time.current += dt;
    const { at, turn, tip, lean, high, phase, gait } = game.me, { ride, errand } = game.view;
    me.current.position.set(at[0], high, -at[1]); me.current.rotation.set(lean + Math.sin(game.me.jolt * 14) * game.me.jolt * 0.16, turn, tip + game.me.nod + Math.sin(game.me.jolt * Math.PI) * 0.2, "YZX"); me.current.scale.setScalar(ride === "foot" ? SIZE.foot : SIZE.other);
    if (ride !== "foot") { const own = looks.current[ride].children[0].geometry.attributes.rolled; own.setXY(0, rolled.current / SIZE.other, ride === "car" ? steer.current.now : 0); own.needsUpdate = true; }
    // The front wheels of the car turn into the bend
    const bend = Math.atan2(Math.sin(turn - steer.current.turn), Math.cos(turn - steer.current.turn)), gone = game.me.speed * dt, wheels = Math.abs(gone) > 0.01 ? Math.max(-0.55, Math.min(0.55, Math.atan((2.44 * bend) / gone))) : 0;
    steer.current.now += (wheels - steer.current.now) * (1 - Math.exp(-dt * 9)); steer.current.turn = turn;
    ahead.current.visible = ride !== "foot" && lampsOn.value > 0;
    if (ahead.current.visible) { ahead.current.position.set(BEAMS[ride][0], 0.08, 0); ahead.current.scale.setScalar(BEAMS[ride][1]); }
    const steps = looks.current.foot.children[0].geometry.attributes.gait;
    steps.setXY(0, phase, gait); steps.needsUpdate = true;
    // Bends down for what lies on the ground, holds out what is handed over, and breathes
    const { act } = game.me, t = act ? act.t : 0, moves = looks.current.foot.children[0].geometry.attributes.act, calm = 1 - Math.min(1, gait);
    moves.setXYZ(0, act?.takes ? part(t, 0, 0.3) * (1 - part(t, 0.42, 0.75)) : 0, act ? (act.takes ? part(t, 0, 0.3) : part(t, 0.15, 0.45)) * (1 - part(t, 0.6, 0.95)) : 0, Math.sin(time.current * 2.1) * 0.035 * calm); moves.needsUpdate = true;
    for (const [name, el] of Object.entries(looks.current)) if (el) el.visible = name === ride && !game.look.isInside;
    under.current.position.set(at[0], high + 0.03, -at[1]); under.current.rotation.y = turn; under.current.scale.set(SHADE[ride][0], 1, SHADE[ride][1]);

    const { aim } = game, far = aim ? Math.hypot(aim[0] - at[0], aim[1] - at[1]) : 0;
    points.current.visible = far > 2;
    if (far > 2) {
      const way = Math.atan2(aim[1] - at[1], aim[0] - at[0]), off = ride === "foot" ? 2 : ride === "car" ? 3.6 : 2.8;
      points.current.position.set(at[0] + Math.cos(way) * off, high + 0.35, -(at[1] + Math.sin(way) * off)); points.current.rotation.y = way;
    }
    const to = errand?.has ? placeById.get(errand.to) : null, spot = to ? to.entrances?.[0]?.at || to.at : errand?.at;
    goal.current.visible = Boolean(errand) && !to && !act;
    if (errand && !to) goal.current.position.set(spot[0], levelAt(spot) + 0.6, -spot[1]);
    for (const [name, el] of Object.entries(things.current)) if (el) {
      const opening = bagAt[ride] || [0, 1.5], size = ride === "foot" ? SIZE.foot : SIZE.other, isMoved = act?.thing === name;
      el.visible = isMoved || (name === errand?.thing && (!errand.has || Boolean(bagAt[ride]))); // in a car the bag is not seen
      if (!el.visible) continue;
      const bag = [at[0] + Math.cos(turn) * opening[0] * size, high + opening[1] * size, -(at[1] + Math.sin(turn) * opening[0] * size)];
      el.rotation.set(0, time.current * 1.2, 0);
      if (isMoved) { // in a bow into the bag or out of it
        const k = act.takes ? part(t, 0.3, 0.9) : 1 - part(t, 0.1, 0.8), from = [act.at[0], act.high, -act.at[1]], big = act.takes ? 1.9 : 1.2;
        el.position.set(from[0] + (bag[0] - from[0]) * k, from[1] + (bag[1] - from[1]) * k + Math.sin(k * Math.PI) * 1.3, from[2] + (bag[2] - from[2]) * k);
        el.scale.setScalar((big + (0.55 - big) * k) * (act.takes ? 1 : 1 - part(t, 0.85, 1)));
      } else if (errand.has) { el.position.set(...bag); el.rotation.set(0, turn, 0.25, "YZX"); el.scale.setScalar(0.55); } // looks out of the bag
      else { el.position.set(spot[0], levelAt(spot) + 1 + Math.sin(time.current * 2.5) * 0.15, -spot[1]); el.scale.setScalar(1.9); }
    }
    // A ring of light that spreads where something was picked up or handed over
    glow.current.visible = Boolean(act) && t > 0.3;
    if (glow.current.visible) { const k = (t - 0.3) / 0.7; glow.current.position.set(act.at[0], act.high - 0.9, -act.at[1]); glow.current.scale.setScalar(0.5 + ease(k) * 2); glow.current.children[0].material.opacity = (1 - k) * 0.9; }
    invalidate();
  }, -1);

  const area = useRef(null);
  useFrame((state) => { // after the camera has moved
    const isStreet = state.camera.isPerspectiveCamera;
    if (isStreet) closeHole(); else moveHole(state, game.me.at, game.me.high);
    const now = isStreet ? { at: [state.camera.position.x, state.camera.position.z], r: SEES } : groundSeen(state.camera, game.me.high), last = area.current;
    if (now.r > SPREAD) { if (last) { area.current = null; showNear(null); } } else if (!last || Math.hypot(now.at[0] - last.at[0], now.at[1] - last.at[1]) > 8 || now.r > last.r + 4 || now.r < last.r - 20) { area.current = now; showNear(now); }
  });

  return (
    <>
      <group ref={me}>
        {Object.entries(LOOKS).map(([ride, geometry]) => (
          <group key={ride} ref={(el) => { looks.current[ride] = el; }} visible={false}>
            {/* First its outline where something hides it, then the model itself */}
            <instancedMesh args={[geometry, undefined, 1]} frustumCulled={false} renderOrder={8} raycast={() => null}><meshBasicMaterial onBeforeCompile={ride === "foot" ? acts : drives} color={SHIRT} transparent opacity={0.55} depthFunc={GreaterDepth} depthWrite={false} /></instancedMesh>
            <instancedMesh ref={(el) => { el?.setColorAt(0, ride === "auto" ? PLAIN : OWN); }} args={[geometry, undefined, 1]} frustumCulled={false} renderOrder={9} raycast={() => null}><meshLambertMaterial onBeforeCompile={ride === "foot" ? acts : drives} vertexColors transparent /></instancedMesh>
          </group>
        ))}
        <mesh ref={ahead} geometry={roadLight} visible={false} renderOrder={3} raycast={() => null}><meshBasicMaterial {...beamLook} /></mesh>
        <Cockpit game={game} />
      </group>
      <mesh ref={under} geometry={shade} raycast={() => null}><meshBasicMaterial color="#000000" transparent opacity={0.25} depthWrite={false} /></mesh>
      <mesh ref={points} geometry={arrow} renderOrder={10} raycast={() => null}><meshBasicMaterial color={colours.route} transparent depthTest={false} depthWrite={false} /></mesh>
      <group ref={glow} visible={false}><mesh geometry={halo} renderOrder={7} raycast={() => null}><meshBasicMaterial color={colours.ring} transparent depthTest={false} depthWrite={false} /></mesh></group>
      <group ref={goal}>
        <mesh geometry={halo} renderOrder={7} raycast={() => null}><meshBasicMaterial color={colours.ring} transparent opacity={0.9} depthTest={false} depthWrite={false} /></mesh>
        <mesh geometry={beam} renderOrder={7} raycast={() => null}><meshBasicMaterial color={colours.ring} transparent opacity={0.3} side={DoubleSide} depthTest={false} depthWrite={false} /></mesh>
      </group>
      {Object.entries(THINGS).map(([name, geometry]) => <mesh key={name} ref={(el) => { things.current[name] = el; }} geometry={geometry} visible={false} renderOrder={10} raycast={() => null}><meshLambertMaterial vertexColors transparent /></mesh>)}
    </>
  );
}
