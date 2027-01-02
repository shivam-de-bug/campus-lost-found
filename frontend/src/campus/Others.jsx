import { useEffect, useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import { Color, CylinderGeometry, InstancedBufferAttribute, Object3D, Vector3 } from "three";
import { SIZE } from "./explore";
import { drives, lampsOn, stepOn, walks } from "./gait";
import { BEAMS, beam, beamLook } from "./headlights";
import { levelAt } from "./levels";
import { colourOf } from "./live";
import { PLAYERS } from "./vehicles3d";

const MOST = 60, FAR = 25; // players at once, and metres from which a figure is put there instead of walking
const SHADE = { foot: [0.9, 0.8], cycle: [1.7, 0.6], motorbike: [2, 0.8], auto: [3, 1.8], car: [4.4, 2.2] };
const shade = new CylinderGeometry(0.5, 0.5, 0.01, 14), holder = new Object3D(), point = new Vector3(), colour = new Color();
holder.rotation.order = "YZX";

// One step towards where the player was last heard of
function glide(o, dt, highAt) {
  const was = o.at, k = 1 - Math.exp(-dt * 6), isOnFoot = o.ride === "foot";
  if (Math.hypot(o.to.at[0] - was[0], o.to.at[1] - was[1]) > FAR) { o.at = [...o.to.at]; o.turn = o.to.turn; o.high = null; }
  else o.at = [was[0] + (o.to.at[0] - was[0]) * k, was[1] + (o.to.at[1] - was[1]) * k];
  const gone = o.high === null ? 0 : Math.hypot(o.at[0] - was[0], o.at[1] - was[1]), back = (o.at[0] - was[0]) * Math.cos(o.turn) + (o.at[1] - was[1]) * Math.sin(o.turn) < 0 ? -1 : 1;
  o.rolled = (o.rolled || 0) + gone * back; o.fast = (o.fast || 0) + (gone / Math.max(dt, 0.001) - (o.fast || 0)) * Math.min(1, dt * 4);
  o.turn += Math.atan2(Math.sin(o.to.turn - o.turn), Math.cos(o.to.turn - o.turn)) * (1 - Math.exp(-dt * 8));
  const high = highAt(o.at), c = Math.cos(o.turn) * 1.2, s = Math.sin(o.turn) * 1.2;
  o.high = o.high === null ? high : o.high + (high - o.high) * Math.min(1, dt * 12);
  o.tip += ((isOnFoot ? 0 : Math.atan2(levelAt([o.at[0] + c, o.at[1] + s]) - levelAt([o.at[0] - c, o.at[1] - s]), 2.4)) - o.tip) * Math.min(1, dt * 8);
  if (isOnFoot) stepOn(o, Math.hypot(o.at[0] - was[0], o.at[1] - was[1]), dt, SIZE.foot);
}
// Puts a name above its figure
function place(el, o, camera, size) {
  if (o?.isInside) { // the own words, seen through the own eyes
    el.style.visibility = "visible"; el.style.transform = `translate(${size.width / 2}px, ${size.height * 0.68}px) translate(-50%, -100%)`;
    return;
  }
  if (o && o.high !== null) point.set(o.at[0], o.high + (o.ride === "foot" ? 2.9 : 3.1), -o.at[1]).project(camera);
  const isSeen = Boolean(o) && o.high !== null && point.z < 1 && Math.abs(point.x) < 1.1 && Math.abs(point.y) < 1.1;
  el.style.visibility = isSeen ? "visible" : "hidden";
  if (!isSeen) return;
  let x = ((point.x + 1) / 2) * size.width, y = ((1 - point.y) / 2) * size.height;
  if (el.querySelector(".cm-live-said")) { // what is said can be read as a whole: inside the screen, and on phones below the card
    const half = el.offsetWidth / 2 + 8, card = size.width < 700 ? el.parentElement.nextElementSibling : null;
    x = Math.min(size.width - half, Math.max(half, x));
    y = Math.max(y, el.offsetHeight + 8 + (card ? card.offsetTop + card.offsetHeight : 0));
  }
  el.style.transform = `translate(${x}px, ${y}px) translate(-50%, -100%)`;
}

// The others who play right now. Their places come a few times a second, so they glide from one to the next.
export default function Others({ game }) {
  const meshes = useRef({}), { live } = game;
  const looks = useMemo(() => Object.entries(PLAYERS).map(([ride, geometry]) => {
    const own = geometry.clone();
    if (ride === "foot") { own.deleteAttribute("act"); own.setAttribute("gait", new InstancedBufferAttribute(new Float32Array(MOST * 2), 2)); } else own.setAttribute("rolled", new InstancedBufferAttribute(new Float32Array(MOST), 1));
    return [ride, own];
  }), []);
  useEffect(() => () => looks.forEach(([, g]) => g.dispose()), [looks]);

  useFrame(({ camera }, delta) => {
    const isStreet = game.view.look === "eyes", dt = Math.min(delta, 0.1), used = Object.fromEntries(looks.map(([ride]) => [ride, 0])), m = meshes.current;
    let shades = 0, beams = 0;
    for (const [id, o] of live.others) {
      glide(o, dt, game.highAt);
      const isOnFoot = o.ride === "foot";
      if (isStreet && Math.hypot(o.at[0] - camera.position.x, o.at[1] + camera.position.z) < (!isOnFoot ? 2.4 : game.view.ride === "car" ? 2.3 : game.view.ride === "auto" ? 1.6 : 1.1)) continue; // nobody is inside what the player rides
      const n = used[o.ride]++, size = isOnFoot ? SIZE.foot : SIZE.other, mesh = m[o.ride];
      if (isOnFoot) mesh.geometry.attributes.gait.setXY(n, o.phase, o.gait);
      else {
        mesh.geometry.attributes.rolled.setX(n, o.rolled / size);
        if (lampsOn.value) { const [from, big] = BEAMS[o.ride]; holder.position.set(o.at[0] + Math.cos(o.turn) * from * size, o.high + 0.07, -(o.at[1] + Math.sin(o.turn) * from * size)); holder.rotation.set(0, o.turn, o.tip); holder.scale.setScalar(big * size); holder.updateMatrix(); m.beams.setMatrixAt(beams++, holder.matrix); }
      }
      holder.position.set(o.at[0], o.high, -o.at[1]); holder.rotation.set(0, o.turn, o.tip); holder.scale.setScalar(size); holder.updateMatrix();
      mesh.setMatrixAt(n, holder.matrix); mesh.setColorAt(n, colour.set(o.ride === "auto" ? "#ffffff" : colourOf(id)));
      holder.position.y += 0.03; holder.scale.set(size * SHADE[o.ride][0], 1, size * SHADE[o.ride][1]); holder.updateMatrix();
      m.shades.setMatrixAt(shades++, holder.matrix);
    }
    for (const [ride] of looks) { m[ride].count = used[ride]; m[ride].instanceMatrix.needsUpdate = true; if (m[ride].instanceColor) m[ride].instanceColor.needsUpdate = true; }
    for (const [ride] of looks) (m[ride].geometry.attributes.gait || m[ride].geometry.attributes.rolled).needsUpdate = true;
    m.beams.count = beams; m.beams.instanceMatrix.needsUpdate = true;
    m.shades.count = shades; m.shades.instanceMatrix.needsUpdate = true;
  }, -1);

  useFrame(({ camera, size }) => { // the names above them, after the camera has moved
    for (const [id, el] of live.tags) {
      place(el, id === live.view.me ? { at: game.me.at, high: game.me.high, ride: game.view.ride, isInside: game.view.look === "eyes" } : live.others.get(id), camera, size);
    }
  });

  return (
    <>
      {looks.map(([ride, geometry]) => (
        <instancedMesh key={ride} ref={(el) => { meshes.current[ride] = el; }} args={[geometry, undefined, MOST]} count={0} frustumCulled={false} raycast={() => null}><meshLambertMaterial onBeforeCompile={ride === "foot" ? walks : drives} vertexColors /></instancedMesh>
      ))}
      <instancedMesh ref={(el) => { meshes.current.beams = el; }} args={[beam, undefined, MOST]} count={0} frustumCulled={false} renderOrder={3} raycast={() => null}><meshBasicMaterial {...beamLook} /></instancedMesh>
      <instancedMesh ref={(el) => { meshes.current.shades = el; }} args={[shade, undefined, MOST]} count={0} frustumCulled={false} raycast={() => null}><meshBasicMaterial color="#000000" transparent opacity={0.22} depthWrite={false} /></instancedMesh>
    </>
  );
}
