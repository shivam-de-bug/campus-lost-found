// The camera of the two views from the street: from behind the player, and through their eyes
import { Euler, Fog, PerspectiveCamera, Quaternion, Vector3 } from "three";
import { RIDES, SIZE, isHidden } from "./explore";
import { surfaceAt } from "./surface";

const weak = navigator.hardwareConcurrency <= 4 || navigator.deviceMemory <= 4 || window.matchMedia("(pointer: coarse)").matches;
export const SEES = weak ? 85 : 115; // metres; what is further away fades into the air
const AWAY = { foot: [6, 1.75], cycle: [7, 1.9], motorbike: [7.4, 1.9], auto: [9, 2.2], car: [9.5, 2] }; // how far behind, and how high above the ground it looks
const EYES = { foot: [0, 1.66, 0, 0], cycle: [-0.56, 1.48, 0, 0.12], motorbike: [-0.56, 1.5, 0, 0.12], auto: [-0.08, 1.38, 0, 0.03], car: [-0.17, 1.25, 0.33, 0.03] }; // in the metres of the model: in front of its middle, high, and to the right; and how far one looks down by oneself
const still = window.matchMedia("(prefers-reduced-motion: reduce)");
const smooth = (k) => k * k * (3 - 2 * k);

export function newStreetCamera() {
  const camera = Object.assign(new PerspectiveCamera(58, 1, 0.12, 700), { manual: true });
  const n = { k: 0, eyes: 0, far: 0, wide: 0, tip: 0 }; // k: 0 above, 1 in the street; eyes: 0 behind, 1 in the head
  const t = { top: new Vector3(), at: new Vector3(), eye: new Vector3(), way: new Vector3(), to: new Quaternion(), turn: new Euler(0, 0, 0, "YXZ"), probe: new PerspectiveCamera() };
  return {
    camera,
    begin: (scene, air, isEyes) => { scene.fog = new Fog(air, SEES * 0.45, SEES * 0.94); if (n.k === 0) Object.assign(n, { far: 0, eyes: isEyes ? 1 : 0 }); },
    end: (scene) => { scene.fog = null; n.k = 0; },
    // False once it is back above
    follow: (game, size, dt) => {
      const { me, cam } = game, { ride, look } = game.view, isOn = look !== "top", { yaw, pitch } = game.look, big = ride === "foot" ? SIZE.foot : SIZE.other;
      n.k = Math.min(1, Math.max(0, n.k + (isOn ? dt : -dt) / 0.9));
      if (!isOn && n.k === 0) return false;
      if (isOn) n.eyes = Math.min(1, Math.max(0, n.eyes + (look === "eyes" ? dt : -dt) / 0.45));
      const k = smooth(n.k), e = smooth(n.eyes), fast = Math.abs(me.speed) / RIDES.car.speed;
      n.wide += (fast * (still.matches ? 0 : 9) - n.wide) * (1 - Math.exp(-dt * 3));
      camera.aspect = size.width / size.height;
      camera.fov = (camera.aspect < 1 ? 72 : 56) + n.wide * k;
      camera.updateProjectionMatrix();

      // From behind: as far back as no building is in between
      const [far, high] = AWAY[ride], rides = ride !== "foot";
      n.tip += ((rides ? me.tip * e : 0) - n.tip) * (1 - Math.exp(-dt * 10));
      const down = pitch - n.tip + (EYES[ride][3] - (still.matches ? 0 : me.nod * 0.35)) * e, x = me.at[0], y = me.at[1], base = me.high + high * (rides ? 1 : SIZE.foot / 1.15);
      t.way.set(Math.cos(yaw) * Math.cos(down), -Math.sin(down), -Math.sin(yaw) * Math.cos(down));
      let free = far;
      for (let d = 0.5; d <= far; d += 0.5) {
        const at = [x - t.way.x * d, y + t.way.z * d];
        if (isHidden(at, base - t.way.y * d)) { free = Math.max(0.9, d - 0.7); break; }
      }
      n.far = n.far ? n.far + (free - n.far) * (1 - Math.exp(-dt * (free < n.far ? 22 : 3))) : free;
      t.at.set(x, base, -y).addScaledVector(t.way, -n.far);
      t.at.y = Math.max(t.at.y, surfaceAt([t.at.x, -t.at.z]) + 0.5);
      // Through the eyes, which go up and down with every step
      const [ahead, tall, right] = EYES[ride], hums = rides && ride !== "cycle" && !still.matches ? Math.sin(performance.now() * 0.06) * 0.0012 : 0, c = Math.cos(me.turn) * big, s = Math.sin(me.turn) * big, bob = rides || still.matches ? 0 : Math.abs(Math.sin(me.phase)) * 0.05 * Math.min(1, me.gait);
      t.eye.set(x + c * ahead + s * right, me.high + tall * big + bob + hums + Math.sin(me.tip) * ahead, -(y + s * ahead - c * right));
      t.at.lerp(t.eye, e);
      t.to.setFromEuler(t.turn.set(-down, yaw - Math.PI / 2, rides ? -me.lean * 0.5 * e : 0));
      // On the way down it starts where the map was seen from
      if (k < 1) {
        const from = size.height / cam.zoom / (2 * Math.tan((camera.fov * Math.PI) / 360));
        t.probe.position.set(cam.at[0], cam.high + 1, -cam.at[1]);
        t.top.set(Math.sin(cam.tilt) * Math.sin(cam.turn), Math.cos(cam.tilt), Math.sin(cam.tilt) * Math.cos(cam.turn)).multiplyScalar(from).add(t.probe.position);
        t.eye.copy(t.probe.position); t.probe.position.copy(t.top); t.probe.lookAt(t.eye);
        t.at.lerpVectors(t.top, t.at, k); t.to.slerpQuaternions(t.probe.quaternion, t.to, k);
      }
      camera.position.copy(t.at); camera.quaternion.copy(t.to); camera.updateMatrixWorld();
      game.see(e * k > 0.93); // one does not see oneself
      return true;
    },
  };
}
