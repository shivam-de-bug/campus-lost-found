import { useRef } from "react";
import { useFrame } from "@react-three/fiber";
import { Euler, Quaternion, Vector3 } from "three";
import { ARMS, COCKPITS, SWEEP } from "./cockpits3d";
import { RIDES } from "./explore";

const UP = new Vector3(0, 1, 0), hand = new Vector3(), elbow = new Vector3(), way = new Vector3(), held = new Quaternion(), turned = new Euler(0, 0, 0, "ZYX");
const Look = () => <meshLambertMaterial vertexColors />;

// The front of what the player rides, as they see it: the bar or wheel turns, the hands hold on to it, and the needle shows the speed
export default function Cockpit({ game }) {
  const parts = useRef({});
  const keep = (ride, name) => (el) => { (parts.current[ride] ??= {})[name] = el; };
  useFrame(() => {
    const { me, look, view } = game;
    for (const [ride, { elbows, hands, middle = 0, steer, dial }] of Object.entries(COCKPITS)) {
      const own = parts.current[ride], isOn = Boolean(look.isInside) && view.ride === ride;
      own.all.visible = isOn;
      if (!isOn) continue;
      turned.set(0, -me.wheel * steer.most, steer.lean);
      own.steer.rotation.copy(turned);
      held.setFromEuler(turned);
      for (const s of [-1, 1]) {
        hand.set(hands[0], hands[1], s * hands[2]).applyQuaternion(held).add(way.set(...steer.at));
        elbow.set(elbows[0], elbows[1], middle + s * elbows[2]);
        way.copy(hand).sub(elbow);
        const arm = own[s], long = way.length();
        arm.position.copy(elbow); arm.scale.set(1, long - 0.02, 1); arm.quaternion.setFromUnitVectors(UP, way.divideScalar(long));
      }
      if (dial) own.needle.rotation.y = SWEEP * (1 - 2 * Math.min(1, Math.abs(me.speed) / (RIDES[ride].speed * 1.15)));
    }
  }, -0.25);
  return Object.entries(COCKPITS).map(([ride, { body, steer, dial, skin }]) => {
    const needle = dial && <group position={dial.at} rotation-z={dial.lean}><mesh ref={keep(ride, "needle")} geometry={dial.needle} frustumCulled={false} raycast={() => null}><Look /></mesh></group>;
    return (
      <group key={ride} ref={keep(ride, "all")} visible={false}>
        <mesh geometry={body} frustumCulled={false} raycast={() => null}><Look /></mesh>
        <group ref={keep(ride, "steer")} position={steer.at} rotation-order="ZYX">
          <mesh geometry={steer.parts} frustumCulled={false} raycast={() => null}><Look /></mesh>
          {dial?.turns && needle}
        </group>
        {!dial?.turns && needle}
        {[-1, 1].map((s) => <mesh key={s} ref={keep(ride, s)} geometry={skin ? ARMS.bare : ARMS.jacket} frustumCulled={false} raycast={() => null}><Look /></mesh>)}
      </group>
    );
  });
}
