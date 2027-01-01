import { useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import { BackSide, Color, Float32BufferAttribute, Path, Shape, ShapeGeometry, SphereGeometry, Vector2 } from "three";
import { edge } from "./places";
import { newStreetCamera } from "./streetCamera";

// The sky, and the land around the campus
function Around({ colours }) {
  const sky = useMemo(() => {
    const g = new SphereGeometry(480, 24, 12), low = new Color(colours.air), high = new Color(colours.zenith), now = new Color(), p = g.attributes.position;
    g.setAttribute("color", new Float32BufferAttribute(Array.from({ length: p.count }, (_, i) => now.copy(low).lerp(high, Math.min(1, Math.max(0, p.getY(i) / 480 - 0.03) * 1.7)).toArray()).flat(), 3));
    return g;
  }, [colours]);
  const plain = useMemo(() => {
    const shape = new Shape([[-700, -700], [700, -700], [700, 700], [-700, 700]].map(([x, y]) => new Vector2(x, y)));
    shape.holes.push(new Path(edge.ring.map(([x, y]) => new Vector2(x, y))));
    return new ShapeGeometry(shape);
  }, []);
  const dome = useRef(null);
  useEffect(() => () => sky.dispose(), [sky]);
  useEffect(() => () => plain.dispose(), [plain]);
  useFrame(({ camera }) => dome.current.position.copy(camera.position));
  return (
    <>
      <mesh ref={dome} geometry={sky} frustumCulled={false} renderOrder={-10} raycast={() => null}><meshBasicMaterial vertexColors side={BackSide} fog={false} depthWrite={false} /></mesh>
      <mesh geometry={plain} rotation-x={-Math.PI / 2} position-y={-0.4} raycast={() => null}><meshLambertMaterial color={colours.garden} /></mesh>
    </>
  );
}

// While somebody looks from the street the picture comes from a camera of its own, which comes down from the one of the map
export default function Street({ game, colours }) {
  const look = useSyncExternalStore(game.subscribe, () => game.view.look), isOn = look !== "top";
  const get = useThree((s) => s.get), set = useThree((s) => s.set);
  const [isOpen, setOpen] = useState(isOn); // stays until the camera is back above
  if (isOn && !isOpen) setOpen(true);
  const [street] = useState(newStreetCamera);

  useLayoutEffect(() => {
    if (!isOpen) return undefined;
    const { camera, scene } = get();
    set({ camera: street.camera });
    return () => { set({ camera }); street.end(scene); game.see(false); get().invalidate(); };
  }, [isOpen, street, get, set, game]);
  useLayoutEffect(() => { if (isOpen) street.begin(get().scene, colours.air, game.view.look === "eyes"); }, [isOpen, colours, street, get, game]);

  // After the player has moved, and before the names are put in their places
  useFrame(({ size }, delta) => { if (isOpen && !street.follow(game, size, Math.min(delta, 0.05))) setOpen(false); }, -0.5);

  return isOpen ? <Around colours={colours} /> : null;
}
