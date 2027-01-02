// The glow around the chosen place: a bright line with a soft edge. Around a building it follows walls and roofs, around
// open ground its border. The place itself keeps its own colours.
import { useEffect, useMemo, useRef, useState } from "react";
import { BackSide, BufferGeometry, Float32BufferAttribute, LessDepth } from "three";
import { useFade } from "./fade";
import { buildings, ribbon } from "./geometry3d";
import { placeById } from "./places";

// How far out, and how strong. From the line to its soft edge
const AROUND = [[0.5, 1], [1.2, 0.5], [2.1, 0.26]], ALONG = [[1, 1], [2.6, 0.4], [4.6, 0.18]];

// Walls and roofs pushed outwards. Their far sides are drawn only, so that they show just beside the building
function pushed(list, far) {
  const sides = new Map(), points = [];
  const keyOf = ({ array }, i) => `${Math.round(array[i * 3] * 50)} ${Math.round(array[i * 3 + 1] * 50)} ${Math.round(array[i * 3 + 2] * 50)}`;
  for (const { attributes: { position, normal } } of list) for (let i = 0; i < position.count; i += 1) {
    const key = keyOf(position, i), own = sides.get(key) || [], v = [normal.getX(i), normal.getY(i), normal.getZ(i)];
    if (!own.some((o) => o[0] * v[0] + o[1] * v[1] + o[2] * v[2] > 0.9)) own.push(v);
    sides.set(key, own);
  }
  for (const { attributes: { position } } of list) for (let i = 0; i < position.count; i += 1) {
    const own = sides.get(keyOf(position, i));
    for (let c = 0; c < 3; c += 1) points.push(position.array[i * 3 + c] + Math.max(-1.5, Math.min(1.5, own.reduce((sum, v) => sum + v[c], 0))) * far);
  }
  return new BufferGeometry().setAttribute("position", new Float32BufferAttribute(points, 3));
}

function shellsOf(id) {
  const parts = buildings.filter((b) => b.place.id === id).flatMap((b) => [b.walls, b.roofs]), { ring } = placeById.get(id);
  return parts.length
    ? AROUND.map(([far, strong]) => ({ strong, side: BackSide, geometry: pushed(parts, far) }))
    : ALONG.map(([wide, strong], i) => ({ strong, geometry: ribbon(ring, wide, 0.85 - i * 0.06) }));
}

function Glow({ id, colour, on }) {
  const shells = useMemo(() => shellsOf(id), [id]), group = useRef(null);
  useEffect(() => () => shells.forEach((s) => s.geometry.dispose()), [shells]);
  useFade(on, (k) => { group.current.visible = k > 0; group.current.children.forEach((mesh, i) => { mesh.material.opacity = k * shells[i].strong; }); });
  return (
    <group ref={group}>
      {shells.map(({ geometry, side }, i) => (
        <mesh key={geometry.uuid} geometry={geometry} renderOrder={i + 1} raycast={() => null}><meshBasicMaterial color={colour} transparent side={side} depthFunc={LessDepth} /></mesh>
      ))}
    </group>
  );
}

export default function Glows({ colour, selectedId }) {
  const [recent, setRecent] = useState([]); // the last one is still fading when the next appears
  if (selectedId && placeById.get(selectedId).ring && recent[0] !== selectedId) setRecent([selectedId, ...recent.slice(0, 1)]);
  return recent.map((id) => <Glow key={id} id={id} colour={colour} on={id === selectedId} />);
}
