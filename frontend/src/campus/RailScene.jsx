import { memo, useEffect, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import { Object3D, Vector2 } from "three";
import { lampsOn } from "./gait";
import { FADES } from "./railways";
import { carriages, railwayParts, wires } from "./railways3d";
import { trains } from "./trains";

// Far from the campus they fade away. From the street they are seen a little further than the campus, because they are so large.
const fadesAt = Object.fromEntries(Object.entries(FADES).map(([kind, [from, to]]) => { const fadeAt = { value: new Vector2(from, to) }; return [kind, (shader) => { shader.uniforms.fadeAt = fadeAt; fades(shader); }]; }));
function fades(shader) {
  shader.uniforms.lampsOn = lampsOn;
  shader.vertexShader = shader.vertexShader.replace("void main() {", "attribute float shine;\nvarying float vShine;\nvarying float vFar;\nvoid main() {\n  vShine = shine;")
    .replace("#include <project_vertex>", `#include <project_vertex>
  vec4 stood = vec4(transformed, 1.0);
#ifdef USE_INSTANCING
  stood = instanceMatrix * stood;
#endif
  vFar = length((modelMatrix * stood).xz);`)
    .replace("#include <fog_vertex>", "#ifdef USE_FOG\n  vFogDepth = -mvPosition.z * 0.42;\n#endif");
  shader.fragmentShader = shader.fragmentShader.replace("void main() {", "uniform float lampsOn;\nuniform vec2 fadeAt;\nvarying float vShine;\nvarying float vFar;\nvoid main() {")
    .replace("#include <color_fragment>", "#include <color_fragment>\n  diffuseColor.a *= 1.0 - smoothstep(fadeAt.x, fadeAt.y, vFar);\n  if (diffuseColor.a < 0.01) discard;")
    .replace("#include <emissivemap_fragment>", "#include <emissivemap_fragment>\n  totalEmissiveRadiance += vec3(1.0, 0.8, 0.5) * vShine * lampsOn;");
}
const KINDS = Object.entries(carriages).map(([kind, geometry]) => [kind, geometry, trains.reduce((n, t) => n + t.cars.filter((c) => c.kind === kind).length, 0)]);
const holder = new Object3D();

export default memo(function RailScene({ colours }) {
  const meshes = useRef({}), last = useRef("");
  useEffect(() => { last.current = ""; }, [colours]);
  useFrame(() => {
    const now = trains.map((t) => `${t.s.toFixed(2)}${t.rests > 0}`).join();
    if (now === last.current) return; // nothing has moved
    last.current = now;
    const used = Object.fromEntries(KINDS.map(([kind]) => [kind, 0]));
    for (const t of trains) for (const c of t.cars) {
      if (c.isOut) continue;
      holder.position.set(c.at[0], t.high, -c.at[1]); holder.rotation.set(0, c.turn, 0); holder.updateMatrix();
      meshes.current[c.kind].setMatrixAt(used[c.kind], holder.matrix); used[c.kind] += 1;
    }
    for (const [kind] of KINDS) { const m = meshes.current[kind]; m.count = used[kind]; m.instanceMatrix.needsUpdate = true; }
  });
  return (
    <group>
      {railwayParts.map(({ key, kind, colour, geometry }) => <mesh key={key} geometry={geometry} renderOrder={-2} raycast={() => null}><meshLambertMaterial color={colours[colour]} emissive={colour === "lit" ? colours.glow : "#000000"} transparent onBeforeCompile={fadesAt[kind]} /></mesh>)}
      <lineSegments geometry={wires} renderOrder={-1} raycast={() => null}><lineBasicMaterial color={colours.mast} transparent opacity={0.5} onBeforeCompile={fadesAt.rail} /></lineSegments>
      {KINDS.map(([kind, geometry, count]) => <instancedMesh key={kind} ref={(el) => { meshes.current[kind] = el; }} args={[geometry, undefined, count]} frustumCulled={false} renderOrder={-1} raycast={() => null}><meshLambertMaterial vertexColors transparent onBeforeCompile={fadesAt[kind === "head" || kind === "car" ? "metro" : "rail"]} /></instancedMesh>)}
    </group>
  );
});
