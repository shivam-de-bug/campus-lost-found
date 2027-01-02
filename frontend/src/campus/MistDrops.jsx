// The mist of the guns on the roofs: each one sprays for a while, rests, and sprays again. The graphics chip moves the drops.
import { useEffect, useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import { BufferGeometry, Color, Float32BufferAttribute, ShaderMaterial, Vector2 } from "three";
import { LIFE, PERIOD, SPRAYS, startsOf, time } from "./mist";
import { mistGuns } from "./roofs3d";

const weak = navigator.hardwareConcurrency <= 4 || navigator.deviceMemory <= 4;
const DROPS = weak ? 500 : 1500; // for each gun

const geometry = new BufferGeometry();
{
  const at = [], way = [], chance = [];
  mistGuns.forEach((g, n) => { for (let i = 0; i < DROPS; i += 1) {
    const w = g.turn + (Math.random() + Math.random() - 1) * 0.15, up = 0.2 + (Math.random() + Math.random() - 1) * 0.11;
    at.push(g.at[0], g.high, -g.at[1]); way.push(Math.cos(w) * Math.cos(up), Math.sin(up), -Math.sin(w) * Math.cos(up)); chance.push(Math.random(), Math.random(), startsOf(n));
  } });
  geometry.setAttribute("position", new Float32BufferAttribute(at, 3)); geometry.setAttribute("way", new Float32BufferAttribute(way, 3)); geometry.setAttribute("chance", new Float32BufferAttribute(chance, 3));
}
const n = (v) => v.toFixed(2);
const look = {
  transparent: true, depthWrite: false,
  vertexShader: `uniform float time; uniform vec2 screen; attribute vec3 way; attribute vec3 chance; varying float seen;
void main() {
  float born = floor(time / ${n(LIFE)} + chance.x) * ${n(LIFE)} - chance.x * ${n(LIFE)}, age = time - born, k = age / ${n(LIFE)};
  float on = mod(born + chance.z, ${n(PERIOD)}) < ${n(SPRAYS)} ? 1.0 : 0.0;
  vec3 p = position + way * (11.0 + 8.0 * chance.y) * (1.0 - exp(-1.25 * age)) / 1.25;
  p.y -= 0.95 * age * age * (0.6 + 0.7 * fract(chance.y * 7.0));
  p.xz += vec2(sin(born + chance.y * 20.0), cos(born * 1.7 + chance.y * 30.0)) * age * age * 0.28;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
  gl_PointSize = clamp((0.05 + 0.05 * chance.y) * projectionMatrix[1][1] * screen.y * 0.5 / gl_Position.w, 1.2, 5.0);
  seen = on * smoothstep(0.0, 0.02, k) * pow(1.0 - k, 1.6); // fine drops that dry up on their way
  if (seen <= 0.0) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
}`,
  fragmentShader: `uniform vec3 colour; varying float seen;
void main() { float far = length(gl_PointCoord - 0.5) * 2.0; gl_FragColor = vec4(colour, seen * 0.62 * (1.0 - smoothstep(0.5, 1.0, far))); 
  #include <colorspace_fragment>
}`,
};

export default function MistDrops({ colour }) {
  const points = useRef(null), material = useMemo(() => new ShaderMaterial({ ...look, uniforms: { time, screen: { value: new Vector2() }, colour: { value: new Color() } } }), []);
  useEffect(() => { material.uniforms.colour.value.set(colour); }, [material, colour]);
  useEffect(() => () => material.dispose(), [material]);
  useFrame(({ gl }, delta) => { time.value += Math.min(delta, 0.1); gl.getDrawingBufferSize(points.current.material.uniforms.screen.value); });
  return <points ref={points} geometry={geometry} material={material} frustumCulled={false} renderOrder={4} raycast={() => null} />;
}
