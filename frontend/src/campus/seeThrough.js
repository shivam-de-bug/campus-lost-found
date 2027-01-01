// Buildings have a hole around the player of the game where they stand in front of them.
// `hole` holds its middle and radius in pixels of the picture, and the depth of the player.
import { Vector3, Vector4 } from "three";

const hole = { value: new Vector4() };
export function cutHole(shader) { // for `onBeforeCompile` of a material
  shader.uniforms.hole = hole;
  shader.fragmentShader = shader.fragmentShader.replace("void main() {", `uniform vec4 hole;
void main() {
  if (hole.z > 0.0 && gl_FragCoord.z < hole.w) {
    float away = distance(gl_FragCoord.xy, hole.xy) / hole.z;
    if (away < 0.8 || (away < 1.0 && mod(floor(gl_FragCoord.x * 0.5) + floor(gl_FragCoord.y * 0.5), 2.0) < 0.5)) discard;
  }`);
}
const point = new Vector3(), METRES = 6.5;
export function moveHole({ camera, gl }, [x, y], high) {
  const { width, height } = gl.domElement;
  point.set(x, high + 1, -y).project(camera);
  hole.value.set(((point.x + 1) / 2) * width, ((point.y + 1) / 2) * height, METRES * camera.zoom * gl.getPixelRatio(), (point.z + 1) / 2 - 0.0003);
}
export const closeHole = () => { hole.value.z = 0; };
