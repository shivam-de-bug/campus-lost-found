// Depth for the walls without more shapes: joints between bricks or stones, soft shade at the ground and below the roof,
// and windows with a frame, bars, a reflection of the sky and the shade of the wall around them.
import { cutHole } from "./seeThrough";

const before = (text, at, more) => text.replace(at, `${more}\n${at}`), after = (text, at, more) => text.replace(at, `${at}\n${more}`);
const noise = `float anyOf(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float cloud(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f); return mix(mix(anyOf(i), anyOf(i + vec2(1.0, 0.0)), f.x), mix(anyOf(i + vec2(0.0, 1.0)), anyOf(i + 1.0), f.x), f.y); }`;
// `long` and `high` of one brick in metres
function clad(shader, long, high, joint) {
  cutHole(shader);
  shader.vertexShader = after(before(shader.vertexShader, "void main() {", "attribute vec2 rise; varying vec2 wallRise; varying vec3 wallAt; varying vec3 wallOut;"), "#include <begin_vertex>", "  wallRise = rise; wallAt = position; wallOut = normal;");
  shader.fragmentShader = after(before(shader.fragmentShader, "void main() {", `varying vec2 wallRise; varying vec3 wallAt; varying vec3 wallOut;\n${noise}`), "#include <color_fragment>", `  {
    bool isRoof = wallOut.y > 0.5;
    vec2 p = isRoof ? wallAt.xz : vec2(dot(wallAt.xz, normalize(vec2(-wallOut.z, wallOut.x) + 1e-5)), wallAt.y), one = isRoof ? vec2(1.5) : vec2(${long}, ${high});
    vec2 q = p / one; q.x += isRoof ? 0.0 : 0.5 * mod(floor(q.y), 2.0);
    vec2 wide = fwidth(p), inside = (0.5 - abs(fract(q) - 0.5)) * one;
    float blur = max(wide.x, wide.y), near = 1.0 - smoothstep(0.12, 0.55, blur / min(one.x, one.y));
    float line = 1.0 - min(smoothstep(${joint}, ${joint} + blur, inside.x), smoothstep(${joint}, ${joint} + blur, inside.y));
    float tone = 1.0 + near * ((anyOf(floor(q)) - 0.5) * (isRoof ? 0.05 : 0.14) - line * (isRoof ? 0.1 : 0.2)) + (cloud(p * 0.21) - 0.5) * 0.09;
    if (!isRoof) tone *= mix(0.7, 1.0, smoothstep(0.0, 2.2, wallRise.x)) * mix(0.72, 1.0, smoothstep(0.4, 1.7, wallRise.y));
    diffuseColor.rgb *= tone;
  }`);
}
export const brick = (shader) => clad(shader, "0.5", "0.17", "0.012");
export const slabs = (shader) => clad(shader, "1.3", "0.65", "0.02");

const PANE = "attribute vec4 pane; varying vec4 paneAt; varying vec3 wallAt;";
function panes(shader, inner) {
  cutHole(shader);
  shader.vertexShader = after(before(shader.vertexShader, "void main() {", PANE), "#include <begin_vertex>", "  paneAt = pane; wallAt = position;");
  shader.fragmentShader = before(shader.fragmentShader, "void main() {", `varying vec4 paneAt; varying vec3 wallAt;\n${noise}`).replace("#include <emissivemap_fragment>", `#include <emissivemap_fragment>
  if (paneAt.z > 0.0) {
    vec2 q = paneAt.xy, s = paneAt.zw;
    float blur = max(fwidth(q.x), fwidth(q.y));
${inner}
  }`);
}
export const glazed = (shader) => panes(shader, `
    float one = s.x / max(1.0, floor(s.x / 0.85 + 0.5)), up = s.y > 2.4 ? s.y / floor(s.y / 1.9 + 0.5) : s.y > 1.2 ? s.y * 0.7 : s.y;
    float rim = min(min(q.x, s.x - q.x), min(q.y, s.y - q.y)), bar = min(abs(fract(q.x / one + 0.5) - 0.5) * one, abs(fract(q.y / up + 0.5) - 0.5) * up);
    float frame = max(1.0 - smoothstep(0.075, 0.075 + blur, rim), 1.0 - smoothstep(0.03, 0.03 + blur, bar)) * (1.0 - smoothstep(0.1, 0.4, blur));
    float which = anyOf(floor(q.x / one) + floor(wallAt.y) * vec2(3.0, 7.0) + floor(wallAt.xz * 0.2));
    float sky = smoothstep(0.0, 1.0, q.y / s.y), shine = smoothstep(0.06, 0.0, abs(fract((q.x - q.y * 0.55) * 0.55 + which) - 0.5) - 0.13);
    vec3 glass = diffuseColor.rgb * (0.62 + 0.5 * sky + 0.1 * which) + vec3(0.72, 0.84, 0.92) * (0.07 * shine + 0.05 * sky) * (1.0 - smoothstep(0.2, 0.6, blur));
    diffuseColor.rgb = mix(glass, mix(diffuseColor.rgb, vec3(0.9, 0.87, 0.8), 0.62), frame);
    diffuseColor.rgb *= mix(0.48, 1.0, smoothstep(0.0, 0.42, s.y - q.y)) * mix(0.72, 1.0, smoothstep(0.0, 0.2, q.x)); // the shade of the wall
    totalEmissiveRadiance *= (1.0 - frame) * (0.75 + 0.5 * which);`);
export const hollow = (shader) => panes(shader, `
    diffuseColor.rgb *= mix(0.5, 1.15, smoothstep(0.0, 1.0, 1.0 - min(1.0, (s.y - q.y) / max(0.8, s.y * 0.7)) )) * mix(0.65, 1.0, smoothstep(0.0, 0.5, min(q.x, s.x - q.x)));`);
