// How people walk and run on the 3D map. The graphics chip bends their legs and arms, so many can walk at once.
// Every point of a person belongs to a `piece`: what it is (1 thigh, 2 shin, 3 upper arm, 4 forearm, 0 the rest) and its side.
// Every person has a `gait`: where they are in their step, and how much they move (0 stands, 1 walks, 1.5 runs).
export const HIP = 0.92, KNEE = 0.5, SHOULDER = 1.4, ELBOW = 1.13;
const n = (v) => v.toFixed(3);

const ACTS = `
attribute vec3 act; // how far they bend down, how far they reach out, and their breath
`, MOVES = `
attribute vec2 piece;
attribute vec2 gait;
void turnAt(inout vec3 p, inout vec3 v, float high, float a) {
  float c = cos(a), s = sin(a), y = p.y - high;
  p.xy = vec2(c * p.x - s * y, high + s * p.x + c * y);
  v.xy = vec2(c * v.x - s * v.y, s * v.x + c * v.y);
}
void pose(inout vec3 p, inout vec3 v) {
#ifdef PLAYER
  float bend = act.x, reach = act.y;
  p.y += act.z * clamp(p.y - 0.95, 0.0, 0.5);
  if (piece.x > 0.5 && piece.x < 2.5) {
    if (piece.x > 1.5) turnAt(p, v, ${n(KNEE)}, -1.5 * bend);
    turnAt(p, v, ${n(HIP)}, 0.9 * bend);
  } else {
    if (piece.x > 3.5) turnAt(p, v, ${n(ELBOW)}, 0.35 * reach);
    if (piece.x > 2.5) turnAt(p, v, ${n(SHOULDER)}, 1.2 * reach);
    turnAt(p, v, ${n(HIP)}, -0.85 * bend);
  }
  p.y -= 0.42 * (1.0 - cos(0.9 * bend)) + 0.5 * (1.0 - cos(0.6 * bend));
#endif
  float much = gait.y, run = max(0.0, much - 1.0), foot = gait.x + (piece.y > 0.0 ? 0.0 : 3.14159);
  if (piece.x > 0.5 && piece.x < 2.5) {
    if (piece.x > 1.5) turnAt(p, v, ${n(KNEE)}, -much * (0.1 + 0.95 * max(0.0, cos(foot))));
    turnAt(p, v, ${n(HIP)}, 0.5 * much * sin(foot) + run * 0.2);
  } else {
    if (piece.x > 3.5) turnAt(p, v, ${n(ELBOW)}, 0.2 + 0.25 * much + run * 1.7);
    if (piece.x > 2.5) turnAt(p, v, ${n(SHOULDER)}, -0.42 * much * sin(foot));
    turnAt(p, v, ${n(HIP)}, -0.035 * much - run * 0.3);
  }
  p.y += run * 0.16 * abs(cos(gait.x)) - ${n(HIP)} * (1.0 - cos(0.5 * much * sin(gait.x))) * (1.0 - run);
}
`;
// Only the white parts of a model take the colour of each copy, so that skin, hair and tyres keep their own
export function tintWhite(shader) {
  shader.vertexShader = shader.vertexShader.replace("#include <color_vertex>", `#include <color_vertex>
#if defined( USE_COLOR ) && defined( USE_INSTANCING_COLOR )
  if (min(color.r, min(color.g, color.b)) < 0.99) vColor.rgb = color.rgb;
#endif`);
}
export function walks(shader) {
  tintWhite(shader);
  shader.vertexShader = shader.vertexShader.replace("void main() {", `${MOVES}\nvoid main() {`)
    .replace("#include <beginnormal_vertex>", "#include <beginnormal_vertex>\n  { vec3 at = position; pose(at, objectNormal); }")
    .replace("#include <begin_vertex>", "#include <begin_vertex>\n  { vec3 way = vec3(0.0, 1.0, 0.0); pose(transformed, way); }");
}

// The player also bends down, reaches out and breathes
export function acts(shader) {
  walks(shader);
  shader.vertexShader = `#define PLAYER\n${ACTS}${shader.vertexShader}`;
}

// Keeps `m.phase` and `m.gait` in step with how far somebody of that size has really gone, so that feet do not slide
export function stepOn(m, gone, dt, size) {
  const fast = gone / Math.max(dt, 0.001) / size, want = fast < 0.08 ? 0 : fast < 1.3 ? 0.45 + (0.55 * fast) / 1.3 : Math.min(1.5, 1 + (fast - 1.3) * 0.18);
  m.gait = (m.gait || 0) + (want - (m.gait || 0)) * (1 - Math.exp(-dt * 8));
  m.phase = ((m.phase || 0) + ((gone / size) * 2 * Math.PI) / (4 * HIP * Math.sin(0.5 * Math.max(0.45, m.gait)))) % (2 * Math.PI);
}
