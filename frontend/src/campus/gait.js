// How people walk and run on the 3D map. The graphics chip bends their legs and arms, so many can walk at once.
// Every point of a person belongs to a `piece`: what it is (1 thigh, 2 shin, 3 upper arm, 4 forearm, 0 the rest) and its side.
// Every person has a `gait`: where they are in their step, and how much they move (0 stands, 1 walks, 1.5 runs).
export const HIP = 0.92, KNEE = 0.5, SHOULDER = 1.4, ELBOW = 1.13, LIFT = 2.5;
const n = (v) => v.toFixed(3);

const ACTS = `
attribute vec3 act; // how far they bend down, how far they reach out, and their breath
`, MOVES = `
attribute vec2 piece;
attribute vec4 gait; // the third part lifts the arms: both, or only the right one below zero. The last is how much is to be seen.
void turnAt(inout vec3 p, inout vec3 v, float high, float a) {
  float c = cos(a), s = sin(a), y = p.y - high;
  p.xy = vec2(c * p.x - s * y, high + s * p.x + c * y);
  v.xy = vec2(c * v.x - s * v.y, s * v.x + c * v.y);
}
void pose(inout vec3 p, inout vec3 v) {
#ifdef STAFF
  float raised = piece.y > 0.0 ? work.z : work.y, held = min(1.0, raised * 4.0);
  if (piece.x > 2.5) { // both hands on one handle
    p.z *= 1.0 - 0.85 * work.w * clamp((${n(SHOULDER)} - p.y) / 0.5, 0.0, 1.0);
    if (piece.x > 3.5) turnAt(p, v, ${n(ELBOW)}, 0.35 * raised);
    turnAt(p, v, ${n(SHOULDER)}, ${n(LIFT)} * raised);
  }
  if (piece.x > 0.5 && piece.x < 2.5) {
    if (piece.x > 1.5) turnAt(p, v, ${n(KNEE)}, -1.5 * work.x);
    turnAt(p, v, ${n(HIP)}, 0.9 * work.x);
  } else turnAt(p, v, ${n(HIP)}, -0.85 * work.x);
  p.y -= 0.42 * (1.0 - cos(0.9 * work.x)) + 0.5 * (1.0 - cos(0.6 * work.x));
#else
  float held = 0.0;
#endif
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
  float lift = gait.z < 0.0 && piece.y < 0.0 ? 0.0 : abs(gait.z);
  if (piece.x > 2.5 && lift > 0.0) {
    if (piece.x > 3.5) turnAt(p, v, ${n(ELBOW)}, 0.35 * lift);
    turnAt(p, v, ${n(SHOULDER)}, ${n(LIFT)} * lift);
  }
  if (piece.x > 0.5 && piece.x < 2.5) {
    if (piece.x > 1.5) turnAt(p, v, ${n(KNEE)}, -much * (0.1 + 0.95 * max(0.0, cos(foot))));
    turnAt(p, v, ${n(HIP)}, 0.5 * much * sin(foot) + run * 0.2);
  } else {
    if (piece.x > 3.5) turnAt(p, v, ${n(ELBOW)}, 0.2 + 0.25 * much + run * 1.7);
    if (piece.x > 2.5) turnAt(p, v, ${n(SHOULDER)}, -0.42 * much * sin(foot) * (1.0 - held));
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
// Somebody who sits and watches: looks to one side and the other, and breathes
export const watched = { value: 0 };
export function watches(shader) {
  tintWhite(shader);
  shader.uniforms.watched = watched;
  shader.vertexShader = shader.vertexShader.replace("void main() {", "uniform float watched;\nvoid main() {")
    .replace("#include <begin_vertex>", `#include <begin_vertex>
  if (transformed.x < 0.35 && abs(transformed.z) < 0.35) {
    float high = transformed.y, t = watched * 0.45, a = 0.75 * smoothstep(-0.35, 0.35, sin(t)) - 0.35 + 0.12 * sin(t * 3.1), c = cos(a), s = sin(a);
    if (high > 1.17) transformed.xz = vec2(c * transformed.x + s * transformed.z, c * transformed.z - s * transformed.x);
    transformed.y += 0.008 * sin(watched * 1.7) * smoothstep(0.85, 1.1, high);
  }`);
}
// Vehicles: their wheels turn by how far each one has gone (`rolled`), and their lamps shine in the evening.
// `wheel` is for every point the middle and radius of the wheel it belongs to, and whether it is a lamp.
// A radius below zero is for a round brush that lies flat; then the middle is given as x and z.
export const lampsOn = { value: 0 };
// Who comes in or leaves through a gate appears and disappears point by point, and does not grow or shrink
function hides(shader) {
  shader.fragmentShader = shader.fragmentShader.replace("void main() {", "varying float hidden;\nvoid main() {\n  if (fract(52.9829189 * fract(dot(floor(gl_FragCoord.xy), vec2(0.06711056, 0.00583715)))) < hidden) discard;");
}
export function drives(shader) {
  tintWhite(shader);
  shader.uniforms.lampsOn = lampsOn;
  shader.vertexShader = shader.vertexShader.replace("void main() {", `attribute vec4 wheel;
attribute vec3 rolled; // and how far the front wheels are turned, and how much is hidden
varying float lamp;
varying float hidden;
void roll(inout vec2 p) { float a = -rolled.x / wheel.z, c = cos(a), s = sin(a); p = vec2(c * p.x - s * p.y, s * p.x + c * p.y); }
void main() {
  lamp = max(0.0, wheel.w); hidden = rolled.z;`)
    .replace("#include <beginnormal_vertex>", "#include <beginnormal_vertex>\n  if (wheel.z > 0.0) roll(objectNormal.xy); else if (wheel.z < 0.0) roll(objectNormal.xz);")
    .replace("#include <begin_vertex>", `#include <begin_vertex>\n  if (wheel.z > 0.0) { vec2 at = transformed.xy - wheel.xy; roll(at); transformed.xy = at + wheel.xy; } else if (wheel.z < 0.0) { vec2 at = transformed.xz - wheel.xy; roll(at); transformed.xz = at + wheel.xy; }
  if (wheel.z > 0.0 && wheel.x > 0.3 && rolled.y != 0.0) { float c = cos(rolled.y), s = sin(rolled.y); vec2 at = vec2(transformed.x - wheel.x, transformed.z - sign(transformed.z) * 0.6); transformed.xz = vec2(c * at.x + s * at.y + wheel.x, c * at.y - s * at.x + sign(transformed.z) * 0.6); }
  if (wheel.w < -0.5) { // the legs of a cyclist follow the pedals: the first part of wheel is how much, and which side
    float a = -rolled.x / 0.84, c = cos(a), s = sin(a); vec2 e = vec2(0.08, -0.13) * wheel.y; e = vec2(c * e.x - s * e.y, s * e.x + c * e.y);
    transformed.xy += wheel.x * (e + vec2(-0.02, 0.135));
  }`);
  shader.fragmentShader = shader.fragmentShader.replace("void main() {", "uniform float lampsOn;\nvarying float lamp;\nvoid main() {")
    .replace("#include <emissivemap_fragment>", "#include <emissivemap_fragment>\n  totalEmissiveRadiance += vColor.rgb * lamp * lampsOn;");
  hides(shader);
}
export function walks(shader) {
  tintWhite(shader);
  shader.vertexShader = shader.vertexShader.replace("void main() {", `${MOVES}\nvarying float hidden;\nvoid main() {\n  hidden = 1.0 - gait.w;`)
    .replace("#include <beginnormal_vertex>", "#include <beginnormal_vertex>\n  { vec3 at = position; pose(at, objectNormal); }")
    .replace("#include <begin_vertex>", "#include <begin_vertex>\n  { vec3 way = vec3(0.0, 1.0, 0.0); pose(transformed, way); }");
  hides(shader);
}

// The player also bends down, reaches out and breathes
export function acts(shader) {
  walks(shader);
  shader.vertexShader = `#define PLAYER\n${ACTS}${shader.vertexShader}`;
}

// The staff kneel down, and hold their tools with one hand or both
export function works(shader) {
  walks(shader);
  shader.vertexShader = `#define STAFF\nattribute vec4 work; // how far they kneel, how far the left and the right arm are lifted, and how close the hands are\n${shader.vertexShader}`;
}
// Where the right hand of one of the staff is, seen from their feet: ahead, up and to the right. The same steps as above.
export function handOf({ work: [bend, , lift, close], gait, phase }) {
  let x = 0, y = 0.9;
  const turn = (high, a) => { const c = Math.cos(a), s = Math.sin(a), d = y - high; [x, y] = [c * x - s * d, high + s * x + c * d]; };
  turn(ELBOW, 0.35 * lift); turn(SHOULDER, LIFT * lift); turn(HIP, -0.85 * bend);
  y -= 0.42 * (1 - Math.cos(0.9 * bend)) + 0.5 * (1 - Math.cos(0.6 * bend));
  turn(ELBOW, 0.2 + 0.25 * gait); turn(SHOULDER, -0.42 * gait * Math.sin(phase) * (1 - Math.min(1, lift * 4))); turn(HIP, -0.035 * gait);
  return [x, y - HIP * (1 - Math.cos(0.5 * gait * Math.sin(phase))), 0.243 * (1 - 0.85 * close)];
}

// Turns somebody towards `turn`: begins softly, and slows down before the end. Returns how far it still is
export function turnTo(m, turn, dt, most = 3.6) {
  const off = Math.atan2(Math.sin(turn - m.turn), Math.cos(turn - m.turn)), want = Math.min(most, Math.max(-most, off * 5));
  m.spin = (m.spin || 0) + Math.min(dt * 20, Math.max(-dt * 20, want - (m.spin || 0)));
  m.turn += m.spin * dt;
  return off;
}

// Keeps `m.phase` and `m.gait` in step with how far somebody of that size has really gone, so that feet do not slide
export function stepOn(m, gone, dt, size) {
  const fast = Math.abs(gone) / Math.max(dt, 0.001) / size, want = fast < 0.08 ? 0 : fast < 1.3 ? 0.45 + (0.55 * fast) / 1.3 : Math.min(1.5, 1 + (fast - 1.3) * 0.18);
  m.gait = (m.gait || 0) + (want - (m.gait || 0)) * (1 - Math.exp(-dt * 8));
  m.phase = ((m.phase || 0) + ((gone / size) * 2 * Math.PI) / (4 * HIP * Math.sin(0.5 * Math.max(0.45, m.gait)))) % (2 * Math.PI);
}
