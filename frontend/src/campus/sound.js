// The music and sounds of the explore game. Nothing is made or loaded before the person has pressed something.
import { useEffect, useSyncExternalStore } from "react";
import explore from "./music/explore.ogg";
import home from "./music/home.ogg";
import menu from "./music/menu.ogg";
import roam from "./music/roam.ogg";
import search from "./music/search.ogg";

const TRACKS = { menu, explore, search, roam, home }; // all loop without a gap; see music/LICENCES.md
const LOUD = { menu: 0.55, explore: 2.4, search: 0.6, roam: 0.66, home: 0.6 }; // the files are not equally loud; with this they sound so
const CROSS = 1.6; // seconds from one track to the next
const SAVED = "campus-sound";

/* How loud, from 0 to 1, kept on the device */
const within = (v, other) => (typeof v === "number" && v >= 0 && v <= 1 ? v : other);
let levels = (() => {
  let kept = {};
  try { kept = JSON.parse(localStorage.getItem(SAVED)) || {}; } catch { /* then as at first */ }
  return { music: within(kept.music, 0.5), sounds: within(kept.sounds, 0.7) };
})();
const listeners = new Set();
const subscribe = (f) => { listeners.add(f); return () => listeners.delete(f); };
export const useLevels = () => useSyncExternalStore(subscribe, () => levels);
export function setLevel(name, value) {
  levels = { ...levels, [name]: value };
  listeners.forEach((f) => f());
  if (ctx) { glide(out[name].gain, value ** 2, 0.05); follow(); } // squared: an even step for the ear
  try { localStorage.setItem(SAVED, JSON.stringify(levels)); } catch { /* then it lasts for this visit */ }
}

/* The way to the speaker: track -> duck -> music -> speaker, and sound -> sounds -> speaker */
let ctx = null, out = null, wanted = null, now = null, isOn = false, ends = 0;
const buffers = new Map(), stoppedAt = {};
function glide(param, to, time) {
  const t = ctx.currentTime, from = param.value;
  param.cancelScheduledValues(t); param.setValueAtTime(from, t); param.linearRampToValueAtTime(to, t + time);
}
function begin() {
  const Context = window.AudioContext || window.webkitAudioContext;
  if (!Context) return;
  try { ctx = new Context({ sampleRate: 44100 }); } catch { ctx = new Context(); } // as the tracks are, so that unpacking them takes no more memory than needed
  const gain = (value, to) => { const g = ctx.createGain(); g.gain.value = value; g.connect(to); return g; };
  const music = gain(levels.music ** 2, ctx.destination);
  out = { music, sounds: gain(levels.sounds ** 2, ctx.destination), duck: gain(1, music) };
}
// The long track would fill 60 MB once unpacked. Phones get it with fewer samples, which is not heard in so soft a piece.
const isSmall = window.matchMedia("(pointer: coarse)").matches || navigator.deviceMemory <= 4;
async function load(name) {
  const answer = await fetch(TRACKS[name]);
  if (!answer.ok) throw new Error("The track did not load");
  const data = await answer.arrayBuffer();
  if (isSmall && name === "explore") try { return await new OfflineAudioContext(2, 1, 24000).decodeAudioData(data.slice(0)); } catch { /* as it is, then */ }
  return ctx.decodeAudioData(data);
}
const bufferOf = (name) => {
  if (!buffers.has(name)) buffers.set(name, load(name).catch((e) => { if (e.name !== "EncodingError") buffers.delete(name); return null; })); // silent, and tried again later unless the device cannot play such files at all
  return buffers.get(name);
};
// Goes on to the track that is wanted
async function follow() {
  if (!ctx || !isOn) return;
  const name = levels.music > 0 ? wanted : null; // nothing is loaded for somebody who wants no music
  if (now?.name === name) return;
  const buffer = name && (await bufferOf(name));
  if (name !== (levels.music > 0 ? wanted : null) || !isOn || now?.name === name) return; // it took a while, and something else is wanted
  const t = ctx.currentTime, last = now;
  now = null;
  if (last) {
    stoppedAt[last.name] = (last.from + t - last.since) % last.source.buffer.duration;
    glide(last.gain.gain, 0, CROSS);
    last.source.stop(t + CROSS + 0.05);
  }
  if (!buffer) return;
  const source = ctx.createBufferSource(), gain = ctx.createGain(), from = name === "home" ? 0 : stoppedAt[name] || 0; // goes on where it was left, so that one does not hear the same bars again and again
  source.buffer = buffer; source.loop = true; gain.gain.value = 0;
  source.connect(gain).connect(out.duck);
  source.start(t, from);
  glide(gain.gain, LOUD[name], CROSS);
  now = { name, source, gain, since: t, from };
}
export function playTrack(name) { wanted = name; follow(); }

/* The sounds, made of simple tones */
const note = (key) => 440 * 2 ** ((key - 69) / 12);
let through = null; // where the sound goes, if not straight to the speaker
function tone(key, { at = 0, long = 0.3, loud = 0.2, type = "sine", to, soft = 0.006 }) {
  const t = ctx.currentTime + at, o = ctx.createOscillator(), g = ctx.createGain();
  o.type = type; o.frequency.setValueAtTime(note(key), t);
  if (to) o.frequency.exponentialRampToValueAtTime(note(to), t + long * 0.8);
  g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(loud, t + soft); g.gain.exponentialRampToValueAtTime(0.0001, t + long);
  o.connect(g).connect(through || out.sounds);
  o.onended = () => g.disconnect();
  o.start(t); o.stop(t + long + 0.02);
}
// A bell: a tone with two quiet ones above it
const bell = (key, at, long, loud = 0.16) => { tone(key, { at, long, loud }); tone(key + 12, { at, long: long * 0.6, loud: loud * 0.35 }); tone(key + 19, { at, long: long * 0.35, loud: loud * 0.18 }); };
// The bell of a bicycle: a small steel dome, struck twice, which rings on. Its overtones are not those of a string, and a second
// tone close to the first lets it shimmer.
const dome = (at, loud) => [[1, 1.5, 1], [1.004, 1.5, 0.7], [2.71, 0.7, 0.38], [5.15, 0.28, 0.2], [8.2, 0.07, 0.14]].forEach(([k, long, part]) => tone(95 + 12 * Math.log2(k), { at, long, loud: loud * part, soft: 0.002 }));
// A horn: two notes that hold for as long as it is pressed, rough enough to be heard over the music and from a small speaker
function blare(keys, { at = 0, long = 0.4, loud = 0.5, bright = 3200, to = 0 }) {
  const t = ctx.currentTime + at, g = ctx.createGain(), f = ctx.createBiquadFilter();
  f.type = "lowpass"; f.frequency.value = bright;
  g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(loud, t + 0.015); g.gain.setValueAtTime(loud, t + long - 0.05); g.gain.linearRampToValueAtTime(0, t + long);
  f.connect(g).connect(through || out.sounds);
  keys.forEach((key, i) => {
    const o = ctx.createOscillator();
    o.type = "sawtooth"; o.frequency.setValueAtTime(note(key), t);
    if (to) o.frequency.linearRampToValueAtTime(note(key + to), t + long);
    o.connect(f); o.start(t); o.stop(t + long + 0.02);
    if (!i) o.onended = () => g.disconnect();
  });
}
// `hush` is for how long the music steps back
const SOUNDS = {
  click: { make: () => tone(76, { long: 0.07, loud: 0.12, to: 69 }) },
  warn: { hush: 0.5, make: () => [0, 0.17].forEach((at) => tone(81, { at, long: 0.13, loud: 0.16, type: "triangle" })) }, // a vehicle has left the road
  bump: { make: () => { tone(45, { long: 0.22, loud: 0.3, to: 40, soft: 0.015 }); tone(52, { at: 0.02, long: 0.14, loud: 0.08, to: 45, soft: 0.015 }); } },
  horn: { hush: 0.4, make: () => [0, 0.2].forEach((at) => blare([67, 71], { at, long: 0.15, loud: 0.16, bright: 2400 })) }, // somebody in the traffic
  car: { hush: 0.6, make: () => blare([65, 69], { long: 0.55, loud: 0.42, bright: 3000 }) },
  motorbike: { hush: 0.5, make: () => [0, 0.2].forEach((at) => blare([72, 76], { at, long: 0.16, loud: 0.36, bright: 4200 })) },
  auto: { hush: 0.7, make: () => [0, 0.2, 0.36].forEach((at, n) => blare([62, 62.3], { at, long: n === 2 ? 0.32 : 0.14, loud: 0.46, bright: 2200, to: -1.5 })) },
  bell: { hush: 0.8, make: () => { dome(0, 0.2); dome(0.17, 0.3); } }, // tring-ding, for bicycles
  found: { hush: 1.1, make: () => [79, 83, 86, 91].forEach((k, i) => bell(k, i * 0.075, 1.1 - i * 0.1)) },
  collect: { hush: 0.7, make: () => [74, 78, 81, 86].forEach((k, i) => { tone(k, { at: i * 0.09, long: 0.28, loud: 0.17, type: "triangle" }); }) },
  done: { hush: 1.9, make: () => { [69, 74, 78, 81].forEach((k, i) => tone(k, { at: i * 0.11, long: 0.34, loud: 0.15, type: "triangle" })); [74, 78, 81, 86].forEach((k, i) => bell(k, 0.5 + i * 0.02, 1.7, 0.1)); } },
};
// `loud` and `pan` (-1 left, 1 right) are for what sounds from somewhere on the map
let late = null; // what was pressed before the browser let sound begin
export function playSound(name, { loud = 1, pan = 0 } = {}) {
  if (!isOn || !levels.sounds) return;
  if (ctx?.state !== "running") { late = { name, how: { loud, pan }, at: Date.now() }; return; }
  const { hush, make } = SOUNDS[name], t = ctx.currentTime;
  if (loud < 1 || pan) {
    const gain = ctx.createGain(), side = ctx.createStereoPanner?.();
    gain.gain.value = loud;
    if (side) { side.pan.value = Math.min(1, Math.max(-1, pan)); gain.connect(side).connect(out.sounds); } else gain.connect(out.sounds);
    through = gain;
    setTimeout(() => (side || gain).disconnect(), 3000);
  }
  make();
  through = null;
  if (!hush || t + hush < ends) return;
  ends = t + hush;
  const { gain } = out.duck;
  gain.cancelScheduledValues(t); gain.setTargetAtTime(0.3, t, 0.04); gain.setTargetAtTime(1, ends, 0.3);
}

/* The engines. Each is one loop of single strokes, built from how such an engine fires, which runs faster or slower with the speed */
// strokes: a second, at the speed of the loop. rings: [pitch, how fast it dies away, loudness] of each stroke. hiss: of the exhaust.
const ENGINES = {
  car: { strokes: 66, rings: [[72, 34, 1], [148, 60, 0.5], [262, 90, 0.16]], hiss: [0.12, 90], uneven: [1, 0.86, 0.95, 0.8], bright: [260, 900], loud: 0.5, idle: 0.42, gears: [0, 3.6, 7.2, 11, 30], road: 0.22 }, // four cylinders
  motorbike: { strokes: 34, rings: [[96, 42, 1], [205, 62, 0.6], [430, 110, 0.25]], hiss: [0.3, 120], uneven: [1, 0.93], bright: [700, 2400], loud: 0.42, idle: 0.38, gears: [0, 3, 6, 9.5, 30], road: 0.08 }, // one cylinder
  auto: { strokes: 24, rings: [[128, 30, 1], [292, 48, 0.75], [610, 85, 0.32]], hiss: [0.5, 75], uneven: [1, 0.82, 0.94], bright: [800, 2000], loud: 0.46, idle: 0.46, gears: [0, 3, 6, 30], road: 0.1 }, // one cylinder with a short, open exhaust
  train: { strokes: 8, rings: [[58, 13, 1], [131, 24, 0.55], [720, 95, 0.1]], hiss: [0.16, 42], uneven: [1, 0.82, 0.05, 0.05], bright: [420, 900], loud: 0.6, idle: 0, road: 0.5 }, // the wheels over the joints of the rails
  metro: { strokes: 160, rings: [[310, 26, 0.5], [620, 40, 0.3], [84, 20, 0.8]], hiss: [0.2, 60], uneven: [1, 0.97], bright: [500, 1100], loud: 0.26, idle: 0, road: 0.5 }, // an even hum
  cycle: { strokes: 22, rings: [[2650, 900, 0.5], [4100, 1300, 0.35]], hiss: [0.25, 1100], uneven: [1, 0.7, 0.85], bright: [6000, 7000], loud: 0.16, idle: 0, road: 0.12 }, // the freewheel
};
const loops = new Map(), voices = new Map();
function loopOf(kind) {
  const key = `${kind} ${ctx.sampleRate}`;
  if (loops.has(key)) return loops.get(key);
  const long = kind === "road" ? 2 : 1, total = Math.floor(ctx.sampleRate * long), buffer = ctx.createBuffer(1, total, ctx.sampleRate), data = buffer.getChannelData(0);
  if (kind === "road") { let v = 0; for (let i = 0; i < total; i += 1) { v += (Math.random() * 2 - 1 - v) * 0.12; data[i] = v * 1.6; } }
  else {
    const { strokes, rings, hiss, uneven } = ENGINES[kind], count = Math.round((strokes * long) / uneven.length) * uneven.length;
    for (let n = 0; n < count; n += 1) {
      const from = Math.floor(((n + (Math.random() - 0.5) * 0.05) / count) * total), strong = uneven[n % uneven.length] * (0.94 + Math.random() * 0.12);
      for (let i = 0; i < ctx.sampleRate * 0.13; i += 1) {
        const t = i / ctx.sampleRate, soft = Math.min(1, i / 18);
        let v = (Math.random() * 2 - 1) * hiss[0] * Math.exp(-t * hiss[1]);
        for (const [pitch, dies, loud] of rings) v += Math.sin(2 * Math.PI * pitch * t) * loud * Math.exp(-t * dies);
        data[(from + i + total) % total] += v * strong * soft;
      }
    }
    const most = data.reduce((a, v) => Math.max(a, Math.abs(v)), 0);
    for (let i = 0; i < total; i += 1) data[i] /= most;
  }
  loops.set(key, buffer);
  return buffer;
}
// How fast the engine turns: up through each gear, and down again with the next
function turnsOf({ idle, gears }, speed) {
  if (!gears) return Math.min(1.7, speed / 5);
  if (speed < 0.3) return idle;
  const n = gears.findIndex((g, i) => speed >= g && speed < gears[i + 1]), from = gears[n], to = Math.min(gears[n + 1], from + 4.5), k = Math.min(1, (speed - from) / (to - from));
  return (n ? 0.72 : idle * 1.15) + (n ? 0.5 : 0.78) * k;
}
function newVoice(kind) {
  const gain = ctx.createGain(), side = ctx.createStereoPanner?.(), f = ctx.createBiquadFilter(), hum = ctx.createGain(), road = ctx.createGain(), sources = [kind, "road"].map((name) => { const s = ctx.createBufferSource(); s.buffer = loopOf(name); s.loop = true; return s; });
  f.type = "lowpass"; gain.gain.value = 0; road.gain.value = 0;
  sources[0].connect(f).connect(hum).connect(gain); sources[1].connect(road).connect(gain);
  if (side) gain.connect(side).connect(out.sounds); else gain.connect(out.sounds);
  sources.forEach((s) => s.start(0, Math.random() * s.buffer.duration));
  return { kind, gain, side, f, hum, road, sources, last: 0 };
}
function endVoice(id) {
  const v = voices.get(id);
  voices.delete(id);
  v.gain.gain.setTargetAtTime(0, ctx.currentTime, 0.12);
  v.sources.forEach((s) => s.stop(ctx.currentTime + 0.7));
  v.sources[0].onended = () => (v.side || v.gain).disconnect();
}
// Those that are heard now: { id, kind, speed, loud, pan }
export function setEngines(list) {
  if (!ctx || !isOn) return;
  const heard = ctx.state === "running" && levels.sounds ? list : [], t = ctx.currentTime;
  for (const [id, v] of voices) if (!heard.some((h) => h.id === id && h.kind === v.kind)) endVoice(id);
  for (const { id, kind, speed, loud, pan } of heard) {
    if (!voices.has(id)) voices.set(id, newVoice(kind));
    const v = voices.get(id), e = ENGINES[kind], turns = turnsOf(e, speed), pulls = Math.min(1, Math.max(0, (speed - v.last) * 2)); // louder while it gets faster
    v.last += (speed - v.last) * 0.35;
    v.sources[0].playbackRate.setTargetAtTime(Math.max(0.08, turns), t, 0.11);
    v.f.frequency.setTargetAtTime(e.bright[0] + (e.bright[1] - e.bright[0]) * Math.min(1, turns * 0.6 + pulls * 0.4), t, 0.1);
    v.hum.gain.setTargetAtTime(e.loud * (e.gears ? 0.6 + 0.3 * Math.min(1, turns) + 0.35 * pulls : Math.min(1, speed / 1.5)), t, 0.1);
    v.road.gain.setTargetAtTime(e.road * Math.min(1, speed / 12) ** 1.3, t, 0.1);
    v.gain.gain.setTargetAtTime(loud, t, 0.12);
    v.side?.pan.setTargetAtTime(Math.min(1, Math.max(-1, pan)), t, 0.12);
  }
}

// Plays while the game is open
export function useSound(game) {
  useEffect(() => {

    const wake = () => {
      if (document.hidden) return;
      if (!ctx) begin();
      if (!ctx) return;
      if (ctx.state !== "running") ctx.resume().catch(() => {});
      if (late) ctx.resume().then(() => { if (late && Date.now() - late.at < 700) playSound(late.name, late.how); late = null; }).catch(() => {});
      follow();
    };
    const look = () => { if (ctx) { if (document.hidden) ctx.suspend(); else ctx.resume().catch(() => {}); } };
    const hear = () => playTrack(game.view.mood);
    isOn = true; game.setHear(playSound);
    hear();
    const stop = game.subscribe(hear), presses = ["pointerup", "click", "keydown"];
    presses.forEach((p) => window.addEventListener(p, wake, true));
    document.addEventListener("visibilitychange", look);
    if (navigator.userActivation?.hasBeenActive) wake(); // the press that opened the game counts
    return () => {
      stop(); game.setHear(null); isOn = false; wanted = null;
      presses.forEach((p) => window.removeEventListener(p, wake, true));
      document.removeEventListener("visibilitychange", look);
      if (!ctx) return;
      const own = now, closing = ctx, speaker = out.sounds;
      ctx = null; now = null; voices.clear(); loops.clear(); buffers.delete("explore"); // the large one
      speaker.gain.setTargetAtTime(0, closing.currentTime, 0.12);
      if (own) { own.gain.gain.cancelScheduledValues(closing.currentTime); own.gain.gain.setTargetAtTime(0, closing.currentTime, 0.15); }
      setTimeout(() => closing.close(), 700);

    };
  }, [game]);
}
