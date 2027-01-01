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
  bump: { make: () => { tone(45, { long: 0.22, loud: 0.3, to: 40, soft: 0.015 }); tone(52, { at: 0.02, long: 0.14, loud: 0.08, to: 45, soft: 0.015 }); } },
  horn: { hush: 0.4, make: () => [0, 0.2].forEach((at) => blare([67, 71], { at, long: 0.15, loud: 0.16, bright: 2400 })) }, // somebody in the traffic
  car: { hush: 0.6, make: () => blare([65, 69], { long: 0.55, loud: 0.42, bright: 3000 }) },
  motorbike: { hush: 0.5, make: () => [0, 0.2].forEach((at) => blare([72, 76], { at, long: 0.16, loud: 0.36, bright: 4200 })) },
  auto: { hush: 0.7, make: () => [0, 0.2, 0.36].forEach((at, n) => blare([62, 62.3], { at, long: n === 2 ? 0.32 : 0.14, loud: 0.46, bright: 2200, to: -1.5 })) },
  bell: { hush: 0.6, make: () => [0, 0.1, 0.34, 0.44].forEach((at) => bell(91, at, 0.7, 0.42)) },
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
      const own = now, closing = ctx;
      ctx = null; now = null; buffers.delete("explore"); // the large one
      if (own) { own.gain.gain.cancelScheduledValues(closing.currentTime); own.gain.gain.setTargetAtTime(0, closing.currentTime, 0.15); }
      setTimeout(() => closing.close(), 700);

    };
  }, [game]);
}
