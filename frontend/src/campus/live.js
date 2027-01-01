// The others who play the game at the same time. Only for who is signed in; without a connection one just plays alone.
// What the others get to know: where the game figure stands, what it rides, an emoji, and a first name only if allowed.
// What is typed goes to those who stand close by, which the server decides.
import API from "../api/apiClient";
import { RIDES } from "./explore";

export const EMOJIS = ["👋", "😄", "👍", "❤️", "🎉", "😮"];
export const COLOURS = ["#3b82f6", "#f59e0b", "#ec4899", "#8b5cf6", "#ef4444", "#06b6d4", "#84cc16", "#f97316"];
export const colourOf = (id) => COLOURS[id % COLOURS.length];
const KINDS = Object.keys(RIDES), NAMED = "campus-live-name";
const TELLS = 200, SPEAKS = 10000; // ms between two places told, and the longest silence
const AGAIN = [2, 5, 15, 30, 60]; // seconds until it is tried again
export const WORDS = 80; // characters of a message
const NEAR = 8; // metres; a little less than the server allows, as both may be moving
const SIGNED_OUT = 4401, REPLACED = 4409, FULL = 4429;
const wish = () => { try { return localStorage.getItem(NAMED); } catch { return null; } };

export function newLive(game) {
  const listeners = new Set(), others = new Map(); // id → { at, turn, ride, to: where it is headed }
  let socket = null, timer = 0, again = 0, tries = 0, isIn = false, last = "", told = 0, emojis = "", spoken = 0;
  // `state`: off (not signed in, or no connection to be had), joining, on, full, elsewhere (in another window). `named`: null until asked.
  let view = { state: "off", me: null, players: [], emojis: new Map(), says: new Map(), muted: [], near: [], unheard: 0, named: wish() === null ? null : wish() === "yes" };
  const set = (more) => { view = { ...view, ...more }; listeners.forEach((f) => f()); };
  const say = (what) => { if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(what)); };
  const tell = () => {
    const { at, turn } = game.me, now = JSON.stringify([...at, turn].map((v) => Math.round(v * 100) / 100).concat(game.view.ride));
    if (now === last && Date.now() - told < SPEAKS) return;
    last = now; told = Date.now();
    say({ at: JSON.parse(now) });
  };
  const hear = ({ data }) => {
    const said = JSON.parse(data);
    if (said.who) {
      tries = 0;
      const players = said.who.map(([id, label]) => ({ id, label }));
      for (const id of others.keys()) if (!players.some((p) => p.id === id)) others.delete(id);
      set({ state: "on", me: said.you, players, muted: said.muted || [] });
      return;
    }
    if (said.unheard) { set({ unheard: view.unheard + 1 }); return; }
    if (said.said) {
      const [id, text] = said.said, no = ++spoken, says = new Map(view.says).set(id, { text, no });
      set({ says });
      setTimeout(() => { if (view.says.get(id)?.no === no) { const left = new Map(view.says); left.delete(id); set({ says: left }); } }, 4500 + text.length * 60);
      return;
    }
    for (const [id, x, y, turn, kind] of said.where) {
      const ride = KINDS[kind] || "foot", was = others.get(id);
      if (id === view.me) continue;
      if (!was) { others.set(id, { at: [x, y], turn, ride, to: { at: [x, y], turn }, high: null, tip: 0, phase: 0, gait: 0 }); continue; }
      was.ride = ride;
      was.to = { at: [x, y], turn };
    }
    const near = [...others].filter(([, o]) => Math.hypot(o.to.at[0] - game.me.at[0], o.to.at[1] - game.me.at[1]) < NEAR).map(([id]) => id);
    if (near.join() !== view.near.join()) set({ near });
    const sent = said.emojis.join(" ");
    if (sent !== emojis) { emojis = sent; set({ emojis: new Map(said.emojis.map(([id, emoji, no]) => [id, { text: EMOJIS[emoji], no }])) }); }
  };
  function open() {
    const token = localStorage.getItem("token");
    if (!isIn || socket || document.hidden || !token) return;
    if (tries < 2) set({ state: "joining" });
    const own = socket = new WebSocket(`${API.baseURL.replace(/^http/, "ws")}/ws/map`);
    own.onopen = () => { last = ""; say({ token, name: view.named === true }); tell(); timer = setInterval(tell, TELLS); };
    own.onmessage = (e) => { if (own === socket) hear(e); };
    own.onclose = ({ code }) => {
      if (own !== socket) return;
      shut();
      set({ state: code === FULL ? "full" : code === REPLACED ? "elsewhere" : code === SIGNED_OUT || tries > 1 ? "off" : "joining" });
      if (code !== REPLACED && code !== SIGNED_OUT) again = setTimeout(open, AGAIN[Math.min(tries++, AGAIN.length - 1)] * 1000 * (0.8 + Math.random() * 0.4));
    };
  }
  function shut() {
    clearInterval(timer); clearTimeout(again);
    const own = socket; socket = null;
    own?.close();
    others.clear(); emojis = "";
    set({ me: null, players: [], emojis: new Map(), says: new Map(), near: [] });
  }
  // Nobody stands about on the map whose window is not open
  const look = () => { if (document.hidden) shut(); else { tries = 0; clearTimeout(again); open(); } };
  const live = {
    others, tags: new Map(), // `tags`: the names on the screen, which the 3D map moves along
    get view() { return view; },
    subscribe: (f) => { listeners.add(f); return () => listeners.delete(f); },
    join: () => { isIn = true; document.addEventListener("visibilitychange", look); open(); },
    leave: () => { isIn = false; document.removeEventListener("visibilitychange", look); shut(); },
    here: () => { shut(); open(); }, // out of the other window, into this one
    speak: (text) => say({ say: text }),
    mute: (id, on) => say({ mute: id, on }),
    wave: (emoji) => say({ emoji }),
    setNamed: (named) => { try { localStorage.setItem(NAMED, named ? "yes" : "no"); } catch { /* then it is asked again next time */ } set({ named }); say({ name: named }); },
  };
  return live;
}
