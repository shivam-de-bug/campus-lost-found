import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { LOOKS, LOST, RIDES } from "./explore";
import { CloseButton, Icon } from "./Icon";
import { useLiveView } from "./live";
import { LiveNames, LiveRow } from "./LivePlayers";
import { places } from "./places";
import { playSound, setLevel, useLevels, useSound } from "./sound";
import Talk from "./Talk";

const RIDE_ICONS = {
  foot: "M13 4.5a1.5 1.5 0 1 0 0-.01M9 21l2.5-6.5L9.5 12l1-4.5 3 .5 2 3 2.5 1M10.5 7.5 7.5 9v3.5M11.5 14.5l3 2.5.5 4",
  cycle: "M5.5 20a3.5 3.5 0 1 0 0-7 3.5 3.5 0 0 0 0 7zM18.5 20a3.5 3.5 0 1 0 0-7 3.5 3.5 0 0 0 0 7zM5.5 16.5 9 9h6l3.5 7.5M9 9l3.5 7.5L15 9M7.5 7h3M15 9l-.8-3H17",
  motorbike: "M5 20a3 3 0 1 0 0-6 3 3 0 0 0 0 6zM19 20a3 3 0 1 0 0-6 3 3 0 0 0 0 6zM8 17h5.5l3-5.5M19 17l-3.5-9H13M4 11h5l2 2h4.5",
  auto: "M3 17V8a2 2 0 0 1 2-2h9l5 6.5a4 4 0 0 1 1 2.5v2h-2M3 17h2M9 17h5M9 6v7h10M7 19a2 2 0 1 0 0-4 2 2 0 0 0 0 4zM16 19a2 2 0 1 0 0-4 2 2 0 0 0 0 4z",
  car: "M3 17v-4l2-1 2-5h9l3 5 2 1v4h-2M9 17h6M3 17h2M5 12h14M7 19a2 2 0 1 0 0-4 2 2 0 0 0 0 4zM17 19a2 2 0 1 0 0-4 2 2 0 0 0 0 4z",
};
const SPEAKER = "M4 9.5v5h3.5L12 18.5v-13L7.5 9.5z", WAVES = "M15.5 9a4.2 4.2 0 0 1 0 6M18 6.5a7.8 7.8 0 0 1 0 11", CROSS = "M16 9.5l5 5M21 9.5l-5 5";
const CAMERA = "M4 7.5h3.2L8.8 5h6.4l1.6 2.5H20a1 1 0 0 1 1 1V18a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V8.500a1 1 0 0 1 1-1zM12 16.500a3.500 3.500 0 1 0 0-7 3.500 3.500 0 0 0 0 7z", SPEECH = "M4 5h16a1 1 0 0 1 1 1v10a1 1 0 0 1-1 1h-9l-5 4v-4H4a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1z";
const LARGE = "M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5", SMALL = "M9 4v5H4M15 4v5h5M9 20v-5H4M15 20v-5h5", HORN = "M14 7.500v9L6.500 14H4.500a1.500 1.500 0 0 1-1.500-1.500v-1A1.500 1.500 0 0 1 4.500 10h2zM6.500 14l1.200 5h2.600L9.500 15M17.500 9.500l3-2M18 12h3.500M17.500 14.500l3 2", BELL = "M12 4v1.500M5 17h14c-1.300-1.200-1.800-2.800-1.800-5.200a5.200 5.200 0 0 0-10.400 0C6.800 14.200 6.300 15.800 5 17zM10 20h4";
const KEYS = { ArrowUp: [0, 1], ArrowDown: [0, -1], ArrowLeft: [-1, 0], ArrowRight: [1, 0], KeyW: [0, 1], KeyS: [0, -1], KeyA: [-1, 0], KeyD: [1, 0] };
const LOOK_KEYS = { KeyQ: [-1, 0], KeyE: [1, 0], KeyR: [0, 1], KeyF: [0, -1] }; // turn the view for as long as they are held
const REACH = 40; // px that the stick goes from its middle
const QUARTER = Math.PI / 4;
const isTouch = window.matchMedia("(pointer: coarse)").matches;
// What a laptop is played with. Touch screens always have the joystick.
const HANDS = {
  keys: { name: "Keyboard", text: "W A S D or the arrow keys move you", more: "Hold Q or E to turn the view, or drag. C looks ahead again" },
  stick: { name: "Joystick", text: isTouch ? "Joystick moves, drag to look around" : "Joystick moves you, drag elsewhere to look around", more: "Double-click to look ahead again" },
};
const CHOSEN = "campus-hands", savedHands = () => { try { const own = localStorage.getItem(CHOSEN); return HANDS[own] ? own : null; } catch { return null; } };
const KEYBOARD = "M4 6.500h16a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1v-9a1 1 0 0 1 1-1zM7 10h.01M10.300 10h.01M13.700 10h.01M17 10h.01M8 14h8", JOYSTICK = "M12 9.500a3 3 0 1 0 0-6 3 3 0 0 0 0 6zM12 9.500V15M5 15h14a1 1 0 0 1 1 1v3a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1v-3a1 1 0 0 1 1-1z";

// Whether a phone is held sideways: then little is high enough to stay open
const low = window.matchMedia("(max-height: 500px) and (orientation: landscape)");
const useLow = () => useSyncExternalStore((f) => { low.addEventListener("change", f); return () => low.removeEventListener("change", f); }, () => low.matches);
const useFull = () => useSyncExternalStore((f) => { document.addEventListener("fullscreenchange", f); return () => document.removeEventListener("fullscreenchange", f); }, () => Boolean(document.fullscreenElement));
// The whole screen, and on phones sideways. iPhones allow neither, so there the person turns the phone.
async function goLarge(game) {
  if (document.fullscreenElement) { document.exitFullscreen().catch(() => {}); return; }
  const turnIt = () => { if (isTouch && window.innerHeight > window.innerWidth) game.tell("Turn your phone sideways", "If nothing happens, switch off the rotation lock of your phone"); };
  try { await document.documentElement.requestFullscreen({ navigationUI: "hide" }); } catch { turnIt(); return; }
  if (isTouch) try { await window.screen.orientation.lock("landscape"); } catch { turnIt(); }
}

// What lies on the map while somebody plays: the errand if they want one, the places found, what to ride, and the field to steer on
export default function ExplorePanel({ game, onLeave }) {
  const { ride, look, isOff, errand, metres, note, found, errands } = useSyncExternalStore(game.subscribe, () => game.view);
  const { state, count, near } = useLiveView(game.live);
  const [stick, setStick] = useState(null); // where the finger went down and how far it has moved
  const rest = useRef(null); // the joystick at its place, always there in the street views
  const eye = useRef(null); // the finger or mouse that looks around
  const [listOpen, setListOpen] = useState(false);
  const [hands, setHands] = useState(isTouch ? "stick" : savedHands); // null: the person has not chosen yet
  const [asks, setAsks] = useState(!hands);
  const [talks, setTalks] = useState(false);
  const [loudOpen, setLoudOpen] = useState(false); // how loud music and sounds are
  const isLow = useLow(), isLarge = useFull();
  const [card, setCard] = useState({ isLow, isOpen: !isLow });
  if (card.isLow !== isLow) setCard({ isLow, isOpen: !isLow });
  const levels = useLevels();
  useSound(game);
  useEffect(() => { game.live.join(); return () => game.live.leave(); }, [game]);
  useEffect(() => () => { if (document.fullscreenElement) document.exitFullscreen().catch(() => {}); }, []);
  const [hint, setHint] = useState(true); // until the first move, or for some seconds
  useEffect(() => {
    if (!hands) return undefined;
    const timer = setTimeout(() => setHint(false), 9000);
    return () => clearTimeout(timer);
  }, [hands]);
  const [gone, setGone] = useState(0); // the last note that has been shown long enough
  const leave = useRef(onLeave);
  useEffect(() => { leave.current = onLeave; });
  const isStreet = look !== "top", talkOpen = talks && state === "on";
  const changeLook = () => { const order = Object.keys(LOOKS), next = order[(order.indexOf(game.view.look) + 1) % order.length]; game.setLook(next); game.tell(LOOKS[next], HANDS[hands ?? "keys"].text); };
  const choose = (next) => {
    setHands(next); setAsks(false); game.steer(0, 0); game.gaze(0, 0);
    try { localStorage.setItem(CHOSEN, next); } catch { /* then it lasts for this visit */ }
    game.tell(HANDS[next].text, HANDS[next].more);
  };
  const now = useRef({});
  useEffect(() => { now.current = { changeLook, choose, hands }; });

  useEffect(() => {
    const held = new Set();
    const steer = () => {
      const sum = (keys) => [0, 1].map((i) => Math.max(-1, Math.min(1, [...held].reduce((all, k) => all + (keys[k]?.[i] || 0), 0))));
      game.steer(...sum(KEYS)); game.gaze(...sum(LOOK_KEYS));
    };
    const press = (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey || e.target.type === "text") return; // typing a message
      if (e.code === "Escape") leave.current();
      if (!e.repeat && e.code === "KeyH") game.live.honk();
      if (!e.repeat && e.code === "KeyV") now.current.changeLook();
      if (!e.repeat && e.code === "KeyC") game.ahead();
      if (!KEYS[e.code] && !LOOK_KEYS[e.code]) return;
      e.preventDefault();
      if (!now.current.hands) now.current.choose("keys"); // who starts with the keys has chosen
      held.add(e.code); steer(); setHint(false);
    };
    const release = (e) => { if (held.delete(e.code)) steer(); };
    const stop = () => { held.clear(); game.steer(0, 0); game.gaze(0, 0); setStick(null); eye.current = null; };
    window.addEventListener("keydown", press); window.addEventListener("keyup", release); window.addEventListener("blur", stop);
    return () => { window.removeEventListener("keydown", press); window.removeEventListener("keyup", release); window.removeEventListener("blur", stop); };
  }, [game]);

  useEffect(() => {
    if (!note) return undefined;
    const timer = setTimeout(() => setGone(note.key), 4500);
    return () => clearTimeout(timer);
  }, [note]);

  const push = (held, e) => {
    const x = e.clientX - held.from[0], y = e.clientY - held.from[1], far = Math.hypot(x, y), k = far > REACH ? REACH / far : 1;
    setStick({ ...held, off: [x * k, y * k] });
    if (far > 6) { game.steer((x * k) / REACH, (-y * k) / REACH); setHint(false); } else game.steer(0, 0);
  };
  const down = (e) => {
    document.activeElement?.blur(); // the keys move the player again
    const own = e.currentTarget.getBoundingClientRect(), at = [e.clientX - own.left, e.clientY - own.top];
    setListOpen(false); setLoudOpen(false);
    const home = rest.current?.getBoundingClientRect(), from = home && [home.left + home.width / 2, home.top + home.height / 2];
    if (from && !stick && Math.hypot(e.clientX - from[0], e.clientY - from[1]) < home.width / 2 + 22) { // on the joystick: it goes at once where it is pressed
      e.currentTarget.setPointerCapture(e.pointerId);
      const held = { id: e.pointerId, at: [from[0] - own.left, from[1] - own.top], from, off: [0, 0] };
      setStick(held); push(held, e);
      return;
    }
    if (e.pointerType === "mouse" || at[0] > own.width * 0.45) {
      if (eye.current) return;
      e.currentTarget.setPointerCapture(e.pointerId);
      eye.current = { id: e.pointerId, at: [e.clientX, e.clientY] };
      return;
    }
    if (stick) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    setStick({ id: e.pointerId, at, from: [e.clientX, e.clientY], off: [0, 0] });
  };
  const move = (e) => {
    if (eye.current?.id === e.pointerId) {
      const { at } = eye.current, by = e.pointerType === "mouse" ? 0.0045 : 0.0065;
      game.lookBy((e.clientX - at[0]) * by, (e.clientY - at[1]) * by);
      eye.current.at = [e.clientX, e.clientY];
      return;
    }
    if (stick?.id === e.pointerId) push(stick, e);
  };
  const up = (e) => {
    if (eye.current?.id === e.pointerId) eye.current = null;
    if (stick?.id === e.pointerId) { setStick(null); game.steer(0, 0); }
  };
  const told = isOff ? { key: "off", isWarning: true, title: "You are off the road", text: ride === "cycle" ? "Parks are for walking. Go back to a road or path." : "Parks are for walking. Go back to the road." } : note && note.key !== gone ? note : hint && hands ? { key: "hint", title: HANDS[hands].text, text: !isTouch ? HANDS[hands].more : isLow ? "Errands are for fun, nothing here is real" : "Hold your phone sideways for a wider view" } : null;
  const press = (act) => (e) => { playSound("click"); act(); if (e.detail && !isTouch) e.currentTarget.blur(); }; // or the space bar would press it again
  const others = state === "on" && count > 1 ? `${count} on the map · ` : "";

  return (
    <>
      <div className="cm-game-pad" onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={up} onDoubleClick={game.ahead}>
        {hands === "stick" && !stick && <span ref={rest} className="cm-stick is-home"><svg viewBox="0 0 96 96" fill="none" stroke="currentColor" strokeWidth="3.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M41 17l7-7 7 7M41 79l7 7 7-7M17 41l-7 7 7 7M79 41l7 7-7 7" /></svg><i /></span>}
        {stick && <span className="cm-stick" style={{ left: stick.at[0], top: stick.at[1] }}><i style={{ transform: `translate(${stick.off[0]}px, ${stick.off[1]}px)` }} /></span>}
      </div>
      <LiveNames live={game.live} />
      {talkOpen ? <Talk live={game.live} onClose={() => setTalks(false)} /> : (
        <section className={`cm-game-card${card.isOpen ? "" : " is-folded"}`} aria-label="Explore game">
          <div className="cm-game-now">
            {errand ? <div><strong>{errand.title}</strong><p>{errand.text}{metres !== null && <> · <b>{metres} m</b></>}</p></div>
              : <div><strong>Explore freely</strong><p>{card.isOpen ? <>Walk or ride anywhere you like{errands > 0 && ` · ${errands} ${errands === 1 ? "errand" : "errands"} done`}</> : `${others}${found.length} of ${places.length} places`}</p></div>}
            <button type="button" className="cm-icon-btn cm-game-fold" aria-expanded={card.isOpen} aria-label={card.isOpen ? "Show less" : "Show more"} onClick={press(() => { setListOpen(false); setCard({ isLow, isOpen: !card.isOpen }); })}><Icon d="M6 9l6 6 6-6" /></button>
            <CloseButton onClick={onLeave} />
          </div>
          {card.isOpen && (
            <>
              {errand && <p className={`cm-game-bag${errand.has ? " is-full" : ""}`}><Icon d="M6 21h12a1 1 0 0 0 1-1v-8a7 7 0 0 0-14 0v8a1 1 0 0 0 1 1zM9.5 5.5V4a1.5 1.5 0 0 1 1.5-1h2a1.5 1.5 0 0 1 1.5 1v1.5M8.5 21v-6h7v6M8.5 11h7" />{errand.has ? <>In your bag: <b>{errand.kind === "parcel" ? "parcel" : LOST[errand.thing]}</b></> : "Your bag is empty"}</p>}
              <div className="cm-game-row">
                <button type="button" aria-expanded={listOpen} onClick={press(() => { setLoudOpen(false); setListOpen(!listOpen); })}>{found.length} of {places.length} places<Icon d="M6 9l6 6 6-6" /></button>
                {errand ? (
                  <span>
                    <button type="button" onClick={press(game.startErrand)}>Another</button>
                    <button type="button" onClick={press(game.endErrand)}>End errand</button>
                  </span>
                ) : <button type="button" className="cm-game-go" onClick={press(game.startErrand)}>Start an errand</button>}
              </div>
              <LiveRow live={game.live} />
              <div className="cm-game-bar"><i style={{ width: `${(found.length / places.length) * 100}%` }} /></div>
              {listOpen && <ul className="cm-game-places">{places.map((p) => <li key={p.id} className={found.includes(p.id) ? "is-found" : ""}><Icon d="M4 12l5 5L20 6" />{p.name}</li>)}</ul>}
            </>
          )}
        </section>
      )}
      <div aria-live="polite">{told && !asks && !listOpen && !loudOpen && !talkOpen && <p key={told.key} className={`cm-game-note${hands === "stick" ? " is-street" : ""}${told.isWarning ? " is-warning" : ""}`}><strong>{told.isWarning && <Icon d="M12 4L2.8 20h18.4zM12 10v4.5M12 17.4v.1" />}{told.title}</strong>{told.text}</p>}</div>
      {asks && (
        <section className="cm-game-ask" aria-label="How do you want to play?">
          <strong>How do you want to play?</strong>
          {Object.entries(HANDS).map(([id, { name, text }]) => <button key={id} type="button" aria-pressed={hands === id} onClick={press(() => choose(id))}><Icon d={id === "stick" ? JOYSTICK : KEYBOARD} /><span><b>{name}</b>{text}</span></button>)}
        </section>
      )}
      {loudOpen && (
        <div className="cm-game-loud" role="group" aria-label="Sound">
          {[["music", "Music"], ["sounds", "Sounds"]].map(([id, name]) => (
            <label key={id}><span>{name}</span>
              <input type="range" min="0" max="100" step="5" value={Math.round(levels[id] * 100)} style={{ "--full": `${levels[id] * 100}%` }} onChange={(e) => setLevel(id, Number(e.target.value) / 100)} onPointerUp={() => { if (id === "sounds") playSound("collect"); }} />
              <b>{levels[id] ? Math.round(levels[id] * 100) : "Off"}</b>
            </label>
          ))}
        </div>
      )}
      <div className="cm-game-side">
        {state === "on" && <button type="button" aria-expanded={talkOpen} aria-label={near.length ? "Talk to who is near" : "Say hi"} title={near.length ? "Talk" : "Say hi"} className={near.length ? "has-near" : ""} onClick={press(() => { setLoudOpen(false); setListOpen(false); setTalks(!talkOpen); })}><Icon d={SPEECH} /></button>}
        <button type="button" aria-label={`Change the view, now: ${LOOKS[look]}`} title="Change the view" onClick={press(changeLook)}><Icon d={CAMERA} /></button>
        {!isTouch && <button type="button" aria-label="Joystick or keyboard" title="Joystick or keyboard" aria-expanded={asks} onClick={press(() => setAsks(!asks))}><Icon d={hands === "stick" ? JOYSTICK : KEYBOARD} /></button>}
        {isTouch && !isStreet && <button type="button" aria-label="Turn the view" title="Turn the view" onClick={press(() => game.spinBy(QUARTER))}><Icon d="M20 11a8 8 0 1 0-2.3 6.3M20 4v7h-7" /></button>}
        {(isTouch || document.fullscreenEnabled) && <button type="button" aria-pressed={isLarge} aria-label={isLarge ? "Leave full screen" : "Full screen"} title={isLarge ? "Leave full screen" : "Full screen"} onClick={press(() => goLarge(game))}><Icon d={isLarge ? SMALL : LARGE} /></button>}
        <button type="button" aria-expanded={loudOpen} aria-label="Sound" title="Sound" onClick={press(() => { setListOpen(false); setLoudOpen(!loudOpen); })}><Icon d={`${SPEAKER}${levels.music || levels.sounds ? WAVES : CROSS}`} /></button>
      </div>
      {ride !== "foot" && <button type="button" className="cm-game-horn" aria-label={ride === "cycle" ? "Ring the bell" : "Honk"} title={ride === "cycle" ? "Ring the bell" : "Honk"} onPointerDown={(e) => { e.preventDefault(); game.live.honk(); }} onClick={(e) => { if (!e.detail) game.live.honk(); }}><Icon d={ride === "cycle" ? BELL : HORN} /></button>}
      <div className="cm-game-tools">
        {Object.entries(RIDES).map(([id, { name }]) => <button key={id} type="button" aria-pressed={ride === id} aria-label={name} title={name} onClick={press(() => game.choose(id))}><Icon d={RIDE_ICONS[id]} /></button>)}
      </div>
    </>
  );
}
