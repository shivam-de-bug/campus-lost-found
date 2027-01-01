import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { LOST, RIDES } from "./explore";
import { CloseButton, Icon } from "./Icon";
import { LiveNames, LiveRow } from "./LivePlayers";
import { places } from "./places";
import { playSound, setLevel, useLevels, useSound } from "./sound";

const RIDE_ICONS = {
  foot: "M13 4.5a1.5 1.5 0 1 0 0-.01M9 21l2.5-6.5L9.5 12l1-4.5 3 .5 2 3 2.5 1M10.5 7.5 7.5 9v3.5M11.5 14.5l3 2.5.5 4",
  cycle: "M5.5 20a3.5 3.5 0 1 0 0-7 3.5 3.5 0 0 0 0 7zM18.5 20a3.5 3.5 0 1 0 0-7 3.5 3.5 0 0 0 0 7zM5.5 16.5 9 9h6l3.5 7.5M9 9l3.5 7.5L15 9M7.5 7h3M15 9l-.8-3H17",
  motorbike: "M5 20a3 3 0 1 0 0-6 3 3 0 0 0 0 6zM19 20a3 3 0 1 0 0-6 3 3 0 0 0 0 6zM8 17h5.5l3-5.5M19 17l-3.5-9H13M4 11h5l2 2h4.5",
  auto: "M3 17V8a2 2 0 0 1 2-2h9l5 6.5a4 4 0 0 1 1 2.5v2h-2M3 17h2M9 17h5M9 6v7h10M7 19a2 2 0 1 0 0-4 2 2 0 0 0 0 4zM16 19a2 2 0 1 0 0-4 2 2 0 0 0 0 4z",
  car: "M3 17v-4l2-1 2-5h9l3 5 2 1v4h-2M9 17h6M3 17h2M5 12h14M7 19a2 2 0 1 0 0-4 2 2 0 0 0 0 4zM17 19a2 2 0 1 0 0-4 2 2 0 0 0 0 4z",
};
const SPEAKER = "M4 9.5v5h3.5L12 18.5v-13L7.5 9.5z", WAVES = "M15.5 9a4.2 4.2 0 0 1 0 6M18 6.5a7.8 7.8 0 0 1 0 11", CROSS = "M16 9.5l5 5M21 9.5l-5 5";
const KEYS = { ArrowUp: [0, 1], ArrowDown: [0, -1], ArrowLeft: [-1, 0], ArrowRight: [1, 0], KeyW: [0, 1], KeyS: [0, -1], KeyA: [-1, 0], KeyD: [1, 0] };
const REACH = 40; // px that the stick goes from its middle
const QUARTER = Math.PI / 4;

// What lies on the map while somebody plays: the errand if they want one, the places found, what to ride, and the field to steer on
export default function ExplorePanel({ game, onLeave }) {
  const { ride, errand, metres, note, found, errands } = useSyncExternalStore(game.subscribe, () => game.view);
  const [stick, setStick] = useState(null); // where the finger went down and how far it has moved
  const [listOpen, setListOpen] = useState(false);
  const [whoOpen, setWhoOpen] = useState(false);
  const [loudOpen, setLoudOpen] = useState(false); // how loud music and sounds are
  const levels = useLevels();
  useSound(game);
  useEffect(() => { game.live.join(); return () => game.live.leave(); }, [game]);
  const [hint, setHint] = useState(true); // until the first move
  const [gone, setGone] = useState(0); // the last note that has been shown long enough
  const leave = useRef(onLeave);
  useEffect(() => { leave.current = onLeave; });

  useEffect(() => {
    const held = new Set();
    const steer = () => {
      const [x, y] = [...held].reduce((sum, k) => [sum[0] + KEYS[k][0], sum[1] + KEYS[k][1]], [0, 0]);
      game.steer(x, y);
    };
    const press = (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey || e.target.type === "text") return; // typing a message
      if (e.code === "Escape") leave.current();
      if (!e.repeat && (e.code === "KeyQ" || e.code === "KeyE")) game.spinBy(e.code === "KeyQ" ? -QUARTER : QUARTER);
      if (!KEYS[e.code]) return;
      e.preventDefault();
      held.add(e.code); steer(); setHint(false);
    };
    const release = (e) => { if (held.delete(e.code)) steer(); };
    const stop = () => { held.clear(); game.steer(0, 0); setStick(null); };
    window.addEventListener("keydown", press); window.addEventListener("keyup", release); window.addEventListener("blur", stop);
    return () => { window.removeEventListener("keydown", press); window.removeEventListener("keyup", release); window.removeEventListener("blur", stop); };
  }, [game]);

  useEffect(() => {
    if (!note) return undefined;
    const timer = setTimeout(() => setGone(note.key), 4500);
    return () => clearTimeout(timer);
  }, [note]);

  const down = (e) => {
    if (stick) return;
    const own = e.currentTarget.getBoundingClientRect();
    e.currentTarget.setPointerCapture(e.pointerId);
    setStick({ id: e.pointerId, at: [e.clientX - own.left, e.clientY - own.top], from: [e.clientX, e.clientY], off: [0, 0] });
    setListOpen(false); setWhoOpen(false); setLoudOpen(false);
  };
  const move = (e) => {
    if (stick?.id !== e.pointerId) return;
    const x = e.clientX - stick.from[0], y = e.clientY - stick.from[1], far = Math.hypot(x, y), k = far > REACH ? REACH / far : 1;
    setStick({ ...stick, off: [x * k, y * k] });
    if (far > 6) { game.steer((x * k) / REACH, (-y * k) / REACH); setHint(false); } else game.steer(0, 0);
  };
  const up = (e) => { if (stick?.id === e.pointerId) { setStick(null); game.steer(0, 0); } };
  const told = note && note.key !== gone ? note : hint ? { key: "hint", title: "Drag anywhere to move", text: "Or use the arrow keys. Errands are only for fun, and nothing here is a real report." } : null;

  return (
    <>
      <div className="cm-game-pad" onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={up}>
        {stick && <span className="cm-stick" style={{ left: stick.at[0], top: stick.at[1] }}><i style={{ transform: `translate(${stick.off[0]}px, ${stick.off[1]}px)` }} /></span>}
      </div>
      <LiveNames live={game.live} />
      <section className="cm-game-card" aria-label="Explore game">
        <div className="cm-game-now">
          {errand ? <div><strong>{errand.title}</strong><p>{errand.text}{metres !== null && <> · <b>{metres} m</b></>}</p></div>
            : <div><strong>Explore freely</strong><p>Walk or ride anywhere you like{errands > 0 && ` · ${errands} ${errands === 1 ? "errand" : "errands"} done`}</p></div>}
          <CloseButton onClick={onLeave} />
        </div>
        {errand && <p className={`cm-game-bag${errand.has ? " is-full" : ""}`}><Icon d="M6 21h12a1 1 0 0 0 1-1v-8a7 7 0 0 0-14 0v8a1 1 0 0 0 1 1zM9.5 5.5V4a1.5 1.5 0 0 1 1.5-1h2a1.5 1.5 0 0 1 1.5 1v1.5M8.5 21v-6h7v6M8.5 11h7" />{errand.has ? <>In your bag: <b>{errand.kind === "parcel" ? "parcel" : LOST[errand.thing]}</b></> : "Your bag is empty"}</p>}
        <div className="cm-game-row">
          <button type="button" aria-expanded={listOpen} onClick={() => { playSound("click"); setLoudOpen(false); setWhoOpen(false); setListOpen(!listOpen); }}>{found.length} of {places.length} places<Icon d="M6 9l6 6 6-6" /></button>
          {errand ? (
            <span>
              <button type="button" onClick={() => { playSound("click"); game.startErrand(); }}>Another</button>
              <button type="button" onClick={() => { playSound("click"); game.endErrand(); }}>End errand</button>
            </span>
          ) : <button type="button" className="cm-game-go" onClick={() => { playSound("click"); game.startErrand(); }}>Start an errand</button>}
        </div>
        <LiveRow live={game.live} isOpen={whoOpen} onOpen={(open) => { setListOpen(false); setLoudOpen(false); setWhoOpen(open); }} />
        <div className="cm-game-bar"><i style={{ width: `${(found.length / places.length) * 100}%` }} /></div>
        {listOpen && <ul className="cm-game-places">{places.map((p) => <li key={p.id} className={found.includes(p.id) ? "is-found" : ""}><Icon d="M4 12l5 5L20 6" />{p.name}</li>)}</ul>}
      </section>
      <div aria-live="polite">{told && !listOpen && !whoOpen && !loudOpen && <p key={told.key} className="cm-game-note"><strong>{told.title}</strong>{told.text}</p>}</div>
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
      <div className="cm-game-tools">
        {Object.entries(RIDES).map(([id, { name }]) => <button key={id} type="button" aria-pressed={ride === id} aria-label={name} title={name} onClick={() => { playSound("click"); game.choose(id); }}><Icon d={RIDE_ICONS[id]} /></button>)}
        <button type="button" className="cm-game-turn" aria-label="Turn the view" title="Turn the view" onClick={() => { playSound("click"); game.spinBy(QUARTER); }}><Icon d="M20 11a8 8 0 1 0-2.3 6.3M20 4v7h-7" /></button>
        <button type="button" aria-expanded={loudOpen} aria-label="Sound" title="Sound" onClick={() => { playSound("click"); setListOpen(false); setWhoOpen(false); setLoudOpen(!loudOpen); }}><Icon d={`${SPEAKER}${levels.music || levels.sounds ? WAVES : CROSS}`} /></button>
      </div>
    </>
  );
}
