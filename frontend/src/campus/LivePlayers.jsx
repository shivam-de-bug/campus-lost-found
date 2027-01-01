import { useEffect, useState, useSyncExternalStore } from "react";
import { Icon } from "./Icon";
import { EMOJIS, WORDS, colourOf } from "./live";
import { places } from "./places";
import { playSound } from "./sound";

const useLiveView = (live) => useSyncExternalStore(live.subscribe, () => live.view);
const OWN = "#10b981"; // the shirt of one's own figure

// The names above the figures, and the emoji somebody just sent. The 3D map moves them.
export function LiveNames({ live }) {
  const { me, players, emojis, says, muted } = useLiveView(live);
  return (
    <div className="cm-live-names" aria-hidden="true">
      {players.map(({ id, label }) => {
        const emoji = !muted.includes(id) && emojis.get(id), said = says.get(id);
        return (
          <div key={id} ref={(el) => { if (el) live.tags.set(id, el); else live.tags.delete(id); }}>
            {said && <p key={said.no} className="cm-live-said">{said.text}</p>}
            {emoji && <span key={emoji.no} className="cm-live-emoji">{emoji.text}</span>}
            {id !== me && <b style={{ "--own": colourOf(id) }}>{label}</b>}
          </div>
        );
      })}
    </div>
  );
}

// The place somebody is at, or the closest one
function nearest([x, y]) {
  const far = ({ box: b }) => Math.hypot(Math.max(b.left - x, 0, x - b.right), Math.max(b.bottom - y, 0, y - b.top));
  return places.reduce((best, p) => (far(p) < far(best) ? p : best)).name;
}

// Who is on the map, and near which place their figure is
function LiveList({ live, me, own, others, muted }) {
  const spots = () => new Map([...live.others].map(([id, o]) => [id, nearest(o.to.at)]));
  const [near, setNear] = useState(spots);
  useEffect(() => { const timer = setInterval(() => setNear(spots()), 1000); return () => clearInterval(timer); });
  return (
    <ul>
      {own && <li><i style={{ background: OWN }} /><span>{own.label}</span><small>You</small></li>}
      {others.map(({ id, label }) => <li key={`${me} ${id}`}><i style={{ background: colourOf(id) }} /><span>{label}</span>{near.has(id) && <small>near {near.get(id)}</small>}<button type="button" aria-label={`${muted.includes(id) ? "Unmute" : "Mute"} ${label}`} onClick={() => live.mute(id, !muted.includes(id))}>{muted.includes(id) ? "Unmute" : "Mute"}</button></li>)}
    </ul>
  );
}

// An emoji for everyone, and words for who stands close by
function Greet({ live, near, unheard }) {
  const [text, setText] = useState(""), [known, setKnown] = useState(unheard);
  const send = (e) => {
    e.preventDefault();
    if (!text.trim()) return;
    setKnown(unheard); live.speak(text.trim()); setText("");
  };
  return (
    <div className="cm-live-greet">
      <div role="group" aria-label="Send an emoji">{EMOJIS.map((e, i) => <button key={e} type="button" aria-label={`Send ${e}`} onClick={() => live.wave(i)}>{e}</button>)}</div>
      {near.length || text ? (
        <form onSubmit={send}>
          <input type="text" value={text} maxLength={WORDS} autoComplete="off" enterKeyHint="send" aria-label="Message" placeholder={near.length === 1 ? `Message ${near[0].label}` : "Message who is near"} onChange={(e) => setText(e.target.value)} onKeyDown={(e) => { if (e.key === "Escape") e.currentTarget.blur(); }} />
          <button type="submit" aria-label="Send message" disabled={!text.trim() || !near.length}><Icon d="M5 12h14M13 6l6 6-6 6" /></button>
        </form>
      ) : null}
      {(!near.length || unheard > known) && <p>{unheard > known ? "Nobody was close enough to hear that." : "Walk up to someone to send them a message."}</p>}
    </div>
  );
}

// In the card of the game: how many are on the map, who they are, and a greeting for them
export function LiveRow({ live, isOpen, onOpen }) {
  const { state, me, players, named, muted, near, unheard } = useLiveView(live);
  const [greets, setGreets] = useState(false);
  if (state === "off") return null;
  const isOn = state === "on", others = players.filter((p) => p.id !== me), own = players.find((p) => p.id === me), close = others.filter((p) => near.includes(p.id));
  const text = isOn ? (others.length ? `${players.length} on the map now` : "Only you on the map now") : { full: "The map is full, playing alone", elsewhere: "Playing in another window", joining: "Looking for other players…" }[state];
  return (
    <>
      <div className="cm-game-row cm-live-row">
        {isOn ? <button type="button" aria-expanded={isOpen} onClick={() => { playSound("click"); onOpen(!isOpen); }}><i className="cm-live-dot" />{text}<Icon d="M6 9l6 6 6-6" /></button> : <p><i className="cm-live-dot is-off" />{text}</p>}
        {isOn && <button type="button" className="cm-game-go" aria-expanded={greets} onClick={() => { playSound("click"); setGreets(!greets); }}>{close.length ? "Talk" : "Say hi"}</button>}
        {state === "elsewhere" && <button type="button" className="cm-game-go" onClick={live.here}>Play here</button>}
      </div>
      {isOn && greets && <Greet live={live} near={close} unheard={unheard} />}
      {isOn && named === null && (
        <div className="cm-live-ask">
          <p>Show your first name to other players?</p>
          <span><button type="button" onClick={() => live.setNamed(false)}>No</button><button type="button" className="is-yes" onClick={() => live.setNamed(true)}>Show it</button></span>
        </div>
      )}
      {isOn && isOpen && (
        <div className="cm-live-list">
          <LiveList live={live} me={me} own={own} others={others} muted={muted} />
          <label><input type="checkbox" checked={named === true} onChange={(e) => live.setNamed(e.target.checked)} />Show my first name to others</label>
        </div>
      )}
    </>
  );
}
