import { colourOf, useLiveView } from "./live";

// What is above the figures: an emoji for all to see, and the name, the words and the horn of who is near. The 3D map moves them.
export function LiveNames({ live }) {
  const { me, known, emojis, says, honks, muted } = useLiveView(live);
  const ids = [...new Set([...known.keys(), ...emojis.keys(), ...says.keys(), ...honks])];
  return (
    <div className="cm-live-names" aria-hidden="true">
      {ids.map((id) => {
        const emoji = !muted.includes(id) && emojis.get(id), said = says.get(id);
        return (
          <div key={id} ref={(el) => { if (el) live.tags.set(id, el); else live.tags.delete(id); }}>
            {said && <p key={said.no} className="cm-live-said">{said.text}</p>}
            {emoji && <span key={emoji.no} className="cm-live-emoji">{emoji.text}</span>}
            {honks.includes(id) && <svg className="cm-live-honk" viewBox="0 0 24 24" width="30" height="30" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round"><path d="M9 15a4 4 0 0 1 6 0M6 12a8.5 8.5 0 0 1 12 0M3 9a13 13 0 0 1 18 0" /></svg>}
            {id !== me && known.has(id) && <b style={{ "--own": colourOf(id) }}>{known.get(id)}</b>}
          </div>
        );
      })}
    </div>
  );
}

// In the card of the game: only how many are on the map. Who they are is found out by going there.
export function LiveRow({ live }) {
  const { state, count, named } = useLiveView(live);
  if (state === "off") return null;
  const text = state === "on" ? (count > 1 ? `${count} players on the map now` : "Only you on the map now") : { full: "The map is full, playing alone", elsewhere: "Playing in another window", joining: "Looking for other players…" }[state];
  return (
    <>
      <div className="cm-game-row cm-live-row">
        <p><i className={`cm-live-dot${state === "on" ? "" : " is-off"}`} />{text}</p>
        {state === "elsewhere" && <button type="button" className="cm-game-go" onClick={live.here}>Play here</button>}
      </div>
      {state === "on" && named === null && (
        <div className="cm-live-ask">
          <p>Show your first name to players you meet?</p>
          <span><button type="button" onClick={() => live.setNamed(false)}>No</button><button type="button" className="is-yes" onClick={() => live.setNamed(true)}>Show it</button></span>
        </div>
      )}
    </>
  );
}
