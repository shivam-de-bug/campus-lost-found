import { useState } from "react";
import { CloseButton, Icon } from "./Icon";
import { EMOJIS, WORDS, colourOf, useLiveView } from "./live";

// An emoji for everyone, words for who stands close by, and who may see one's own name
export default function Talk({ live, onClose }) {
  const { me, near, known, muted, unheard, named, count } = useLiveView(live);
  const [text, setText] = useState(""), [told, setTold] = useState(unheard);
  const send = (e) => {
    e.preventDefault();
    if (!text.trim()) return;
    setTold(unheard); live.speak(text.trim()); setText("");
    if (window.matchMedia("(pointer: fine)").matches) document.activeElement?.blur(); // the keys move the player again
  };
  return (
    <section className="cm-game-card cm-talk" aria-label="Talk to other players">
      <div className="cm-game-now"><div><strong>{near.length ? "Talk" : "Say hi"}</strong><p>{unheard > told ? "Nobody was close enough to hear that" : near.length ? "Only who is close by can read it" : count > 1 ? "Walk up to someone to send them a message" : "You are the only one on the map right now"}</p></div><CloseButton onClick={onClose} /></div>
      <div className="cm-live-greet">
        <div role="group" aria-label="Send an emoji">{EMOJIS.map((e, i) => <button key={e} type="button" aria-label={`Send ${e}`} onClick={() => live.wave(i)}>{e}</button>)}</div>
        {(near.length > 0 || text) && (
          <form onSubmit={send}>
            <input type="text" value={text} maxLength={WORDS} autoComplete="off" enterKeyHint="send" aria-label="Message" placeholder={near.length === 1 ? `Message ${known.get(near[0])}` : "Message who is near"} onChange={(e) => setText(e.target.value)} onKeyDown={(e) => { if (e.key === "Escape") e.currentTarget.blur(); }} />
            <button type="submit" aria-label="Send message" disabled={!text.trim() || !near.length}><Icon d="M5 12h14M13 6l6 6-6 6" /></button>
          </form>
        )}
      </div>
      {near.length > 0 && (
        <ul className="cm-talk-near">
          {near.map((id) => <li key={id}><i style={{ background: colourOf(id) }} /><span>{known.get(id)}</span><button type="button" aria-label={`${muted.includes(id) ? "Unmute" : "Mute"} ${known.get(id)}`} onClick={() => live.mute(id, !muted.includes(id))}>{muted.includes(id) ? "Unmute" : "Mute"}</button></li>)}
        </ul>
      )}
      <label className="cm-talk-name"><input type="checkbox" checked={named === true} onChange={(e) => live.setNamed(e.target.checked)} /><span>Show my first name to others{named !== true && known.has(me) ? ` (now ${known.get(me)})` : ""}</span></label>
    </section>
  );
}
