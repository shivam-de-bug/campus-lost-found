import { useState } from "react";
import { createPortal } from "react-dom";
import { PlacePicks } from "../KeptAt";
import { useBackCloses } from "../../utils/back";

// One new place for several items. `left` is how many of the chosen ones are not at the desk.
export default function MoveItems({ count, left, places, onCancel, onMove }) {
  const [place, setPlace] = useState("");
  useBackCloses(onCancel);
  const save = (e) => { e.preventDefault(); onMove(place.trim()); };
  return createPortal(
    <div className="modal-overlay" style={{ zIndex: 1250 }} onClick={onCancel}>
      <form className="edit-report confirm" role="dialog" aria-modal="true" aria-label="Move items" onSubmit={save}
        onClick={(e) => e.stopPropagation()} onKeyDown={(e) => { if (e.key === "Escape") onCancel(); }}>
        <div className="edit-report-top">
          <h3>Move {count} {count === 1 ? "item" : "items"}</h3>
          <button type="button" className="details-close" onClick={onCancel} aria-label="Close"><i className="fas fa-times"></i></button>
        </div>
        <label>Where are they kept now?
          <input type="text" value={place} maxLength={80} placeholder="E.g., Gate 1, shelf B" autoFocus onChange={(e) => setPlace(e.target.value)} />
        </label>
        <PlacePicks places={places} value={place} onPick={setPlace} />
        {left > 0 && <p>{left} of the items you chose {left === 1 ? "is" : "are"} not at the desk, so {left === 1 ? "it stays as it is" : "they stay as they are"}.</p>}
        <div className="edit-report-buttons">
          <button type="button" className="btn-secondary" onClick={onCancel}>Cancel</button>
          <button type="submit" className="btn-primary" disabled={!place.trim()}>Move</button>
        </div>
      </form>
    </div>,
    document.body
  );
}
