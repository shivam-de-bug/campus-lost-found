import { Suspense, lazy, useState } from "react";
import { createPortal } from "react-dom";
import { ArrowLeftIcon, MapIcon } from "./Icons";
import Optional from "./Optional";
import { useBackCloses } from "../utils/back";
import { floorOf } from "../utils/floors";
import { placeOf, withPlace } from "../utils/places";

const CampusMap = lazy(() => import("../campus/CampusMap"));

// The campus map over the whole window, to choose a place from its list or by tapping it
export function PlaceWindow({ title, onClose, ...map }) {
  useBackCloses(onClose);
  return createPortal(
    // What happens in here must not reach the form or window it was opened from
    <div className="cm-page cm-pick" role="dialog" aria-modal="true" aria-label={title} onClick={(e) => e.stopPropagation()}
      onKeyDown={(e) => { e.stopPropagation(); if (e.key === "Escape" && !e.target.value) onClose(); }}>
      <header className="cm-page-top">
        <button type="button" className="cm-icon-btn" onClick={onClose} aria-label="Back"><ArrowLeftIcon size={20} /></button>
        <h1>{title}</h1>
      </header>
      <div className="cm-page-map"><Optional instead={<p className="cm-wait" role="alert">The map could not be loaded. Go back and type the place.</p>}><Suspense fallback={<p className="cm-wait" role="status">Loading the map</p>}><CampusMap {...map} /></Suspense></Optional></div>
    </div>,
    document.body,
  );
}

// A box to write a place in, with a button to choose it on the campus map. `onChange` gets the text.
// With `spot` ("" for none) the exact spot can be marked too, and `onChange` gets it second. It goes when the place changes.
export default function PlaceInput({ value, spot, onChange, title = "Choose a place", ...more }) {
  const [open, setOpen] = useState(false);
  const exact = spot !== undefined, place = placeOf(value);
  return (
    <>
    <span className="place-input">
      <input type="text" {...more} value={value} onChange={(e) => onChange(e.target.value, spot && placeOf(e.target.value) === place ? spot : "")} />
      <button type="button" aria-label="Choose on the campus map" onClick={() => setOpen(true)}><MapIcon size={19} /></button>
      {open && <PlaceWindow title={title} onClose={() => setOpen(false)} exact={exact} start={exact && place ? { place, spot, floor: floorOf(value) } : undefined}
        onPick={(id, { floor = null, spot: marked = "" } = {}) => { onChange(withPlace(value, id, floor), marked); setOpen(false); }} />}
    </span>
    {spot && <span className="place-spot">Exact spot marked<button type="button" onClick={() => onChange(value, "")}>Remove</button></span>}
    </>
  );
}
