import { Component, Suspense, lazy, useState } from "react";
import { createPortal } from "react-dom";
import { ArrowLeftIcon, MapIcon } from "./Icons";
import { useBackCloses } from "../utils/back";
import { withPlace } from "../utils/places";

const CampusMap = lazy(() => import("../campus/CampusMap"));

// Without it, a map that can't be loaded would take the half-written form down with it
class MapOrNote extends Component {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  render() { return this.state.failed ? <p className="cm-wait" role="alert">The map could not be loaded. Go back and type the place.</p> : this.props.children; }
}

// The campus map over the whole window, to choose a place from its list or by tapping it
function PlaceWindow({ title, onPick, onClose }) {
  useBackCloses(onClose);
  return createPortal(
    // What happens in here must not reach the form or window it was opened from
    <div className="cm-page cm-pick" role="dialog" aria-modal="true" aria-label={title} onClick={(e) => e.stopPropagation()}
      onKeyDown={(e) => { e.stopPropagation(); if (e.key === "Escape" && !e.target.value) onClose(); }}>
      <header className="cm-page-top">
        <button type="button" className="cm-icon-btn" onClick={onClose} aria-label="Back"><ArrowLeftIcon size={20} /></button>
        <h1>{title}</h1>
      </header>
      <div className="cm-page-map"><MapOrNote><Suspense fallback={<p className="cm-wait" role="status">Loading the map</p>}><CampusMap onPick={onPick} /></Suspense></MapOrNote></div>
    </div>,
    document.body,
  );
}

// A box to write a place in, with a button to choose it on the campus map. `onChange` gets the text.
export default function PlaceInput({ value, onChange, title = "Choose a place", ...more }) {
  const [open, setOpen] = useState(false);
  return (
    <span className="place-input">
      <input type="text" {...more} value={value} onChange={(e) => onChange(e.target.value)} />
      <button type="button" aria-label="Choose on the campus map" onClick={() => setOpen(true)}><MapIcon size={19} /></button>
      {open && <PlaceWindow title={title} onClose={() => setOpen(false)} onPick={(id) => { onChange(withPlace(value, id)); setOpen(false); }} />}
    </span>
  );
}
