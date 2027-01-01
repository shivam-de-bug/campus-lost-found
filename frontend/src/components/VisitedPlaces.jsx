import { Suspense, lazy, useMemo, useState } from "react";
import { MAX_VISITED, placeName, placeOf } from "../utils/places";
import useWatches from "../utils/useWatches";
import { MapIcon } from "./Icons";
import Optional from "./Optional";
import { PlaceWindow } from "./PlaceInput";

const VisitedRoute = lazy(() => import("../campus/VisitedRoute"));

// "Where did you go?" in a lost report: the other places it may be at. `value` is their ids, "library,canteen".
// `onChange` gets them, and the place for the report itself if it has none yet.
// Nothing with a server that would not watch these places; it is as old as one without alerts about finds.
export default function VisitedPlaces({ location, value, items, onChange, onOpenItem }) {
  const [open, setOpen] = useState(false), { list } = useWatches();
  const first = placeOf(location);
  const ids = useMemo(() => [...new Set([first, ...value.split(",")])].filter((id) => id && placeName(id)), [first, value]);
  const choose = (chosen) => {
    setOpen(false);
    const keeps = first ? chosen.includes(first) : Boolean(location.trim());
    const others = (keeps ? chosen.filter((id) => id !== first) : chosen.slice(1)).slice(0, MAX_VISITED);
    onChange(others.join(","), keeps ? null : placeName(chosen[0]));
  };
  if (!list) return null;
  return (
    <div className="visited">
      <div className="visited-top">
        <div><strong>Went to more places?</strong><span>{ids.length > 1 ? "We watch all of these for you" : "Mark them, and we watch them all for you"}</span></div>
        <button type="button" className="soft-btn" onClick={() => setOpen(true)}><MapIcon size={16} />{ids.length > 1 ? "Change" : "Where did you go?"}</button>
      </div>
      {ids.length > 1 && (
        <>
          <ol>{ids.map((id, i) => <li key={id}><i>{i + 1}</i>{placeName(id)}{id !== first && <button type="button" aria-label={`Remove ${placeName(id)}`} onClick={() => onChange(ids.filter((o) => o !== id && o !== first).join(","), null)}>×</button>}</li>)}</ol>
          <Optional instead={null}><Suspense fallback={<span className="on-map-wait" />}><VisitedRoute ids={ids} items={items} onOpenItem={onOpenItem} /></Suspense></Optional>
        </>
      )}
      {open && <PlaceWindow title="Where did you go?" onClose={() => setOpen(false)} items={items} visit={{ ids, onDone: choose }} />}
    </div>
  );
}
