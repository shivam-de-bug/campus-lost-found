import { useState } from "react";
import { createPortal } from "react-dom";
import { useBackCloses } from "../utils/back";
import { closeSmoothly } from "../utils/motion";
import { GROUPS, mapPlaces } from "../utils/places";
import useWatches, { addWatch, removeWatch, watchName } from "../utils/useWatches";
import CustomSelect from "./CustomSelect";
import { BellIcon } from "./Icons";
import { useToast } from "./ToastContext";

const COMMON = ["Wallet", "Phone", "Keys", "ID card", "Bottle", "Earphones"];
const PLACES = [{ value: "", label: "Anywhere on campus" }, ...GROUPS.flatMap(([id, title]) => mapPlaces.filter((p) => p.group === id).map((p) => ({ value: p.id, label: p.name, group: title })))];

function WatchWindow({ first = "", onClose }) {
  const toast = useToast();
  const [what, setWhat] = useState(first), [place, setPlace] = useState(""), [busy, setBusy] = useState(false);
  useBackCloses(onClose);
  const ready = /[\p{L}\p{N}]/u.test(what) || (place && !what.trim());
  const send = async (e) => {
    e.preventDefault();
    if (!ready || busy) return;
    setBusy(true);
    try {
      await addWatch({ what: what.trim(), place_id: place });
      toast.success("We'll tell you when one is found");
      onClose();
    } catch (err) {
      toast.failed("Could not set this alert", err);
      setBusy(false);
    }
  };
  return createPortal(
    <div className="modal-overlay" onClick={onClose}>
      <form className="edit-report" role="dialog" aria-modal="true" aria-label="Tell me when" onSubmit={send} onClick={(e) => e.stopPropagation()}>
        <div className="edit-report-top"><h3>Tell me when this is found</h3><button type="button" className="details-close" aria-label="Close" onClick={onClose}><i className="fas fa-times"></i></button></div>
        <label>What is it?
          <input type="text" value={what} maxLength={40} placeholder="E.g., wallet. Leave empty for anything" onChange={(e) => setWhat(e.target.value)} />
        </label>
        <div className="watch-picks">{COMMON.map((name) => <button key={name} type="button" className={`filter-chip${what === name ? " active" : ""}`} aria-pressed={what === name} onClick={() => setWhat(what === name ? "" : name)}>{name}</button>)}</div>
        <div className="watch-where"><span>Where?</span><CustomSelect field label="Where" value={place} onChange={setPlace} options={PLACES} /></div>
        <p>It comes like your other alerts. For something you lost, a lost report finds more, because it also compares photos.</p>
        <div className="edit-report-buttons"><button type="button" className="btn-secondary" onClick={onClose}>Cancel</button><button type="submit" className="btn-primary" disabled={!ready || busy}>{busy ? "Saving..." : "Tell me"}</button></div>
      </form>
    </div>,
    document.body,
  );
}

// "Tell me when a wallet is found", without a lost report. Nothing with a server that cannot do it yet.
// `simple`: only the button, for beside a search that found nothing.
export default function TellMeWhen({ simple = false, first }) {
  const { list, most } = useWatches(), toast = useToast(), [open, setOpen] = useState(false);
  if (!list) return null;
  const remove = (w) => removeWatch(w.id).catch((err) => toast.failed("Could not remove this alert", err));
  const close = () => closeSmoothly(".modal-overlay", () => setOpen(false));
  const shows = open && <WatchWindow first={first} onClose={close} />;
  if (simple) return list.length < most && <><button type="button" className="btn-secondary" onClick={() => setOpen(true)}>Just tell me when one is found</button>{shows}</>;
  return (
    <div className="watches" role="group" aria-label="Alerts about new finds">
      {list.length > 0 && <span>Tell me about</span>}
      {list.map((w) => <span key={w.id} className="watch">{watchName(w)}<button type="button" aria-label={`Stop alerts about ${watchName(w)}`} onClick={() => remove(w)}>×</button></span>)}
      {list.length < most && <button type="button" className="soft-btn" onClick={() => setOpen(true)}><BellIcon size={15} />{list.length ? "Add" : "Tell me when something is found"}</button>}
      {shows}
    </div>
  );
}
