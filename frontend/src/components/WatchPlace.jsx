import { useState } from "react";
import useWatches, { addWatch, removeWatch } from "../utils/useWatches";
import { BellIcon } from "./Icons";
import { useToast } from "./ToastContext";

// On the map: an alert whenever something is found at this place
export default function WatchPlace({ place }) {
  const { list } = useWatches(), toast = useToast(), [busy, setBusy] = useState(false);
  if (!list) return null;
  const own = list.find((w) => w.place_id === place.id && !w.what);
  const change = async () => {
    setBusy(true);
    try {
      if (own) await removeWatch(own.id);
      else { await addWatch({ what: "", place_id: place.id }); toast.success(`We'll tell you when something is found at ${place.name}`); }
    } catch (err) { toast.failed("Could not change this alert", err); } finally { setBusy(false); }
  };
  return (
    <button type="button" className="line-btn cm-go" aria-pressed={Boolean(own)} disabled={busy} onClick={change}>
      <BellIcon size={17} />{own ? "Stop telling me about finds here" : "Tell me when something is found here"}
    </button>
  );
}
