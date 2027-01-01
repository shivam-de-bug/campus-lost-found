import { useMemo, useState } from "react";
import ItemRows from "../components/ItemRows";
import { formatLocation } from "../utils/formatLocation";
import MiniMap from "./MiniMap";
import { foundOnTrail, trailRoute } from "./trail";

const MOST = 6;

// The way through the places of a lost report, and what was found there and beside it during the last week
export default function VisitedRoute({ ids, items, onOpenItem }) {
  const found = useMemo(() => { const { there, along } = foundOnTrail(items, ids, trailRoute(ids), "week"); return [...there, ...along].filter((i) => (i.status || "held") === "held"); }, [ids, items]);
  const [open, setOpen] = useState(false);
  return (
    <>
      <MiniMap ids={ids} />
      {found.length > 0 && (
        <div className="visited-found">
          <p>{found.length === 1 ? "1 item was" : `${found.length} items were`} found on your way this week</p>
          <button type="button" className="soft-btn" aria-expanded={open} onClick={() => setOpen(!open)}>{open ? "Close" : "Look first"}</button>
          {open && <ItemRows rows={found.slice(0, MOST).map((item) => ({ id: item.filename, item, title: item.description || item.category || "Unnamed item", text: formatLocation(item.location), onOpen: () => onOpenItem(item) }))} />}
          {open && found.length > MOST && <p>These are the newest. Browse shows all of them.</p>}
        </div>
      )}
    </>
  );
}
