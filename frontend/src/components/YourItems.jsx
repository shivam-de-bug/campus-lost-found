import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { deskId } from "../utils/places";
import { BoxIcon, CheckCircleIcon, ClockIcon, LinkIcon, SearchIcon } from "./Icons";

const ICONS = { ready: CheckCircleIcon, match: LinkIcon, handin: BoxIcon, coming: ClockIcon, searching: SearchIcon };
const SHOWN = 3;

// What is going on with this person's own items. On phones one line, which opens to all of them; in the side column
// of laptops (`rail`) a short list. Nothing, if nothing is open.
export default function YourItems({ entries, rail = false, onOpen, onViewAll }) {
  const navigate = useNavigate();
  const [open, setOpen] = useState(false);
  if (!entries.length) return null;
  const shown = entries.slice(0, rail ? SHOWN : open ? entries.length : 1), rest = entries.length - shown.length;
  const wayTo = (e) => {
    const to = e.kind === "ready" ? deskId(e.item.pickup.place) : e.kind === "handin" ? deskId() : null;
    return to && `/campus-map?to=${to}${e.from && e.from !== to ? `&from=${e.from}` : ""}`;
  };
  return (
    <section className={`your-items${rail ? " card is-rail" : ""}`} aria-label="Your items">
      {rail && <h3>Your items</h3>}
      <ul>
        {shown.map((e) => {
          const Icon = ICONS[e.kind], way = wayTo(e);
          return (
            <li key={`${e.kind} ${e.id}`} className={`is-${e.kind}`}>
              <button type="button" className="your-item" onClick={() => onOpen(e.match || e.item)}>
                <i><Icon size={18} /></i>
                <span><strong>{e.title}</strong>{e.text}</span>
              </button>
              {way ? <button type="button" className="soft-btn" onClick={() => navigate(way)}>Show the way</button>
                : e.match && <button type="button" className="soft-btn" onClick={() => onOpen(e.match)}>Look at it</button>}
            </li>
          );
        })}
      </ul>
      {(rest > 0 || (!rail && open && entries.length > 1)) && <button type="button" className="your-more" aria-expanded={rail ? undefined : open} onClick={rail ? onViewAll : () => setOpen(!open)}>{rail ? "View all in My Reports" : open ? "Show less" : `${rest} more`}</button>}
    </section>
  );
}
