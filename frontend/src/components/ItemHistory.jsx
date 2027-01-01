import { useEffect, useState } from "react";
import API from "../api/apiClient";
import { formatMoment } from "../utils/itemDetails";
import { BoxIcon, CheckCircleIcon, ChevronRightIcon, ClockIcon, CloseIcon, GavelIcon, HandIcon, PencilIcon, PinIcon, PlusCircleIcon, TrashIcon, UndoIcon } from "./Icons";

const ICONS = {
  reported: PlusCircleIcon, edited: PencilIcon, moved: PinIcon, approved: CheckCircleIcon, rejected: CloseIcon, handed_over: HandIcon,
  undone: UndoIcon, received: BoxIcon, held: UndoIcon, restored: UndoIcon, disputed: GavelIcon, deleted: TrashIcon,
};

// What happened to an item and who did it, newest first. Closed it shows only the latest.
// Without it when the server does not keep a history yet.
export default function ItemHistory({ filename }) {
  const [events, setEvents] = useState([]);
  const [open, setOpen] = useState(false);

  useEffect(() => {
    let here = true;
    API.getItemHistory(filename).then((d) => here && setEvents(d.events || [])).catch(() => {});
    return () => { here = false; };
  }, [filename]);

  if (events.length === 0) return null;
  const who = (e) => [e.by ? `By ${e.by}${["guard", "admin"].includes(e.role) ? ` (${e.role})` : ""}` : e.action === "approved" && "By the AI check", e.at && formatMoment(e.at)].filter(Boolean).join(" · ");
  return (
    <div className={`item-history ${open ? "is-open" : ""}`}>
      <button type="button" aria-expanded={open} onClick={() => setOpen(!open)}>
        <ClockIcon size={19} />
        <span><strong>History</strong>{!open && <small>{events[0].text}</small>}</span>
        <ChevronRightIcon size={17} />
      </button>
      {open && (
        <ol>
          {events.map((e, i) => {
            const Icon = ICONS[e.action] || ClockIcon;
            return (
              <li key={i}>
                <i><Icon size={15} /></i>
                <div>
                  <p>{e.text}</p>
                  {e.detail && <small>{e.detail}</small>}
                  <small>{who(e)}</small>
                </div>
              </li>
            );
          })}
        </ol>
      )}
    </div>
  );
}
