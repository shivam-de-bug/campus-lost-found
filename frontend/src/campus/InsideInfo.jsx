import { useEffect, useRef } from "react";
import ItemRows from "../components/ItemRows";
import { floorName } from "../utils/floors";
import { FloorChips } from "./Floors";
import { CloseButton, Icon } from "./Icon";
import { INSIDE, isDescribed, listOn, lowestOf, textOf } from "./rooms";
import { toneOf } from "./plans";

const START = (text) => text[0].toUpperCase() + text.slice(1);

// What is on a floor: its rooms, and the items there. `found`: [{ item, floor, room }], or null without signing in
export default function InsideInfo({ place, floor, room, found, counts, rowOf, onFloor, onRoom, onBack, onClose }) {
  const rooms = listOn(place.id, floor), own = (found || []).filter((f) => f.floor === floor), lost = (found || []).filter((f) => f.floor === null).length;
  const floors = new Map();
  for (const f of found || []) if (f.floor !== null) floors.set(f.floor, (floors.get(f.floor) || 0) + 1);
  const list = useRef(null);
  useEffect(() => { if (room) list.current?.querySelector('[aria-expanded="true"]')?.scrollIntoView({ block: "nearest", behavior: "smooth" }); }, [room]);
  return (
    <section className="cm-info cm-inside-info" aria-label={`Inside ${place.name}`}>
      <div className="cm-info-top">
        <button type="button" className="cm-icon-btn cm-inside-back" onClick={onBack} aria-label={`Back to ${place.name}`}><Icon d="M19 12H5M11 6l-6 6 6 6" /></button>
        <div><h2>{place.name}</h2><p>{START(floorName(floor))}</p></div>
        <CloseButton onClick={onClose} />
      </div>
      <FloorChips levels={place.levels} lowest={lowestOf(place.id)} value={floor} counts={floors} onChange={(n) => n !== null && onFloor(n)} />
      {isDescribed(place.id, floor) ? (
        <ul className="cm-room-list" ref={list}>
          {rooms.map((r) => {
            const open = r.id === room, here = own.filter((f) => f.room?.id === r.id);
            return (
              <li key={r.id}>
                <button type="button" aria-expanded={open} onClick={() => onRoom(open ? null : r.id)}>
                  <i style={{ background: `var(--in-${toneOf(r.kind)})` }} /><span><strong>{r.title}</strong>{textOf(r) && <small>{textOf(r)}</small>}</span>{counts.get(r.id) > 0 && <b>{counts.get(r.id)}</b>}
                </button>
                {open && (r.note || here.length > 0 || found) && <div className="cm-room-more">{r.note && <p>{r.note}</p>}{here.length > 0 ? <ItemRows rows={here.map((f) => rowOf(f.item))} /> : found && !r.note && <p>No item here names this room.</p>}</div>}
              </li>
            );
          })}
        </ul>
      ) : <p className="cm-inside-none">There are no room details for this floor yet.</p>}
      {own.length > 0 && !room && <><h3>Lost and found on the {floorName(floor)}</h3><ItemRows rows={own.map((f) => rowOf(f.item))} /></>}
      {lost > 0 && <p className="cm-inside-note">{lost === 1 ? "1 item" : `${lost} items`} in this building {lost === 1 ? "names" : "name"} no floor.</p>}
      <p className="cm-inside-note">{INSIDE[place.id].about}</p>
      <p className="cm-inside-note">Where the rooms lie on the floor, and what stands in them, is an estimate.{isDescribed(place.id, floor) && " Plain areas have no details yet."}</p>
    </section>
  );
}
