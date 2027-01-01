import { useState } from "react";
import CustomSelect from "../CustomSelect";
import DeskRow, { DeskRowsLoading } from "../guard/DeskRow";
import ItemFilters from "../guard/ItemFilters";
import DeletedItems from "./DeletedItems";
import ItemStatus from "./ItemStatus";
import { stateOf } from "../../utils/handIn";
import MoveItems from "./MoveItems";
import ConfirmModal from "../ConfirmModal";
import PageBanner from "../PageBanner";
import { BoxIcon, CheckIcon, CloseIcon, PinIcon, TagIcon, TrashIcon, UserIcon } from "../Icons";
import { matchesFilters, NO_FILTERS } from "../../utils/deskFilters";
import { useBackCloses } from "../../utils/back";
import { closeSmoothly } from "../../utils/motion";
import { daysUntilRemoval, formatDay } from "../../utils/deskTime";
import { formatLocation } from "../../utils/formatLocation";
import { readSaved } from "../../utils/savedItems";
import API from "../../api/apiClient";

const STATUSES = [
  { value: "all", label: "All statuses" }, { value: "held", label: "At the desk" }, { value: "coming", label: "Not handed in" }, { value: "lost", label: "Lost" },
  { value: "ready", label: "Ready to collect" }, { value: "claimed", label: "Handed over" }, { value: "disputed", label: "Disputed" },
];

// `deleted` holds what was deleted lately. It is null when the server deletes for good, and then
// several items can't be chosen either.
export default function Items({ items, loading, tab, onTab, onOpen, onDelete, deleted, onRestore, onErase, places, onMoveAll, onDeleteAll }) {
  const [seeDeleted, setSeeDeleted] = useState(false);
  const [picked, setPicked] = useState(null); // file names while choosing several, else null
  const [asking, setAsking] = useState(null); // "move" | "delete"
  useBackCloses(() => setPicked(null), Boolean(picked));
  const [now] = useState(() => Date.now() / 1000);
  const [filters, setFilters] = useState(NO_FILTERS);
  const [status, setStatus] = useState("all");
  const statusOf = (i) => i.status || "held";
  const waited = (i) => Math.max(0, Math.floor((now - i.ready_at) / 86400));
  const daysLeft = (i) => (statusOf(i) === "held" ? daysUntilRemoval(i, now) : null);
  const saved = readSaved(API.getCurrentUser()?.email);
  const tabs = {
    all: ["All", () => true],
    found: ["Found", (i) => !["lost", "claimed"].includes(statusOf(i))],
    ...(items.some((i) => stateOf(i) === "coming") || tab === "coming" ? { coming: ["Not handed in", (i) => stateOf(i) === "coming"] } : {}),
    ...(items.some((i) => stateOf(i) === "ready") || tab === "ready" ? { ready: ["Ready to collect", (i) => stateOf(i) === "ready"] } : {}),
    lost: ["Lost", (i) => statusOf(i) === "lost"],
    claimed: ["Returned", (i) => statusOf(i) === "claimed"],
    leaving: ["Expiring", (i) => daysLeft(i) !== null],
    ...(items.some((i) => saved.includes(i.filename)) || tab === "saved" ? { saved: ["Saved", (i) => saved.includes(i.filename)] } : {}),
  };
  const locations = Array.from(new Set(items.map((i) => (i.location || "").trim()).filter(Boolean)));
  const shown = items
    .filter((i) => tabs[tab][1](i) && (status === "all" || stateOf(i) === status) && matchesFilters(i, filters, [i.reported_by, i.kept_at, i.claimed_by_name]))
    .sort((a, b) => (b.timestamp || 0) - (a.timestamp || 0));
  const chosen = picked ? shown.filter((i) => picked.includes(i.filename)) : []; // a search may hide some
  const atDesk = chosen.filter((i) => ["held", "ready", "disputed"].includes(stateOf(i)) && !i.not_received);
  const pick = ({ filename }) => setPicked((all) => (all.includes(filename) ? all.filter((f) => f !== filename) : [...all, filename]));
  const closeAsking = () => closeSmoothly(".modal-overlay", () => setAsking(null));
  const act = async (work, list) => { setAsking(null); if (await work(list.map((i) => i.filename))) setPicked(null); };
  const clear = () => { setFilters(NO_FILTERS); setStatus("all"); onTab("all"); };

  if (seeDeleted && deleted) return <DeletedItems items={deleted} onBack={() => setSeeDeleted(false)} onRestore={onRestore} onErase={onErase} />;
  return (
    <div className="animate-slide-up">
      <PageBanner scene="admin-items" title="Items" />
      <div className="pill-row">
        {Object.entries(tabs).map(([id, [label, test]]) => (
          <button key={id} type="button" className="pill" aria-pressed={tab === id} onClick={() => onTab(id)}>{label} ({items.filter(test).length})</button>
        ))}
      </div>
      <ItemFilters filters={filters} onChange={setFilters} locations={locations} placeholder="Search item, place or reporter" activeCount={status === "all" ? 0 : 1}>
        <CustomSelect value={status} onChange={setStatus} options={STATUSES} />
      </ItemFilters>
      {deleted && !(loading && items.length === 0) && (
        <div className="list-tools">
          <span>{shown.length} {shown.length === 1 ? "item" : "items"}</span>
          <button type="button" className="line-btn" onClick={() => { setPicked(null); setSeeDeleted(true); }}><TrashIcon size={15} />Recently deleted{deleted.length > 0 && ` (${deleted.length})`}</button>
          {(shown.length > 0 || picked) && <button type="button" className="soft-btn" aria-pressed={Boolean(picked)} onClick={() => setPicked(picked ? null : [])}><CheckIcon size={15} />{picked ? "Done" : "Select"}</button>}
        </div>
      )}
      {loading && items.length === 0 ? <DeskRowsLoading className="desk-list item-boxes" /> : shown.length === 0 ? (
        <div className="alerts-empty">
          <BoxIcon size={28} />
          <p>{items.length ? "Nothing matches your search" : "No items yet"}</p>
          {items.length > 0 && <button type="button" className="line-btn" onClick={clear}>Clear filters</button>}
        </div>
      ) : (
        <ul className={`desk-list item-boxes ${picked ? "is-picking" : ""}`}>
          {shown.map((item) => {
            const left = daysLeft(item);
            return (
              <DeskRow
                key={item.filename}
                filename={item.filename}
                title={item.description || item.category || "Unnamed item"}
                onOpen={() => (picked ? pick(item) : onOpen(item))}
                picked={picked ? picked.includes(item.filename) : undefined}
                badge={<ItemStatus withIcon status={stateOf(item)} />}
                side={!picked && <button type="button" className="row-delete" aria-label={`Delete ${item.description || "item"}`} onClick={() => onDelete(item)}><TrashIcon size={18} /></button>}
              >
                <p className="box-facts"><span><PinIcon size={14} />{[formatLocation(item.location) || "Campus", item.timestamp && formatDay(item.timestamp)].filter(Boolean).join(" · ")}</span></p>
                <p className="box-facts">
                  <span><TagIcon size={14} />{item.category || "Others"}</span>
                  <span><UserIcon size={14} />By {item.reported_by || "anonymous"}</span>
                </p>
                {item.kept_at && item.status !== "claimed" && <p>Kept at {item.kept_at}</p>}
                {item.status === "ready" && <p className={`desk-note ${waited(item) < 3 ? "good" : "warn"}`}>For {item.claimed_by_name} · {waited(item) === 0 ? "Approved today" : `Waiting ${waited(item)} ${waited(item) === 1 ? "day" : "days"}`}</p>}
                {left !== null && <p className="desk-note warn">{left > 0 ? `Will be removed in ${left} ${left === 1 ? "day" : "days"}` : "Due to be removed"}</p>}
              </DeskRow>
            );
          })}
        </ul>
      )}
      {picked && (
        <div className="pick-bar" role="toolbar" aria-label="Chosen items">
          <button type="button" className="pick-close" aria-label="Stop choosing" onClick={() => setPicked(null)}><CloseIcon size={18} /></button>
          <span aria-live="polite">{chosen.length} selected</span>
          <button type="button" className="line-btn" onClick={() => setPicked(chosen.length === shown.length ? [] : shown.map((i) => i.filename))}>{chosen.length === shown.length && shown.length > 0 ? "None" : "All"}</button>
          <button type="button" className="soft-btn" disabled={atDesk.length === 0} onClick={() => setAsking("move")}>Move</button>
          <button type="button" className="soft-btn is-danger" disabled={chosen.length === 0} onClick={() => setAsking("delete")}>Delete</button>
        </div>
      )}
      {asking === "move" && <MoveItems count={atDesk.length} left={chosen.length - atDesk.length} places={places || []} onCancel={closeAsking} onMove={(place) => act((names) => onMoveAll(names, place), atDesk)} />}
      {asking === "delete" && (
        <ConfirmModal danger title={chosen.length === 1 ? "Delete this item?" : `Delete ${chosen.length} items?`} message="Nobody sees them any more. You can bring them back from Recently deleted for 7 days."
          confirmLabel="Delete" onCancel={closeAsking} onConfirm={() => act(onDeleteAll, chosen)} />
      )}
    </div>
  );
}
