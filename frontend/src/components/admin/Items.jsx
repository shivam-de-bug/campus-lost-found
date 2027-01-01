import { useState } from "react";
import CustomSelect from "../CustomSelect";
import DeskRow, { DeskRowsLoading } from "../guard/DeskRow";
import ItemFilters from "../guard/ItemFilters";
import ItemStatus from "./ItemStatus";
import PageBanner from "../PageBanner";
import { BoxIcon, PinIcon, TagIcon, TrashIcon, UserIcon } from "../Icons";
import { matchesFilters, NO_FILTERS } from "../../utils/deskFilters";
import { daysUntilRemoval, formatDay } from "../../utils/deskTime";
import { formatLocation } from "../../utils/formatLocation";
import { readSaved } from "../../utils/savedItems";
import API from "../../api/apiClient";

const STATUSES = [
  { value: "all", label: "All statuses" }, { value: "held", label: "At the desk" }, { value: "lost", label: "Lost" },
  { value: "ready", label: "Ready to collect" }, { value: "claimed", label: "Handed over" }, { value: "disputed", label: "Disputed" },
];

export default function Items({ items, loading, tab, onTab, onOpen, onDelete }) {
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
    ...(items.some((i) => i.status === "ready") || tab === "ready" ? { ready: ["Ready to collect", (i) => statusOf(i) === "ready"] } : {}),
    lost: ["Lost", (i) => statusOf(i) === "lost"],
    claimed: ["Returned", (i) => statusOf(i) === "claimed"],
    leaving: ["Expiring", (i) => daysLeft(i) !== null],
    ...(items.some((i) => saved.includes(i.filename)) || tab === "saved" ? { saved: ["Saved", (i) => saved.includes(i.filename)] } : {}),
  };
  const locations = Array.from(new Set(items.map((i) => (i.location || "").trim()).filter(Boolean)));
  const shown = items
    .filter((i) => tabs[tab][1](i) && (status === "all" || statusOf(i) === status) && matchesFilters(i, filters, [i.reported_by, i.kept_at, i.claimed_by_name]))
    .sort((a, b) => (b.timestamp || 0) - (a.timestamp || 0));
  const clear = () => { setFilters(NO_FILTERS); setStatus("all"); onTab("all"); };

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
      {loading && items.length === 0 ? <DeskRowsLoading className="desk-list item-boxes" /> : shown.length === 0 ? (
        <div className="alerts-empty">
          <BoxIcon size={28} />
          <p>{items.length ? "Nothing matches your search" : "No items yet"}</p>
          {items.length > 0 && <button type="button" className="line-btn" onClick={clear}>Clear filters</button>}
        </div>
      ) : (
        <ul className="desk-list item-boxes">
          {shown.map((item) => {
            const left = daysLeft(item);
            return (
              <DeskRow
                key={item.filename}
                filename={item.filename}
                title={item.description || item.category || "Unnamed item"}
                onOpen={() => onOpen(item)}
                badge={<ItemStatus withIcon status={item.status} />}
                side={<button type="button" className="row-delete" aria-label={`Delete ${item.description || "item"}`} onClick={() => onDelete(item)}><TrashIcon size={18} /></button>}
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
    </div>
  );
}
