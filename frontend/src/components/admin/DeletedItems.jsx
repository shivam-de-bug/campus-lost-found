import { useState } from "react";
import DeskRow from "../guard/DeskRow";
import PageBanner from "../PageBanner";
import { TrashIcon, UndoIcon } from "../Icons";
import { useBackCloses } from "../../utils/back";
import { formatDay } from "../../utils/deskTime";

// What admins deleted in the last week. After that the server erases it.
export default function DeletedItems({ items, onBack, onRestore, onErase }) {
  const [now] = useState(() => Date.now() / 1000);
  useBackCloses(onBack);
  const left = (item) => Math.max(1, Math.ceil((item.gone_at - now) / 86400));

  return (
    <div className="animate-slide-up">
      <PageBanner scene="admin-items" title="Deleted items" line="Kept for 7 days, then erased for good" onBack={onBack} />
      {items.length === 0 ? (
        <div className="alerts-empty"><TrashIcon size={28} /><p>Nothing was deleted in the last 7 days</p></div>
      ) : (
        <ul className="desk-list item-boxes deleted-items">
          {items.map((item) => {
            const title = item.description || item.category || "Unnamed item";
            return (
              <DeskRow key={item.filename} filename={item.filename} title={title} side={(
                <>
                  <button type="button" className="soft-btn" aria-label={`Restore ${title}`} onClick={() => onRestore(item)}><UndoIcon size={16} />Restore</button>
                  <button type="button" className="row-delete" aria-label={`Erase ${title} now`} onClick={() => onErase(item)}><TrashIcon size={18} /></button>
                </>
              )}>
                <p>Deleted {formatDay(item.deleted_at)}</p>
                <p>By {item.deleted_by}</p>
                <p className={`desk-note ${left(item) > 2 ? "" : "warn"}`}>{left(item)} {left(item) === 1 ? "day" : "days"} left</p>
              </DeskRow>
            );
          })}
        </ul>
      )}
    </div>
  );
}
