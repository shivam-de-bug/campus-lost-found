import { useState } from "react";
import DeskRow from "./DeskRow";
import ItemFilters from "./ItemFilters";
import PageBanner from "../PageBanner";
import { LanguageToggle, useLanguage } from "../LanguageContext";
import { BoxIcon, PlusCircleIcon } from "../Icons";
import { daysUntilRemoval, formatDay } from "../../utils/deskTime";
import { formatLocation } from "../../utils/formatLocation";
import { matchesFilters } from "../../utils/deskFilters";

// Items at the security desk, with what is waiting for the guard on each.
export default function Desk({ items, waitingFor, loading, filters, onFilters, locations, onAdd, onOpen, onHandOver, onReview }) {
  const { t, tx } = useLanguage();
  const [now] = useState(() => Date.now() / 1000);
  const held = items.filter((i) => (i.status || "held") === "held");
  const handedOver = items.filter((i) => i.status === "claimed").length;
  const shown = held.filter((i) => matchesFilters(i, filters));
  const addButton = <button type="button" className="btn-primary desk-add" onClick={onAdd}><PlusCircleIcon size={19} />{t("addFoundItem")}</button>;

  return (
    <div className="animate-slide-up">
      <PageBanner scene="guard-desk" title={t("desk")} line={`${held.length} ${t("itemsHeld")}, ${handedOver} ${t("itemsHandedOver")}`} action={<><LanguageToggle />{addButton}</>} />
      <ItemFilters filters={filters} onChange={onFilters} locations={locations} placeholder={t("searchDesk")} />
      <div className="desk-add-phone">{addButton}</div>

      {loading && items.length === 0 ? (
        <div className="card desk-list" aria-hidden="true">
          {[1, 2, 3, 4, 5].map((i) => <div key={i} className="desk-row"><span className="skeleton desk-photo"></span><div className="desk-row-text"><span className="skeleton skeleton-text"></span><span className="skeleton skeleton-text-sm"></span></div></div>)}
        </div>
      ) : shown.length === 0 ? (
        <div className="alerts-empty">
          <BoxIcon size={28} />
          <p>{held.length ? t("nothingMatches") : t("emptyDesk")}</p>
        </div>
      ) : (
        <ul className="card desk-list">
          {shown.map((item) => {
            const waiting = waitingFor(item.filename);
            const left = daysUntilRemoval(item, now);
            return (
              <DeskRow
                key={item.filename}
                filename={item.filename}
                title={tx(item.description) || item.category || "Unnamed item"}
                onOpen={() => onOpen(item)}
                side={waiting > 0
                  ? <button type="button" className="btn-primary" onClick={() => onReview(item)}>{t("review")}</button>
                  : <button type="button" className="soft-btn" onClick={() => onHandOver(item)}>{t("handOver")}</button>}
              >
                <p>
                  {[formatLocation(item.location) || "Campus", item.timestamp && formatDay(item.timestamp), item.category || "Others"].filter(Boolean).join(" · ")}
                  {item.contact && <span className="desk-contact"> · {t("contact")}: {item.contact}</span>}
                </p>
                {waiting > 0 && <p className="desk-note good">{waiting} {waiting === 1 ? t("claimWaiting") : t("claimsWaiting")}</p>}
                {left !== null && <p className="desk-note warn">{left > 0 ? t(left === 1 ? "removedTomorrow" : "removedIn").replace("{n}", left) : t("removedSoon")}</p>}
              </DeskRow>
            );
          })}
        </ul>
      )}
    </div>
  );
}
