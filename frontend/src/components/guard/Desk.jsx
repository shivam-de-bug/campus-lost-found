import { useState } from "react";
import DeskRow, { DeskRowsLoading } from "./DeskRow";
import ItemFilters from "./ItemFilters";
import PageBanner from "../PageBanner";
import { useLanguage } from "../LanguageContext";
import CameraView from "../CameraView";
import { BoxIcon, ClipboardCheckIcon, PlusCircleIcon, QrIcon } from "../Icons";
import { daysUntilRemoval, formatDay } from "../../utils/deskTime";
import { formatLocation } from "../../utils/formatLocation";
import { notHandedIn, stateOf } from "../../utils/handIn";
import { matchesFilters } from "../../utils/deskFilters";
import { readSaved } from "../../utils/savedItems";
import API from "../../api/apiClient";
import ItemStatus from "../admin/ItemStatus";

// Items at the security desk, with what is waiting for the guard on each, and those whose
// approved owner is coming to collect them.
export default function Desk({ items, view, onView, waitingFor, loading, filters, onFilters, locations, onAdd, onOpen, onReceived, onHandOver, onScan, onReview, summary, isNew }) {
  const { t, tx } = useLanguage();
  const [now] = useState(() => Date.now() / 1000);
  const held = items.filter((i) => stateOf(i) === "held");
  const coming = items.filter(notHandedIn).sort((a, b) => (b.status === "ready") - (a.status === "ready") || b.timestamp - a.timestamp);
  const handedOver = items.filter((i) => i.status === "claimed").length;
  const ready = items.filter((i) => stateOf(i) === "ready").sort((a, b) => a.ready_at - b.ready_at);
  const savedNames = readSaved(API.getCurrentUser()?.email);
  const saved = items.filter((i) => savedNames.includes(i.filename));
  const fresh = items.filter(isNew).sort((a, b) => b.timestamp - a.timestamp);
  const list = { held, coming, ready, saved, fresh }[view];
  const shown = list.filter((i) => matchesFilters(i, filters, [i.kept_at, i.claimed_by_name]));
  const waited = (item) => {
    const days = Math.floor((now - item.ready_at) / 86400);
    return days < 1 ? t("approvedToday") : days === 1 ? t("waitingDay") : t("waitingDays").replace("{n}", days);
  };
  const [scanning, setScanning] = useState(false);
  const addButton = <button type="button" className="btn-primary desk-add" onClick={onAdd}><PlusCircleIcon size={19} />{t("addFoundItem")}</button>;
  const scanButton = ready.length > 0 && navigator.mediaDevices?.getUserMedia && (
    <button type="button" className="soft-btn desk-add scan-btn" onClick={() => setScanning(true)}><QrIcon size={19} />{t("scanCode")}</button>
  );

  return (
    <div className="animate-slide-up">
      <PageBanner scene="guard-desk" title={t("desk")} line={`${held.length} ${t("itemsHeld")}, ${handedOver} ${t("itemsHandedOver")}`} action={<div className="desk-actions">{scanButton}{addButton}</div>} />
      {summary}
      {onView && (
        <div className="pill-row">
          {[["held", t("atDesk"), held], ...(coming.length || view === "coming" ? [["coming", t("notHandedIn"), coming]] : []), ...(fresh.length || view === "fresh" ? [["fresh", t("newItems"), fresh]] : []), ["ready", t("readyToCollect"), ready], ...(saved.length || view === "saved" ? [["saved", t("saved"), saved]] : [])].map(([id, label, inView]) => (
            <button key={id} type="button" className="pill" aria-pressed={view === id} onClick={() => onView(id)}>{label} ({inView.length})</button>
          ))}
        </div>
      )}
      <ItemFilters filters={filters} onChange={onFilters} locations={locations} placeholder={t("searchDesk")} />
      <div className="desk-add-phone">{scanButton}{addButton}</div>
      {scanning && <CameraView hint={t("scanHint")} onScan={onScan} onClose={() => setScanning(false)}><p>{t("scanTypeDesk")}</p></CameraView>}

      {loading && items.length === 0 ? <DeskRowsLoading /> : shown.length === 0 ? (
        <div className="alerts-empty">
          {view === "ready" ? <ClipboardCheckIcon size={28} /> : <BoxIcon size={28} />}
          <p>{list.length ? t("nothingMatches") : t({ ready: "noneReady", coming: "noneComing", saved: "noneSaved" }[view] || "emptyDesk")}</p>
        </div>
      ) : view === "ready" ? (
        <ul className="card desk-list">
          {shown.map((item) => (
            <DeskRow
              key={item.filename}
              filename={item.filename}
              title={tx(item.description) || item.category || "Unnamed item"}
              onOpen={() => onOpen(item)}
              side={<button type="button" className="btn-primary" onClick={() => onHandOver(item)}>{t("give")}</button>}
            >
              <p className="desk-given">{t("forPerson")} <strong>{item.claimed_by_name}</strong></p>
              <p>{item.kept_at ? `${t("keptAt")} ${item.kept_at}` : t("placeNotSet")}</p>
              <p className={`desk-note ${now - item.ready_at < 86400 * 3 ? "good" : "warn"}`}>{waited(item)}</p>
            </DeskRow>
          ))}
        </ul>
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
                side={!["held", "disputed", "ready"].includes(item.status || "held") ? <ItemStatus status={item.status} /> : notHandedIn(item)
                  ? <button type="button" className="btn-primary" onClick={() => onReceived(item)}>{t("received")}</button> : waiting > 0
                  ? <button type="button" className="btn-primary" onClick={() => onReview(item)}>{t("review")}</button>
                  : <button type="button" className="soft-btn" onClick={() => onHandOver(item)}>{t("handOver")}</button>}
              >
                <p>
                  {[formatLocation(item.location) || "Campus", item.timestamp && formatDay(item.timestamp), item.category || "Others"].filter(Boolean).join(" · ")}
                  {item.contact && <span className="desk-contact"> · {t("contact")}: {item.contact}</span>}
                </p>
                {item.kept_at && <p>{t("keptAt")} {item.kept_at}</p>}
                {notHandedIn(item) && (item.status === "ready" || view !== "coming") && <p className="desk-note warn">{item.status === "ready" ? `${t("ownerWaiting")} ${item.claimed_by_name}` : t("notHandedIn")}</p>}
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
