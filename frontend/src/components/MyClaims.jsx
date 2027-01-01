import { useState } from "react";
import API from "../api/apiClient";
import { formatLocation } from "../utils/formatLocation";
import { itemName } from "../utils/claimStatus";
import { fadeInPhoto } from "../utils/motion";
import PickupCode from "./PickupCode";
import { CalendarIcon, PinIcon, ShieldCheckIcon } from "./Icons";

function ClaimCard({ claim, item, state, items, onOpen, onContinue }) {
  const [photoFailed, setPhotoFailed] = useState(false);
  const photo = item && API.getSmallPhotoUrl(item.filename);
  return (
    <article className="card report-card claim-card">
      <button type="button" className="report-main" disabled={!item} onClick={() => onOpen(item)}>
        <span className="report-photo">
          {photo && !photoFailed
            ? <img src={photo} loading="lazy" decoding="async" alt="" onLoad={fadeInPhoto} onError={() => setPhotoFailed(true)} />
            : <i className="fas fa-box-open"></i>}
        </span>
        <span className="report-info">
          <strong>{itemName(items, claim.item_filename)}</strong>
          {item && <span><PinIcon size={13} />{formatLocation(item.location) || "Campus"}</span>}
          <span><CalendarIcon size={13} />Claimed {new Date(claim.created_at * 1000).toLocaleDateString("en-GB")}</span>
        </span>
        <span className={`report-status ${state.tone}`}>{state.label}</span>
      </button>
      {item?.pickup ? <PickupCode compact pickup={item.pickup} /> : <p className="report-next">{state.next}</p>}
      {state.action && <button type="button" className="btn-primary" onClick={() => onContinue(item)}>{state.action}</button>}
    </article>
  );
}

// The items this student has claimed, and where each claim stands. `rows` is null while loading.
export default function MyClaims({ rows, failed, items, onOpen, onContinue, onBrowse, onRetry }) {
  if (failed && !rows) {
    return (
      <div className="alerts-empty">
        <ShieldCheckIcon size={28} />
        <p>Could not load your claims</p>
        <button type="button" className="btn-primary" onClick={onRetry}>Try again</button>
      </div>
    );
  }
  if (!rows) {
    return (
      <div className="report-grid" role="status" aria-label="Loading your claims">
        {[1, 2].map((i) => (
          <div key={i} className="card report-card claim-card" aria-hidden="true">
            <div className="report-main">
              <span className="report-photo skeleton"></span>
              <span className="report-info"><span className="skeleton skeleton-text" style={{ width: "70%" }}></span><span className="skeleton skeleton-text-sm" style={{ width: "50%" }}></span></span>
            </div>
            <div className="skeleton" style={{ height: 44, borderRadius: 12 }}></div>
          </div>
        ))}
      </div>
    );
  }
  if (rows.length === 0) {
    return (
      <div className="alerts-empty">
        <ShieldCheckIcon size={28} />
        <p>You haven&apos;t claimed anything yet</p>
        <button type="button" className="btn-primary" onClick={onBrowse}>Browse items</button>
      </div>
    );
  }
  return (
    <div className="report-grid">
      {rows.map((row) => <ClaimCard key={row.claim.id} {...row} items={items} onOpen={onOpen} onContinue={onContinue} />)}
    </div>
  );
}
