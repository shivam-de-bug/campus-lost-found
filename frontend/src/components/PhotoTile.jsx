import { useState } from "react";
import API from "../api/apiClient";
import { formatLocation } from "../utils/formatLocation";

const hasPhoto = (item) =>
  Boolean(item.filename) && item.filename !== "text_only" && !item.filename.startsWith("text_");

// "held" (found) and "lost" are already clear from the selected tab, so only exceptions are labelled.
const STATUS_LABELS = { claimed: "Claimed", resolved: "Resolved", disputed: "Disputed" };

export default function PhotoTile({ item, blurred = false, isOwn = false, onOpen }) {
  const [failed, setFailed] = useState(false);
  const src = item.image_url || (hasPhoto(item) ? API.getImageUrl(item.filename) : null);
  const title = item.description || "Unnamed item";
  const date = item.timestamp
    ? new Date(item.timestamp * 1000).toLocaleDateString(undefined, { day: "numeric", month: "short" })
    : "";
  const status = STATUS_LABELS[item.status];
  const flag = [status, isOwn && "Your report"].filter(Boolean).join(" · ");

  return (
    <button type="button" className="photo-tile" onClick={() => onOpen(item)}>
      <span className="photo-frame">
        {src && !failed ? (
          <img
            src={src}
            alt=""
            loading="lazy"
            className={blurred ? "is-blurred" : undefined}
            onError={() => setFailed(true)}
          />
        ) : (
          <i className="fas fa-image" aria-hidden="true"></i>
        )}
      </span>
      <span className="photo-title" title={title}>{title}</span>
      <span className="photo-meta">
        {[formatLocation(item.location) || "Campus", date].filter(Boolean).join(" · ")}
      </span>
      {flag && <span className={`photo-flag ${item.status === "disputed" ? "disputed" : ""}`}>{flag}</span>}
    </button>
  );
}

export function PhotoGridSkeleton({ count = 8 }) {
  return (
    <div className="photo-grid" aria-busy="true" aria-label="Loading items">
      {Array.from({ length: count }).map((_, i) => (
        <div key={i}>
          <div className="skeleton" style={{ aspectRatio: "1", borderRadius: 10 }}></div>
          <div className="skeleton" style={{ height: 14, width: "65%", marginTop: 13, borderRadius: 4 }}></div>
          <div className="skeleton" style={{ height: 11, width: "50%", marginTop: 9, borderRadius: 4 }}></div>
        </div>
      ))}
    </div>
  );
}
