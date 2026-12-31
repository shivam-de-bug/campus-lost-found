import { useState } from "react";
import API from "../api/apiClient";
import { formatLocation } from "../utils/formatLocation";

const DAY = 86400;
const REMOVED_AFTER_DAYS = 30; // the server deletes unclaimed items after this
const WARN_DAYS = 7;
const SHOWN = 5;

const days = (n) => `${n} ${n === 1 ? "day" : "days"}`;

// Unclaimed found items that have been at the desk the longest.
export default function WaitingLongest({ items, onOpen }) {
  const [now] = useState(() => Date.now() / 1000);
  const waiting = items
    .filter((i) => (i.status || "held") === "held" && i.timestamp)
    .sort((a, b) => a.timestamp - b.timestamp);

  return (
    <div className="card">
      <div className="card-body" style={{ padding: "var(--space-6)" }}>
        <div className="section-header mb-5">
          <i className="fas fa-hourglass-half text-primary"></i><h3 style={{ fontSize: "1rem" }}>Waiting longest at the desk</h3>
        </div>
        {waiting.length === 0 ? (
          <p style={{ color: "var(--text-muted)", fontSize: "0.85rem", margin: 0 }}>No unclaimed items at the desk.</p>
        ) : (
          <ul className="waiting-list">
            {waiting.slice(0, SHOWN).map((item) => {
              const waited = Math.max(0, Math.floor((now - item.timestamp) / DAY));
              const left = REMOVED_AFTER_DAYS - waited;
              return (
                <li key={item.filename}>
                  <button type="button" onClick={() => onOpen(item)}>
                    <img src={API.getImageUrl(item.filename)} alt="" onError={(e) => { e.target.src = "/placeholder.svg"; }} />
                    <span className="waiting-item">
                      <strong>{item.description || item.category || "Unnamed item"}</strong>
                      <span>{formatLocation(item.location) || "Campus"}</span>
                    </span>
                    <span className="waiting-time">
                      <strong>{waited === 0 ? "Today" : days(waited)}</strong>
                      {left <= WARN_DAYS && <span>{left > 0 ? `Removed in ${days(left)}` : "Due to be removed"}</span>}
                    </span>
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </div>
    </div>
  );
}
