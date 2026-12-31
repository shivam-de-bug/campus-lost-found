import { useState } from "react";
import API from "../api/apiClient";
import { daysUntilRemoval, daysWaiting } from "../utils/deskTime";
import { formatLocation } from "../utils/formatLocation";

const SHOWN = 5;

const days = (n) => `${n} ${n === 1 ? "day" : "days"}`;

// Unclaimed found items that have been at the desk the longest.
export default function WaitingLongest({ items, onOpen }) {
  const [now] = useState(() => Date.now() / 1000);
  const waiting = items
    .filter((i) => (i.status || "held") === "held" && i.timestamp)
    .sort((a, b) => a.timestamp - b.timestamp);

  return (
    <section className="card panel">
      <div className="panel-head"><h3>Waiting longest at the desk</h3></div>
        {waiting.length === 0 ? (
          <p className="panel-empty">No unclaimed items at the desk.</p>
        ) : (
          <ul className="waiting-list">
            {waiting.slice(0, SHOWN).map((item) => {
              const waited = daysWaiting(item, now);
              const left = daysUntilRemoval(item, now);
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
                      {left !== null && <span>{left > 0 ? `Will be removed in ${days(left)}` : "Due to be removed"}</span>}
                    </span>
                  </button>
                </li>
              );
            })}
          </ul>
        )}
    </section>
  );
}
