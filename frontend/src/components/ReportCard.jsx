import { useState } from "react";
import API from "../api/apiClient";
import { formatLocation } from "../utils/formatLocation";

const STATUS = {
  claimed: { label: "Handed over", tone: "done" },
  resolved: { label: "Closed", tone: "done" },
  disputed: { label: "Disputed", tone: "alert" },
  lost: { label: "Lost", tone: "open" },
};
const HELD = { label: "Held at security", tone: "open" };

// The three steps of a report, and how many of them are finished.
const progress = (status) => {
  if (status === "lost") return { steps: ["Submitted", "Searching", "Closed"], done: 1 };
  if (status === "resolved") return { steps: ["Submitted", "Searching", "Closed"], done: 3 };
  if (status === "claimed") return { steps: ["Submitted", "At security", "Handed over"], done: 3 };
  return { steps: ["Submitted", status === "disputed" ? "In dispute" : "Waiting for owner", "Handed over"], done: 1 };
};

// One of the user's own reports, on phones and laptops alike.
export default function ReportCard({ item, onOpen, onRemove, onDispute }) {
  const [photoFailed, setPhotoFailed] = useState(false);
  const photo = API.getPhotoUrl(item.filename);
  const status = STATUS[item.status] || HELD;
  const { steps, done } = progress(item.status);
  const action = item.status === "claimed"
    ? { label: "Dispute claim", icon: "fa-triangle-exclamation", run: onDispute }
    : { label: "Remove report", icon: "fa-trash-can", run: onRemove };

  return (
    <article className="card report-card">
      <button type="button" className="report-main" onClick={() => onOpen(item)}>
        <span className="report-photo">
          {photo && !photoFailed
            ? <img src={photo} alt="" onError={() => setPhotoFailed(true)} />
            : <i className="fas fa-box-open"></i>}
        </span>
        <span className="report-info">
          <strong>{item.description || item.category || "Reported item"}</strong>
          <span><i className="fas fa-location-dot"></i>{formatLocation(item.location) || "Campus"}</span>
          <span><i className="far fa-calendar"></i>{item.timestamp ? new Date(item.timestamp * 1000).toLocaleDateString() : "Recently"}</span>
        </span>
        <span className={`report-status ${status.tone}`}>{status.label}</span>
      </button>

      <ol className="report-steps">
        {steps.map((step, i) => (
          <li
            key={step}
            className={i < done ? "done" : i === done ? `current ${status.tone}` : undefined}
            aria-current={i === done ? "step" : undefined}
          >
            {step}
          </li>
        ))}
      </ol>

      <button type="button" className="report-action" onClick={() => action.run(item.filename)}>
        <i className={`fas ${action.icon}`}></i>{action.label}
      </button>
    </article>
  );
}
