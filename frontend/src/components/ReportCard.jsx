import { fadeInPhoto } from "../utils/motion";
import { useState } from "react";
import API from "../api/apiClient";
import { formatLocation } from "../utils/formatLocation";
import { reportStatus } from "../utils/reportStatus";
import { notHandedIn } from "../utils/handIn";
import { CalendarIcon, PencilIcon, PinIcon, ShareIcon, TrashIcon } from "./Icons";

// The three steps of a report, and how many of them are finished.
const progress = (status) => {
  if (status === "lost") return { steps: ["Submitted", "Searching", "Closed"], done: 1 };
  if (status === "resolved") return { steps: ["Submitted", "Searching", "Closed"], done: 3 };
  if (status === "ready") return { steps: ["Submitted", "Owner found", "Handed over"], done: 1 };
  if (status === "claimed") return { steps: ["Submitted", "At security", "Handed over"], done: 3 };
  return { steps: ["Submitted", status === "disputed" ? "In dispute" : "Waiting for owner", "Handed over"], done: 1 };
};

// One of the user's own reports. `large` is the open one beside the list on laptops.
export default function ReportCard({ item, large = false, onOpen, onEdit, onRemove, onDispute, onStillMissing, onShare }) {
  const [photoFailed, setPhotoFailed] = useState(false);
  const photo = API.getSmallPhotoUrl(item.filename);
  const status = reportStatus(item);
  const { steps, done } = notHandedIn(item) ? { steps: ["Submitted", "Take to the desk", "Handed over"], done: 1 } : progress(item.status);
  const editable = !item.status || item.status === "held" || item.status === "lost";

  return (
    <article className={`card report-card ${large ? "is-large" : ""}`}>
      <button type="button" className="report-main" onClick={() => onOpen(item)}>
        <span className="report-photo">
          {photo && !photoFailed
            ? <img src={photo} loading="lazy" decoding="async" alt="" onLoad={fadeInPhoto} onError={() => setPhotoFailed(true)} />
            : <i className="fas fa-box-open"></i>}
        </span>
        <span className="report-info">
          <strong>{item.description || item.category || "Reported item"}</strong>
          <span><PinIcon size={13} />{formatLocation(item.location) || "Campus"}</span>
          <span><CalendarIcon size={13} />{item.timestamp ? new Date(item.timestamp * 1000).toLocaleDateString("en-GB") : "Recently"}</span>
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
            <span>{step}</span>
          </li>
        ))}
      </ol>
      {large && <p className="report-next"><strong>What happens next</strong>{status.next}</p>}

      {item.status === "lost" && item.asked_at && (
        <div className="report-ask">
          <p>Still missing?</p>
          <button type="button" className="soft-btn" onClick={() => onStillMissing(item, true)}>Yes</button>
          <button type="button" className="line-btn" onClick={() => onStillMissing(item, false)}>I found it</button>
        </div>
      )}

      {item.status !== "ready" && <div className="report-actions">
        {item.status === "claimed" ? (
          <button type="button" className="danger" onClick={() => onDispute(item.filename)}>
            <i className="fas fa-triangle-exclamation"></i>Dispute claim
          </button>
        ) : (
          <>
            {editable && <button type="button" onClick={() => onEdit(item)}><PencilIcon size={15} />Edit</button>}
            {item.status === "lost" && onShare && <button type="button" onClick={() => onShare(item)}><ShareIcon size={15} />Share</button>}
            <button type="button" className="danger" onClick={() => onRemove(item.filename)}><TrashIcon />Remove</button>
          </>
        )}
      </div>}
    </article>
  );
}
