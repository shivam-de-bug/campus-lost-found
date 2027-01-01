import { createPortal } from "react-dom";
import API from "../api/apiClient";
import { useBackCloses } from "../utils/back";
import { formatDay } from "../utils/deskTime";
import { formatLocation } from "../utils/formatLocation";

// "Is it this one?", before a found item that looks like a recent one is added
export default function SameItemModal({ item, onAnswer }) {
  useBackCloses(() => onAnswer("cancelled"));
  const photo = API.getSmallPhotoUrl(item.filename);
  return createPortal(
    <div className="modal-overlay">
      <div className="edit-report same-item" role="dialog" aria-modal="true" aria-label="Is it this one?">
        <div className="edit-report-top">
          <h3>Is it this one?</h3>
          <button type="button" className="details-close" onClick={() => onAnswer("cancelled")} aria-label="Close"><i className="fas fa-times"></i></button>
        </div>
        <p>Something similar was handed in lately.</p>
        {photo && <img src={photo} loading="lazy" decoding="async" alt="" />}
        <div>
          <strong>{item.description || item.category || "Unnamed item"}</strong>
          <p>{formatLocation(item.location) || "Campus"} · {formatDay(item.timestamp)}</p>
        </div>
        <div className="edit-report-buttons">
          <button type="button" className="btn-secondary" onClick={() => onAnswer("same_item")}>Yes, same item</button>
          <button type="button" className="btn-primary" onClick={() => onAnswer("different")}>No, add mine</button>
        </div>
      </div>
    </div>,
    document.body
  );
}
