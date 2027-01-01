import { createPortal } from "react-dom";
import { useBackCloses } from "../utils/back";

export default function ConfirmModal({
  title,
  message,
  confirmLabel = "Confirm",
  danger = false,
  onConfirm,
  onCancel,
}) {
  useBackCloses(onCancel);
  return createPortal(
    <div className="modal-overlay" style={{ zIndex: 1250 }} onClick={onCancel}>
      <div className="edit-report confirm" role="alertdialog" aria-modal="true" aria-label={title}
        onClick={(e) => e.stopPropagation()} onKeyDown={(e) => { if (e.key === "Escape") onCancel(); }}>
        <div className="edit-report-top">
          <h3>{title}</h3>
          <button type="button" className="details-close" onClick={onCancel} aria-label="Close"><i className="fas fa-times"></i></button>
        </div>
        {message && <p>{message}</p>}
        <div className="edit-report-buttons">
          <button type="button" className="btn-secondary" onClick={onCancel}>Cancel</button>
          <button type="button" className={danger ? "btn-danger" : "btn-primary"} onClick={onConfirm} autoFocus>{confirmLabel}</button>
        </div>
      </div>
    </div>,
    document.body
  );
}
