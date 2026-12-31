import { createPortal } from "react-dom";

export default function ConfirmModal({
  title,
  message,
  confirmLabel = "Confirm",
  danger = false,
  onConfirm,
  onCancel,
}) {
  return createPortal(
    <div className="modal-overlay" style={{ zIndex: 1250 }} onClick={onCancel}>
      <div className="modal-card" style={{ maxWidth: 420 }} onClick={(e) => e.stopPropagation()} role="alertdialog" aria-modal="true">
        <div className="modal-header">
          <div>
            <h3>{title}</h3>
            {message && <p>{message}</p>}
          </div>
          <button type="button" className="modal-close" onClick={onCancel} aria-label="Close">
            <i className="fas fa-times"></i>
          </button>
        </div>
        <div className="modal-body">
          <div className="flex gap-2 pt-2">
            <button type="button" onClick={onCancel} className="btn-secondary" style={{ flex: 1 }}>
              Cancel
            </button>
            <button
              type="button"
              onClick={onConfirm}
              className={danger ? "btn-danger" : "btn-primary"}
              style={{ flex: 1 }}
              autoFocus
            >
              {confirmLabel}
            </button>
          </div>
        </div>
      </div>
    </div>,
    document.body
  );
}
