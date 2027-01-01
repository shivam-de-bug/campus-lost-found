import { useState } from "react";
import { createPortal } from "react-dom";
import API from "../api/apiClient";
import { useToast } from "./ToastContext";
import { useBackCloses } from "../utils/back";

// A note from the owner of a collected item to the student who found it
export default function ThankFinderModal({ item, onClose, onSent }) {
  const toast = useToast();
  useBackCloses(onClose);
  const [note, setNote] = useState("");
  const [sending, setSending] = useState(false);

  const send = async (e) => {
    e.preventDefault();
    setSending(true);
    try {
      await API.thankFinder(item.filename, note.trim());
      toast.success("Thanks sent to the finder");
      onSent();
    } catch (err) {
      toast.failed("Could not send your thanks", err);
      setSending(false);
    }
  };

  return createPortal(
    <div className="modal-overlay" onClick={onClose}>
      <form className="edit-report" role="dialog" aria-modal="true" aria-label="Thank the finder" onSubmit={send}
        onClick={(e) => e.stopPropagation()} onKeyDown={(e) => { if (e.key === "Escape") onClose(); }}>
        <div className="edit-report-top">
          <h3>Thank the finder</h3>
          <button type="button" className="details-close" onClick={onClose} aria-label="Close"><i className="fas fa-times"></i></button>
        </div>
        <label>Your note (optional)
          <textarea value={note} rows={3} maxLength={300} placeholder="E.g., Thank you, you saved my week!" autoFocus onChange={(e) => setNote(e.target.value)} />
        </label>
        <p>They don't see your name.</p>
        <div className="edit-report-buttons">
          <button type="button" className="btn-secondary" onClick={onClose}>Cancel</button>
          <button type="submit" className="btn-primary" disabled={sending}>{sending ? "Sending..." : "Send thanks"}</button>
        </div>
      </form>
    </div>,
    document.body
  );
}
