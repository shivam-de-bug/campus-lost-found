import { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import API from "../api/apiClient";
import { useBackCloses } from "../utils/back";
import { closeSmoothly } from "../utils/motion";
import { lostText } from "../utils/shareItem";
import { useToast } from "./ToastContext";

// Somebody's own lost report as a picture to send to others
export default function ShareLostModal({ item, onClose }) {
  const toast = useToast();
  const [card, setCard] = useState(null), [failed, setFailed] = useState(false); // card: { file, url }
  const close = () => closeSmoothly(".share-lost", onClose);
  useBackCloses(close);
  useEffect(() => {
    let here = true, url = null;
    import("../utils/shareCard").then(({ default: draw }) => draw(item, API.getPhotoUrl(item.filename)))
      .then((file) => { if (here) { url = URL.createObjectURL(file); setCard({ file, url }); } })
      .catch(() => { if (here) setFailed(true); });
    return () => { here = false; if (url) URL.revokeObjectURL(url); };
  }, [item]);
  const { text, url } = lostText(item), canSend = card && navigator.canShare?.({ files: [card.file] });
  const send = async () => {
    try { await navigator.share({ files: [card.file], text: `${text} ${url}` }); } catch (err) { if (err.name !== "AbortError") toast.failed("Could not share the picture", err); }
  };
  const copy = async () => {
    try { await navigator.clipboard.writeText(`${text} ${url}`); toast.success("Link copied. Paste it anywhere."); } catch (err) { toast.failed("Could not copy the link", err); }
  };
  return createPortal(
    <div className="modal-overlay share-lost" onClick={close}>
      <div className="edit-report" role="dialog" aria-modal="true" aria-label="Share your lost item" onClick={(e) => e.stopPropagation()}>
        <div className="edit-report-top"><h3>Ask others to look out</h3><button type="button" className="details-close" aria-label="Close" onClick={close}><i className="fas fa-times"></i></button></div>
        <div className="share-card">{card ? <img src={card.url} alt={`A picture to share: ${text}`} /> : <p role="status">{failed ? "The picture could not be made. You can still copy the link." : "Making the picture"}</p>}</div>
        <p>Your contact is not on it. Whoever finds it answers through the site.</p>
        <div className="edit-report-buttons">
          <button type="button" className="btn-secondary" onClick={copy}>Copy link</button>
          {canSend ? <button type="button" className="btn-primary" onClick={send}>Share</button>
            : <a className="btn-primary" aria-disabled={!card} href={card?.url} download="lost-item.jpg">Save picture</a>}
        </div>
      </div>
    </div>,
    document.body,
  );
}
