import { useState } from "react";
import { createPortal } from "react-dom";
import API from "../api/apiClient";
import { useBackCloses } from "../utils/back";
import { formatLocation } from "../utils/formatLocation";
import { notHandedIn, stateOf } from "../utils/handIn";
import { extraPhotos, formatDay, formatMoment, titleOf, useDetailsFocus } from "../utils/itemDetails";
import { closeSmoothly } from "../utils/motion";
import { readSaved, writeSaved } from "../utils/savedItems";
import shareItem from "../utils/shareItem";
import EditReportModal from "./EditReportModal";
import {
  BookmarkIcon, BoxIcon, CalendarCheckIcon, CalendarIcon, ClockIcon, CloseIcon, CopyIcon, GavelIcon, HandIcon, LockIcon, OutlinePhoneIcon,
  OutlinePinIcon, PencilIcon, SearchIcon, ShareIcon, ShieldCheckIcon, SwapIcon, TagIcon, TrashIcon, UndoIcon, UserCheckIcon, UserIcon, ZoomInIcon,
} from "./Icons";
import ImageLightbox from "./ImageLightbox";
import ItemHistory from "./ItemHistory";
import KeptAt from "./KeptAt";
import { useToast } from "./ToastContext";
import OnMap from "./OnMap";
import { placeName } from "../utils/places";
import { visitedOf } from "../utils/yourItems";

const STATUS = {
  held: ["At the Desk", ShieldCheckIcon], ready: ["Ready to Collect", CalendarCheckIcon], claimed: ["Handed Over", SwapIcon],
  coming: ["Not Handed In", HandIcon], disputed: ["Disputed", GavelIcon], lost: ["Lost", SearchIcon], resolved: ["Resolved", ShieldCheckIcon],
};
const GIVE = { held: "Hand Over", ready: "Give Item", disputed: "Resolve Dispute" };

// Everything about one item, for guards and admins. Only the actions that are passed in are offered.
export default function StaffItemDetails({ item, onClose, onReceived, onHandOver, onUndo, onPutBack, onDelete, onEdited, keptPlaces, onKeptAt }) {
  const toast = useToast();
  const closeRef = useDetailsFocus(onClose);
  useBackCloses(onClose);
  const email = API.getCurrentUser()?.email;
  const [shown, setShown] = useState(0);
  const [enlarged, setEnlarged] = useState(false);
  const [editing, setEditing] = useState(false);
  const [now] = useState(() => Date.now() / 1000);
  const [saved, setSaved] = useState(() => readSaved(email).includes(item.filename));

  const status = item.status || "held";
  const [statusLabel, StatusIcon] = STATUS[stateOf(item)] || STATUS.held;
  const coming = notHandedIn(item);
  const description = item.description || item.category || "Unnamed item";
  const title = titleOf(item, description);
  const photos = [item.filename, ...extraPhotos(item)].filter((f) => f && API.getPhotoUrl(f));

  const share = async () => {
    try {
      if (await shareItem(item) === "copied") toast.success("Link copied. Paste it anywhere.");
    } catch (err) {
      toast.failed("Could not share the item", err);
    }
  };
  const copy = async (text) => {
    try {
      await navigator.clipboard.writeText(text);
      toast.success("Copied");
    } catch {
      toast.error("Could not copy it");
    }
  };
  const toggleSaved = () => {
    const others = readSaved(email).filter((f) => f !== item.filename);
    try {
      writeSaved(email, saved ? others : [...others, item.filename]);
      setSaved(!saved);
    } catch { toast.error("Could not save the item in this browser"); }
  };
  const then = (action) => () => { action(item); onClose(); };

  // [icon, label, value, look of the value, text to copy]
  const facts = [
    [OutlinePinIcon, "Location", formatLocation(item.location) || "Campus", "good"],
    [CalendarIcon, "Reported", item.timestamp ? formatMoment(item.timestamp) : "Recently"],
    visitedOf(item).length > 0 && [OutlinePinIcon, "Also went to", visitedOf(item).map(placeName).join(", ")],
    item.time_window && [ClockIcon, "Time window", item.time_window],
    status === "claimed" && item.claimed_at && [HandIcon, "Handed over on", formatDay(item.claimed_at), "good"],
    status === "claimed" && item.erase_at && [CalendarCheckIcon, "Will be removed on", formatDay(item.erase_at), "warn"],
    [UserIcon, "Reported by", item.reported_by || "Anonymous", "", item.reported_by],
    [OutlinePhoneIcon, "Contact", item.contact || "Not provided", "", item.contact],
    item.claimed_by_name && [UserCheckIcon, status === "ready" ? "Kept for" : "Claimed by", <>{item.claimed_by_name}{item.claimed_by && <small>{item.claimed_by}</small>}</>, "", item.claimed_by || item.claimed_by_name],
    item.hidden_detail && [LockIcon, "Private detail", item.hidden_detail],
  ].filter(Boolean);

  return createPortal(
    <div className="details-overlay staff-details" onClick={onClose}>
      <div className="staff-details-panel" role="dialog" aria-modal="true" aria-label="Item details" onClick={(e) => e.stopPropagation()}>
        <header>
          <svg viewBox="0 0 400 60" preserveAspectRatio="none" aria-hidden="true"><path d="M0 0h400v4c-52 4-82 16-124 31-58 22-92 21-142 17C86 48 44 50 0 54Z" /></svg>
          <span><BoxIcon size={22} /></span>
          <h2>Item Details</h2>
          {["lost", "held"].includes(status) && <button type="button" onClick={share} aria-label="Share"><ShareIcon size={18} /></button>}
          <button ref={closeRef} type="button" onClick={onClose} aria-label="Close"><CloseIcon size={20} /></button>
        </header>

        <div className="staff-details-main">
          <section className={`staff-details-item ${photos.length ? "" : "no-photo"}`}>
            {photos.length > 0 && (
              <div className="staff-details-photos">
                <button type="button" className="staff-details-photo" onClick={() => setEnlarged(true)} aria-label="Enlarge the photo">
                  <img key={shown} src={API.getImageUrl(photos[shown])} alt={title} onError={(e) => { e.target.onerror = null; e.target.src = "/placeholder.svg"; }} />
                  <span>{shown + 1}/{photos.length}</span>
                  <i><ZoomInIcon size={18} /></i>
                </button>
                {photos.length > 1 && (
                  <div className="details-thumbs">
                    {photos.map((name, i) => (
                      <button key={name} type="button" className={i === shown ? "active" : ""} aria-label={`Show photo ${i + 1}`} onClick={() => setShown(i)}><img src={API.getImageUrl(name)} alt="" /></button>
                    ))}
                  </div>
                )}
              </div>
            )}
            <div className="staff-details-name">
              <div>
                <h3 className={title.length > 30 ? "is-long" : undefined}>{title}</h3>
                <button type="button" onClick={toggleSaved} aria-pressed={saved} aria-label={saved ? "Remove from saved" : "Save item"}><BookmarkIcon filled={saved} size={19} /></button>
              </div>
              <p className={`staff-details-status ${status}`}><StatusIcon size={17} />{statusLabel}</p>
              <p className="staff-details-category"><TagIcon size={18} />Category<b>{item.category || "Others"}</b></p>
            </div>
          </section>

          <section>
            {title !== description && <p className="details-text">{description}</p>}
            <dl className="staff-details-facts">
              {facts.map(([Icon, label, value, look, toCopy]) => (
                <div key={label}>
                  <dt><Icon size={19} />{label}</dt>
                  <dd><span className={look || undefined}>{value}</span></dd>
                  {toCopy && <button type="button" onClick={() => copy(toCopy)} aria-label={`Copy: ${label}`}><CopyIcon size={17} /></button>}
                </div>
              ))}
            </dl>
            <OnMap item={item} />
            {keptPlaces && !coming && !["lost", "claimed", "resolved"].includes(status) && (
              <KeptAt key={item.kept_at || ""} value={item.kept_at} places={keptPlaces} onSave={(place) => onKeptAt(item, place)} />
            )}
            <ItemHistory key={JSON.stringify([item.filename, status, coming, item.kept_at, item.description, item.location, item.category, item.contact, item.time_window])} filename={item.filename} />
            <div className="staff-details-actions">
              <button type="button" className="soft-btn" onClick={() => setEditing(true)}><PencilIcon size={18} />Edit Details</button>
              {onUndo && item.undo_until > now && <button type="button" className="soft-btn" onClick={then(onUndo)}><UndoIcon size={18} />Undo Handover</button>}
              {onPutBack && status === "ready" && <button type="button" className="soft-btn" onClick={then(onPutBack)}><UndoIcon size={18} />{coming ? "Cancel Approval" : "Put Back"}</button>}
              {coming && <button type="button" className="btn-primary" onClick={() => onReceived(item)}><BoxIcon size={19} />Mark Received</button>}
              {!coming && onHandOver && GIVE[status] && <button type="button" className="btn-primary" onClick={then(onHandOver)}><HandIcon size={19} />{GIVE[status]}</button>}
              {onDelete && <button type="button" className="is-danger" onClick={then(onDelete)}><TrashIcon size={18} />Delete</button>}
            </div>
          </section>
        </div>
        <div className="staff-details-art"><img src="/banners/campus-iiitd.webp" alt="" /></div>
      </div>

      {enlarged && <ImageLightbox src={API.getImageUrl(photos[shown])} alt={title} onClose={() => setEnlarged(false)} />}
      {editing && (
        <EditReportModal staff item={item} onClose={() => closeSmoothly(".modal-overlay", () => setEditing(false))}
          onSaved={(changes) => { setEditing(false); onEdited(item, changes); }} />
      )}
    </div>,
    document.body
  );
}
