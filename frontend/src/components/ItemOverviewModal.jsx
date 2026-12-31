import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import API from "../api/apiClient";
import { formatLocation } from "../utils/formatLocation";

const formatDay = (seconds) =>
  new Date(seconds * 1000).toLocaleDateString(undefined, { day: "2-digit", month: "short", year: "numeric" });

export default function ItemOverviewModal({
  item,
  onClose,
  role = "student", // "student" | "guard" | "admin"
  currentUserEmail = "",
  onClaimClick,
  onFoundThisClick,
  onRemoveReport,
  onRaiseDispute,
  onGuardHandover,
  onAdminMarkClaimed,
  onAdminFlagDisputed,
  onAdminDelete,
}) {
  const [activeImage, setActiveImage] = useState(0);
  const closeRef = useRef(null);
  const onCloseRef = useRef(onClose);
  useEffect(() => { onCloseRef.current = onClose; });

  // Move focus into the panel, close on Escape, and give focus back to the tile afterwards.
  useEffect(() => {
    const opener = document.activeElement;
    closeRef.current?.focus();
    const onKey = (e) => {
      if (e.key === "Escape" && !document.querySelector('[role="alertdialog"]')) onCloseRef.current();
    };
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("keydown", onKey);
      opener?.focus?.();
    };
  }, []);

  if (!item) return null;

  const isAdminOrGuard = role === "admin" || role === "guard";
  const isOwner = Boolean(currentUserEmail && item.reported_by === currentUserEmail);
  const canViewImages = isAdminOrGuard || item.status === "lost" || isOwner;

  const statusRaw = (item.status || "held").toLowerCase();
  const statusLabel =
    { claimed: "Handed over", resolved: "Resolved", lost: "Lost", disputed: "Disputed" }[statusRaw] || "Held at security";

  const shortRef = (item.filename || item.id || "ITEM")
    .replace(/\.[^.]+$/, "")
    .slice(0, 16)
    .toUpperCase();

  const formattedDate = item.timestamp
    ? new Date(item.timestamp * 1000).toLocaleString(undefined, {
        day: "2-digit",
        month: "short",
        year: "numeric",
        hour: "2-digit",
        minute: "2-digit",
      })
    : "Recently";

  const description = item.description || "No description provided.";
  // Short descriptions already serve as the title, so they are not repeated below it.
  const title = item.item_name || (description.length > 80 ? `${description.slice(0, 80).trim()}...` : description);

  const allImages = [
    ...(item.filename ? [item.filename] : []),
    ...(Array.isArray(item.extra_filenames) ? item.extra_filenames : []),
  ].filter((f) => API.getPhotoUrl(f));

  const facts = [
    ["Location", formatLocation(item.location) || "Campus"],
    ["Reported", formattedDate],
    ["Category", item.category || "Others"],
    item.time_window && ["Time window", item.time_window],
    item.status === "claimed" && item.claimed_at && ["Handed over on", formatDay(item.claimed_at)],
    item.status === "claimed" && item.erase_at && ["Removed on", formatDay(item.erase_at)],
    isAdminOrGuard && ["Reported by", item.reported_by || "anonymous"],
    isAdminOrGuard && ["Contact", item.contact || "Not provided"],
    (isAdminOrGuard || isOwner) && item.claimed_by_name && ["Claimed by", `${item.claimed_by_name} (${item.claimed_by || "N/A"})`],
    (isAdminOrGuard || isOwner) && item.hidden_detail && ["Private detail", item.hidden_detail],
    (isAdminOrGuard || isOwner) && ["Reference", shortRef],
  ].filter(Boolean);

  return createPortal(
    <div className="details-overlay" onClick={onClose}>
      <div className="details-panel" role="dialog" aria-modal="true" aria-label="Item details" onClick={(e) => e.stopPropagation()}>
        <div className="details-top">
          <span>Item details</span>
          <button ref={closeRef} type="button" className="details-close" onClick={onClose} aria-label="Close">
            <i className="fas fa-times"></i>
          </button>
        </div>

        <div className="details-body">
          {allImages.length > 0 && (
            <>
              <div className="photo-frame">
                <img
                  key={activeImage}
                  src={API.getImageUrl(allImages[canViewImages ? activeImage : 0])}
                  alt={canViewImages ? title : "Blurred photo of the item"}
                  className={canViewImages || API.isBlurredCopy(API.getPhotoUrl(allImages[0])) ? undefined : "is-blurred"}
                  onError={(e) => { e.target.style.display = "none"; }}
                />
              </div>
              {!canViewImages && (
                <p className="details-caption">The photo stays blurred. To claim this item, you answer questions about it.</p>
              )}
              {canViewImages && allImages.length > 1 && (
                <div className="details-thumbs">
                  {allImages.map((fname, idx) => (
                    <button
                      key={fname}
                      type="button"
                      className={idx === activeImage ? "active" : ""}
                      aria-label={`Show photo ${idx + 1}`}
                      onClick={() => setActiveImage(idx)}
                    >
                      <img src={API.getImageUrl(fname)} alt="" />
                    </button>
                  ))}
                </div>
              )}
            </>
          )}

          <h2 className="details-title">{title}</h2>
          <p className={`details-status ${statusRaw}`}>{statusLabel}</p>
          {title !== description && <p className="details-text">{description}</p>}

          <dl className="details-facts">
            {facts.map(([label, value]) => (
              <div key={label}>
                <dt>{label}</dt>
                <dd>{value}</dd>
              </div>
            ))}
          </dl>
        </div>

        {/* Actions */}
        <div className="details-actions">
          {role === "student" && (
            <>
              {item.status === "lost" && !isOwner && onFoundThisClick && (
                <button
                  type="button"
                  onClick={() => {
                    onFoundThisClick(item);
                    onClose();
                  }}
                  className="flat-btn primary"
                >
                  I found this
                </button>
              )}
              {item.status !== "lost" && !(item.status === "claimed" && item.claimed_by_me) && !isOwner && onClaimClick && (
                <button
                  type="button"
                  onClick={() => {
                    onClaimClick(item);
                    onClose();
                  }}
                  className="flat-btn primary"
                >
                  {item.status === "claimed" ? "Claim again" : "Claim this item"}
                </button>
              )}
              {isOwner && item.status !== "claimed" && onRemoveReport && (
                <button
                  type="button"
                  className="flat-btn danger"
                  onClick={() => onRemoveReport(item.filename)}
                >
                  Remove report
                </button>
              )}
              {item.status !== "disputed" && (item.status === "claimed" || item.status === "held" || !item.status) && onRaiseDispute && (
                <button
                  type="button"
                  className="flat-btn danger"
                  onClick={() => {
                    onRaiseDispute(item);
                    onClose();
                  }}
                >
                  Raise dispute
                </button>
              )}
              {item.status === "disputed" && (
                <button
                  type="button"
                  onClick={onClose}
                  className="flat-btn"
                >
                  Close
                </button>
              )}
            </>
          )}

          {role === "guard" && (
            <>
              {(item.status === "held" || item.status === "disputed" || !item.status) && onGuardHandover ? (
                <button
                  type="button"
                  onClick={() => {
                    onGuardHandover(item);
                    onClose();
                  }}
                  className="flat-btn primary"
                >
                  {item.status === "disputed" ? "Resolve dispute" : "Process claim"}
                </button>
              ) : (
                <button
                  type="button"
                  onClick={onClose}
                  className="flat-btn"
                >
                  Close
                </button>
              )}
            </>
          )}

          {role === "admin" && (
            <>
              {item.status !== "claimed" && onAdminMarkClaimed && (
                <button
                  type="button"
                  className="flat-btn"
                  onClick={() => {
                    onAdminMarkClaimed(item);
                    onClose();
                  }}
                >
                  Mark claimed
                </button>
              )}
              {(item.status === "held" || !item.status) && onAdminFlagDisputed && (
                <button
                  type="button"
                  className="flat-btn"
                  onClick={() => {
                    onAdminFlagDisputed(item);
                    onClose();
                  }}
                >
                  Flag dispute
                </button>
              )}
              {onAdminDelete && (
                <button
                  type="button"
                  className="flat-btn danger"
                  onClick={() => {
                    onAdminDelete(item);
                    onClose();
                  }}
                >
                  Delete
                </button>
              )}
            </>
          )}
        </div>
      </div>
    </div>,
    document.body
  );
}
