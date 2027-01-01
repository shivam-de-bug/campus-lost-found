import { useState } from "react";
import { createPortal } from "react-dom";
import API from "../api/apiClient";
import { useBackCloses } from "../utils/back";
import PickupCode from "./PickupCode";
import { comingForMe, notHandedIn } from "../utils/handIn";
import { ShareIcon } from "./Icons";
import { useToast } from "./ToastContext";
import shareItem from "../utils/shareItem";
import { extraPhotos, formatDay, formatMoment, titleOf, useDetailsFocus } from "../utils/itemDetails";
import { MAIN_DESK, placeName } from "../utils/places";
import { visitedOf } from "../utils/yourItems";
import { formatLocation } from "../utils/formatLocation";
import OnMap from "./OnMap";

// Everything about one item, for students. Guards and admins have StaffItemDetails.
export default function ItemOverviewModal({
  item,
  onClose,
  currentUserEmail = "",
  onClaimClick,
  onFoundThisClick,
  onRemoveReport,
  onRaiseDispute,
  onChat,
  onThank,
  onShareLost, // for the person's own lost report: as a picture
  journey, // for the owner of an approved item
}) {
  const [activeImage, setActiveImage] = useState(0);
  const toast = useToast();
  const share = async () => {
    try {
      if (await shareItem(item) === "copied") toast.success("Link copied. Paste it anywhere.");
    } catch (err) {
      toast.failed("Could not share the item", err);
    }
  };
  useBackCloses(onClose);
  const closeRef = useDetailsFocus(onClose);

  if (!item) return null;

  const isOwner = Boolean(currentUserEmail) && (item.reported_by || "").trim().toLowerCase() === currentUserEmail.trim().toLowerCase();
  const shareIt = isOwner && item.status === "lost" && onShareLost ? () => onShareLost(item) : share;
  const canViewImages = item.status === "lost" || isOwner;

  const statusRaw = (item.status || "held").toLowerCase();
  const statusLabel =
    comingForMe(item) ? "Approved, not at the desk yet" : notHandedIn(item) && statusRaw === "held" ? "Not at the desk yet" : { claimed: "Handed over", resolved: "Resolved", lost: "Lost", disputed: "Disputed", ready: item.pickup ? "Ready to collect" : "Being collected" }[statusRaw] || "Held at security";

  const description = item.description || "No description provided.";
  const title = titleOf(item, description);

  const allImages = [item.filename, ...extraPhotos(item)].filter((f) => f && API.getPhotoUrl(f));

  const facts = [
    ["Location", formatLocation(item.location) || "Campus"],
    visitedOf(item).length > 0 && ["Also went to", visitedOf(item).map(placeName).join(", ")],
    ["Reported", item.timestamp ? formatMoment(item.timestamp) : "Recently"],
    ["Category", item.category || "Others"],
    item.time_window && ["Time window", item.time_window],
    item.status === "claimed" && item.claimed_at && ["Handed over on", formatDay(item.claimed_at)],
    item.status === "claimed" && item.erase_at && ["Will be removed on", formatDay(item.erase_at)],
    isOwner && item.claimed_by_name && [item.status === "ready" ? "Kept for" : "Claimed by", `${item.claimed_by_name} (${item.claimed_by || "N/A"})`],
    isOwner && item.hidden_detail && ["Private detail", item.hidden_detail],
  ].filter(Boolean);

  return createPortal(
    <div className="details-overlay" onClick={onClose}>
      <div className="details-panel" role="dialog" aria-modal="true" aria-label="Item details" onClick={(e) => e.stopPropagation()}>
        <div className="details-top">
          <span>Item details</span>
          {["lost", "held"].includes(statusRaw) && <button type="button" className="details-share" onClick={shareIt}><ShareIcon size={17} />Share</button>}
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
              {!canViewImages && !item.claimed_by_me && (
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

          {item.pickup && <PickupCode pickup={item.pickup} filename={item.filename} onChat={onChat} />}

          {comingForMe(item) && <p className="details-text">Its finder hasn&apos;t handed it in yet. We&apos;ll tell you when you can collect it.</p>}
          {isOwner && notHandedIn(item) && <p className="details-text">Please take it to the {MAIN_DESK}, so its owner can collect it.</p>}

          <dl className="details-facts">
            {facts.map(([label, value]) => (
              <div key={label}>
                <dt>{label}</dt>
                <dd>{value}</dd>
              </div>
            ))}
          </dl>
          <OnMap item={item} journey={journey} />
        </div>

        {/* Actions */}
        <div className="details-actions">
          {item.can_thank && onThank && (
            <button type="button" className="flat-btn primary" onClick={() => { onThank(item); onClose(); }}>Thank the finder</button>
          )}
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
          {item.status !== "lost" && item.status !== "ready" && !item.claimed_by_me && !isOwner && onClaimClick && (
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
          {isOwner && item.status !== "claimed" && item.status !== "ready" && onRemoveReport && (
            <button
              type="button"
              className="flat-btn danger"
              onClick={() => onRemoveReport(item.filename)}
            >
              Remove report
            </button>
          )}
          {item.status === "claimed" && item.claimed_by_me && !item.can_thank && <p className="item-own">You collected this</p>}
          {/* Only when it went, or is about to go, to somebody else */}
          {["claimed", "ready"].includes(item.status) && !item.claimed_by_me && onRaiseDispute && (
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
        </div>
      </div>
    </div>,
    document.body
  );
}
