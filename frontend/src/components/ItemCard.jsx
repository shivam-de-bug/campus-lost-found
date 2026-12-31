import { useState } from "react";
import API from "../api/apiClient";
import { formatLocation } from "../utils/formatLocation";
import ImageLightbox from "./ImageLightbox";

const CATEGORY_ICONS = {
  Electronics: "fa-laptop",
  Bottles: "fa-bottle-water",
  "ID Cards": "fa-id-card",
  Bags: "fa-briefcase",
  Books: "fa-book",
  Accessories: "fa-glasses",
  Others: "fa-cube",
};

const CATEGORY_COLORS = {
  Electronics: { bg: "#eef2ff", color: "#4338ca", border: "#c7d2fe" },
  Bottles: { bg: "#e0f2fe", color: "#0369a1", border: "#bae6fd" },
  "ID Cards": { bg: "#fef3c7", color: "#b45309", border: "#fde68a" },
  Bags: { bg: "#f3e8ff", color: "#7e22ce", border: "#e9d5ff" },
  Books: { bg: "#ffe4e6", color: "#be123c", border: "#fecdd3" },
  Accessories: { bg: "#f1f5f9", color: "#334155", border: "#cbd5e1" },
  Others: { bg: "#f3f4f6", color: "#4b5563", border: "#e5e7eb" },
};

export default function ItemCard({ item, onClaimClick, onFoundThisClick, onDisputeClick, hideImage = false, blurPreview = false, showBadges = false }) {
  const [lightboxOpen, setLightboxOpen] = useState(false);
  const catIcon = CATEGORY_ICONS[item.category] || "fa-cube";
  const catStyle = CATEGORY_COLORS[item.category] || CATEGORY_COLORS.Others;
  const photoUrl = item.image_url || API.getPhotoUrl(item.filename);
  const [failedUrl, setFailedUrl] = useState(null);
  const imageUrl = photoUrl && photoUrl !== failedUrl ? photoUrl : null;
  const addBlur = blurPreview && !API.isBlurredCopy(imageUrl);

  // Format Date for display
  const displayDate = item.timestamp
    ? new Date(item.timestamp * 1000).toLocaleDateString()
    : item.date
    ? new Date(item.date).toLocaleDateString()
    : "Recently";

  const statusClass = item.status === "claimed" || item.status === "resolved"
    ? "badge-success"
    : item.status === "disputed"
    ? "badge-danger"
    : item.status === "lost"
    ? "badge-warning"
    : "badge-primary";

  const statusDotClass = item.status === "claimed" || item.status === "resolved"
    ? "status-dot-claimed"
    : item.status === "disputed"
    ? "status-dot-disputed"
    : item.status === "lost"
    ? "status-dot-lost"
    : "status-dot-held";

  // "Handed over" is the only status every card shows; the other badges are for My Reports.
  const handedOver = item.status === "claimed";
  const statusText = handedOver ? "Handed over" : item.status || "held";

  const parsedTags = (() => {
    if (!item.vlm_tags) return null;
    if (typeof item.vlm_tags === "object") return item.vlm_tags;
    try { return JSON.parse(item.vlm_tags); } catch { return null; }
  })();

  return (
    <>
      <div className="card animate-slide-up" style={{ display: "flex", flexDirection: "column", justifyContent: "space-between", height: "100%" }}>
        <div>
          {/* Image Display (hidden in privacy-preserving public browse, blurred in AI search) */}
          {!hideImage && (
            <div
              className="item-img-container"
              style={{ cursor: blurPreview ? "default" : "pointer" }}
              onClick={(e) => {
                if (!blurPreview && imageUrl) {
                  e.stopPropagation();
                  setLightboxOpen(true);
                }
              }}
            >
              {imageUrl ? (
                <img
                  src={imageUrl}
                  alt={blurPreview ? "Protected preview" : (item.description || "Found Item")}
                  style={blurPreview ? { pointerEvents: "none", ...(addBlur && { filter: "blur(14px)", transform: "scale(1.08)" }) } : undefined}
                  onError={() => setFailedUrl(imageUrl)}
                />
              ) : null}
              {blurPreview && imageUrl && (
                <div style={{
                  position: "absolute",
                  bottom: 8,
                  left: "50%",
                  transform: "translateX(-50%)",
                  padding: "3px 10px",
                  borderRadius: 999,
                  background: "rgba(15, 23, 42, 0.72)",
                  color: "#f8fafc",
                  fontSize: "0.65rem",
                  fontWeight: 600,
                  whiteSpace: "nowrap",
                  backdropFilter: "blur(4px)",
                  zIndex: 2,
                }}>
                  <i className="fas fa-eye-slash mr-1"></i>Protected Preview
                </div>
              )}
              {!imageUrl && (
                <div className="item-no-img">
                  <i className={`fas ${catIcon}`}></i>
                  <span>Photo not available</span>
                </div>
              )}

              {/* Category Badge */}
              {showBadges && item.category && (
                <div style={{ position: "absolute", top: "var(--space-2)", left: "var(--space-2)", zIndex: 1 }}>
                  <span className="badge badge-glass" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                    <i className={`fas ${catIcon}`} style={{ fontSize: "0.6rem" }}></i>
                    {item.category}
                  </span>
                </div>
              )}

              {/* Status Badge */}
              {(showBadges || handedOver) && <div style={{ position: "absolute", top: "var(--space-2)", right: "var(--space-2)", zIndex: 1 }}>
                <span className={`badge ${statusClass}`} style={{ display: "flex", alignItems: "center", gap: 4 }}>
                  {(item.status && item.status !== "held") && (
                    <span className={`status-dot ${statusDotClass}`} style={{ width: 6, height: 6 }}></span>
                  )}
                  {statusText}
                </span>
              </div>}
            </div>
          )}

          {/* Content */}
          <div className="card-body" style={{ padding: "12px 14px" }}>
            {hideImage && (
              <div className="flex items-center justify-between gap-2 mb-2">
                <span
                  className="badge"
                  style={{
                    fontSize: "0.65rem",
                    display: "inline-flex",
                    alignItems: "center",
                    gap: 4,
                    background: catStyle.bg,
                    color: catStyle.color,
                    border: `1px solid ${catStyle.border}`,
                  }}
                >
                  <i className={`fas ${catIcon}`} style={{ fontSize: "0.6rem" }}></i>
                  {item.category || "Others"}
                </span>
                <span className={`badge ${statusClass}`} style={{ display: "inline-flex", alignItems: "center", gap: 4, fontSize: "0.65rem" }}>
                  {(item.status && item.status !== "held") && (
                    <span className={`status-dot ${statusDotClass}`} style={{ width: 6, height: 6 }}></span>
                  )}
                  {item.status || "held"}
                </span>
              </div>
            )}
            <h3 style={{
              fontFamily: "'Plus Jakarta Sans', sans-serif",
              fontWeight: 700,
              fontSize: "0.9rem",
              color: "var(--text-primary)",
              margin: "0 0 6px",
              lineHeight: 1.3,
              transition: "color var(--transition-fast)",
            }} className="line-clamp-2">
              {item.description || "Unidentified Lost Property"}
            </h3>

            <div className="space-y-1" style={{ fontSize: "0.78rem" }}>
              <div className="info-row">
                <span className="info-row-icon"><i className="fas fa-map-marker-alt"></i></span>
                <span>{item.status === "lost" ? "Lost at:" : "Found at:"} <span className="info-row-value">{formatLocation(item.location)}</span></span>
              </div>

              <div className="info-row">
                <span className="info-row-icon"><i className="fas fa-calendar"></i></span>
                <span>Reported at: <span className="info-row-value">{displayDate}</span></span>
              </div>
            </div>

            {/* AI Auto-Tags & Privacy Badge (skip fine details when blurPreview/hideImage is active) */}
            {!blurPreview && !hideImage && (parsedTags || item.privacy_blurred === 1) && (
              <div className="flex flex-wrap gap-1 mt-3">
                {item.privacy_blurred === 1 && (
                  <span className="badge badge-info" style={{ fontSize: "0.6rem" }}>
                    <i className="fas fa-user-shield mr-1"></i>Privacy Blurred
                  </span>
                )}
                {parsedTags?.brand && parsedTags.brand !== "Unknown" && (
                  <span className="badge badge-glass" style={{ fontSize: "0.6rem" }}>{parsedTags.brand}</span>
                )}
                {parsedTags?.color && parsedTags.color !== "Unknown" && (
                  <span className="badge badge-glass" style={{ fontSize: "0.6rem" }}>{parsedTags.color}</span>
                )}
                {parsedTags?.condition && parsedTags.condition !== "Unknown" && (
                  <span className="badge badge-glass" style={{ fontSize: "0.6rem" }}>{parsedTags.condition}</span>
                )}
              </div>
            )}

            {/* Hybrid Signal Breakdown (on search results) */}
            {item.signals && (
              <div style={{ marginTop: 10, paddingTop: 8, borderTop: "1px solid var(--border-subtle)", fontSize: "0.65rem", color: "var(--text-muted)" }}>
                <div className="flex justify-between">
                  <span>Emb: {Math.round(item.signals.embedding * 100)}%</span>
                  <span>Color: {Math.round(item.signals.color * 100)}%</span>
                  <span>Loc/Time: {Math.round(item.signals.loc_time * 100)}%</span>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Handed over: until the item is erased, others can still claim or dispute it */}
        {handedOver && (onClaimClick || onDisputeClick) && (
          <div style={{ padding: "0 14px 12px", display: "flex", gap: 8 }}>
            {onClaimClick && (
              <button
                type="button"
                onClick={(e) => { e.stopPropagation(); onClaimClick(item); }}
                className="btn-primary"
                style={{ flex: "1 1 0", minWidth: 0, padding: "8px 6px", fontSize: "0.78rem", whiteSpace: "nowrap" }}
              >
                Claim again
              </button>
            )}
            {onDisputeClick && (
              <button
                type="button"
                onClick={(e) => { e.stopPropagation(); onDisputeClick(item); }}
                className="btn-secondary"
                style={{ flex: "1 1 0", minWidth: 0, padding: "8px 6px", fontSize: "0.78rem", whiteSpace: "nowrap" }}
              >
                Raise dispute
              </button>
            )}
          </div>
        )}

        {/* Handover claims action */}
        {onClaimClick && item.status !== "claimed" && (
          <div style={{ padding: "0 14px 12px" }}>
            <button
              onClick={(e) => { e.stopPropagation(); onClaimClick(item); }}
              className="btn-primary btn-full"
              style={{ padding: "8px 10px", fontSize: "0.8rem" }}
            >
              <i className="fas fa-handshake"></i>I Claim This Item
            </button>
          </div>
        )}

        {/* Lost item finder connect action */}
        {onFoundThisClick && item.status === "lost" && (
          <div style={{ padding: "0 14px 12px" }}>
            <button
              onClick={(e) => { e.stopPropagation(); onFoundThisClick(item); }}
              className="btn-primary btn-full"
              style={{ padding: "8px 10px", fontSize: "0.8rem", background: "#0f766e" }}
            >
              <i className="fas fa-hand-holding-heart"></i>I Found This
            </button>
          </div>
        )}
      </div>

      {/* Image Lightbox */}
      {lightboxOpen && imageUrl && (
        <ImageLightbox
          src={imageUrl}
          alt={item.description}
          onClose={() => setLightboxOpen(false)}
        />
      )}
    </>
  );
}
