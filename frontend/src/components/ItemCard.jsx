import { useState } from "react";
import API from "../api/apiClient";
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

export default function ItemCard({ item, onClaimClick, hideImage = false, blurPreview = false }) {
  const [lightboxOpen, setLightboxOpen] = useState(false);
  const catIcon = CATEGORY_ICONS[item.category] || "fa-cube";
  const imageUrl = item.image_url || (item.filename ? API.getImageUrl(item.filename) : null);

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
              onClick={() => !blurPreview && imageUrl && setLightboxOpen(true)}
            >
              {imageUrl ? (
                <img
                  src={imageUrl}
                  alt={blurPreview ? "Protected preview" : (item.description || "Found Item")}
                  style={blurPreview ? { filter: "blur(14px)", transform: "scale(1.08)", pointerEvents: "none" } : undefined}
                  onError={(e) => {
                    e.target.style.display = "none";
                    e.target.nextElementSibling && (e.target.nextElementSibling.style.display = "flex");
                  }}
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
              <div className="item-no-img" style={imageUrl ? { display: "none" } : {}}>
                <i className="fas fa-image"></i>
                <span>No Image</span>
              </div>

              {/* Category Badge */}
              {item.category && (
                <div style={{ position: "absolute", top: "var(--space-2)", left: "var(--space-2)", zIndex: 1 }}>
                  <span className="badge badge-glass" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                    <i className={`fas ${catIcon}`} style={{ fontSize: "0.6rem" }}></i>
                    {item.category}
                  </span>
                </div>
              )}

              {/* Status Badge */}
              <div style={{ position: "absolute", top: "var(--space-2)", right: "var(--space-2)", zIndex: 1 }}>
                <span className={`badge ${statusClass}`} style={{ display: "flex", alignItems: "center", gap: 4 }}>
                  <span className={`status-dot ${statusDotClass}`} style={{ width: 6, height: 6 }}></span>
                  {item.status || "held"}
                </span>
              </div>
            </div>
          )}

          {/* Content */}
          <div className="card-body" style={{ padding: "12px 14px" }}>
            {hideImage && (
              <div className="flex items-center justify-between gap-2 mb-2">
                <span className="badge badge-info" style={{ fontSize: "0.65rem", display: "inline-flex", alignItems: "center", gap: 4 }}>
                  <i className={`fas ${catIcon}`} style={{ fontSize: "0.6rem" }}></i>
                  {item.category || "Others"}
                </span>
                <span className={`badge ${statusClass}`} style={{ display: "inline-flex", alignItems: "center", gap: 4, fontSize: "0.65rem" }}>
                  <span className={`status-dot ${statusDotClass}`} style={{ width: 6, height: 6 }}></span>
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
                <span>{item.status === "lost" ? "Lost at:" : "Found at:"} <span className="info-row-value">{item.location}</span></span>
              </div>

              <div className="info-row">
                <span className="info-row-icon"><i className="fas fa-calendar"></i></span>
                <span>Logged: <span className="info-row-value">{displayDate}</span></span>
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
