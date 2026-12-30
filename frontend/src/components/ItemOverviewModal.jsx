import { useState } from "react";
import { createPortal } from "react-dom";
import API from "../api/apiClient";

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
  const [descExpanded, setDescExpanded] = useState(false);
  const [showAllImages, setShowAllImages] = useState(false);

  if (!item) return null;

  const isAdminOrGuard = role === "admin" || role === "guard";
  const isOwner = Boolean(currentUserEmail && item.reported_by === currentUserEmail);
  const canViewImages = isAdminOrGuard || item.status === "lost" || isOwner;

  const statusRaw = (item.status || "held").toLowerCase();
  const statusStyles = {
    claimed: { bg: "#ecfdf5", color: "#059669", dot: "#10b981", label: "Claimed" },
    lost: { bg: "#fffbeb", color: "#d97706", dot: "#f59e0b", label: "Lost" },
    disputed: { bg: "#fef2f2", color: "#dc2626", dot: "#ef4444", label: "Disputed" },
    held: { bg: "#ecfdf5", color: "#0f766e", dot: "#14b8a6", label: "Held" },
  };
  const badge = statusStyles[statusRaw] || statusStyles.held;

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
  const isLongDesc = description.length > 150;
  const shownDesc =
    isLongDesc && !descExpanded ? `${description.slice(0, 150).trim()}...` : description;

  const allImages = [
    ...(item.filename ? [item.filename] : []),
    ...(Array.isArray(item.extra_filenames) ? item.extra_filenames : []),
  ].filter(Boolean);
  const visibleImages = showAllImages ? allImages : allImages.slice(0, 6);

  return createPortal(
    <div
      className="modal-overlay"
      style={{ background: "rgba(15, 23, 42, 0.45)", backdropFilter: "blur(3px)" }}
      onClick={onClose}
    >
      <div
        onClick={(e) => e.stopPropagation()}
        style={{
          width: "100%",
          maxWidth: 480,
          maxHeight: "90vh",
          background: "#ffffff",
          borderRadius: 18,
          border: "1px solid #e2e8f0",
          boxShadow: "0 24px 48px rgba(15, 23, 42, 0.16)",
          display: "flex",
          flexDirection: "column",
          overflow: "hidden",
        }}
      >
        {/* Top Bar */}
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            padding: "12px 18px",
            borderBottom: "1px solid #f1f5f9",
          }}
        >
          <span style={{ fontSize: "1.02rem", fontWeight: 700, color: "#0f172a" }}>
            Item Overview
          </span>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close"
            style={{
              width: 32,
              height: 32,
              borderRadius: 8,
              border: "1px solid #e2e8f0",
              background: "#ffffff",
              color: "#64748b",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              cursor: "pointer",
            }}
          >
            <i className="fas fa-times" style={{ fontSize: "0.85rem" }}></i>
          </button>
        </div>

        {/* Scrollable Content */}
        <div style={{ padding: "14px 18px", overflowY: "auto", flex: 1 }} className="no-scrollbar space-y-3.5">
          {/* Identity Header */}
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 12, minWidth: 0, flex: 1 }}>
              <div
                style={{
                  width: 48,
                  height: 48,
                  borderRadius: 10,
                  border: "1px solid #e2e8f0",
                  background: "#f8fafc",
                  overflow: "hidden",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  flexShrink: 0,
                }}
              >
                {canViewImages && item.filename ? (
                  <img
                    src={API.getImageUrl(item.filename)}
                    alt={item.description || "Item"}
                    style={{ width: "100%", height: "100%", objectFit: "cover" }}
                    onError={(e) => {
                      e.target.style.display = "none";
                    }}
                  />
                ) : (
                  <i className="fas fa-shield-halved" style={{ color: "#0f766e", fontSize: "1.1rem" }}></i>
                )}
              </div>
              <div style={{ minWidth: 0 }}>
                <div
                  className="truncate"
                  style={{ fontSize: "1rem", fontWeight: 700, color: "#0f172a" }}
                  title={description}
                >
                  {item.item_name || description}
                </div>
                <div style={{ fontSize: "0.76rem", color: "#64748b", fontFamily: "monospace", marginTop: 2 }}>
                  REF-{shortRef}
                </div>
              </div>
            </div>

            <span
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: 6,
                padding: "4px 10px",
                borderRadius: 999,
                background: badge.bg,
                color: badge.color,
                fontSize: "0.75rem",
                fontWeight: 700,
                flexShrink: 0,
              }}
            >
              <span
                style={{
                  width: 6,
                  height: 6,
                  borderRadius: "50%",
                  background: badge.dot,
                }}
              />
              {badge.label}
            </span>
          </div>

          {/* 3-Column Metadata Strip */}
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "1.2fr 1fr 1fr",
              borderTop: "1px solid #f1f5f9",
              borderBottom: "1px solid #f1f5f9",
              padding: "9px 0",
            }}
          >
            <div style={{ paddingRight: 10, borderRight: "1px solid #e2e8f0" }}>
              <div style={{ fontSize: "0.72rem", color: "#64748b", marginBottom: 3 }}>Last Updated</div>
              <div style={{ fontSize: "0.8rem", fontWeight: 600, color: "#0f172a" }}>{formattedDate}</div>
            </div>
            <div style={{ padding: "0 10px", borderRight: "1px solid #e2e8f0" }}>
              <div style={{ fontSize: "0.72rem", color: "#64748b", marginBottom: 3 }}>Category</div>
              <div style={{ fontSize: "0.8rem", fontWeight: 600, color: "#0f172a" }}>
                {item.category || "Others"}
              </div>
            </div>
            <div style={{ paddingLeft: 10 }}>
              <div style={{ fontSize: "0.72rem", color: "#64748b", marginBottom: 3 }}>Location</div>
              <div className="truncate" style={{ fontSize: "0.8rem", fontWeight: 600, color: "#0f172a" }}>
                {item.location || "Campus"}
              </div>
            </div>
          </div>

          {/* Description */}
          <div>
            <div style={{ fontSize: "0.82rem", fontWeight: 700, color: "#0f172a", marginBottom: 4 }}>
              Description
            </div>
            <p style={{ margin: 0, fontSize: "0.82rem", lineHeight: 1.45, color: "#475569" }}>
              {shownDesc}
            </p>
            {isLongDesc && (
              <button
                type="button"
                onClick={() => setDescExpanded((v) => !v)}
                style={{
                  background: "none",
                  border: "none",
                  padding: 0,
                  marginTop: 6,
                  fontSize: "0.78rem",
                  fontWeight: 600,
                  color: "#0f172a",
                  textDecoration: "underline",
                  cursor: "pointer",
                }}
              >
                {descExpanded ? "Show Less" : "Read More"}
              </button>
            )}
          </div>

          {/* Images */}
          <div>
            <div style={{ fontSize: "0.82rem", fontWeight: 700, color: "#0f172a", marginBottom: 6 }}>
              Images
            </div>
            {canViewImages && visibleImages.length > 0 ? (
              <>
                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns: "repeat(4, 1fr)",
                    gap: 8,
                  }}
                >
                  {visibleImages.map((fname, idx) => (
                    <div
                      key={idx}
                      style={{
                        height: 76,
                        borderRadius: 10,
                        border: "1px solid #e2e8f0",
                        background: "#f8fafc",
                        padding: 4,
                        overflow: "hidden",
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "center",
                      }}
                    >
                      <img
                        src={API.getImageUrl(fname)}
                        alt={`Item view ${idx + 1}`}
                        style={{ width: "100%", height: "100%", objectFit: "contain", borderRadius: 6 }}
                        onError={(e) => {
                          e.target.src = "/placeholder.svg";
                        }}
                      />
                    </div>
                  ))}
                </div>
                {allImages.length > 6 && (
                  <button
                    type="button"
                    onClick={() => setShowAllImages((v) => !v)}
                    style={{
                      background: "none",
                      border: "none",
                      padding: 0,
                      marginTop: 8,
                      fontSize: "0.78rem",
                      fontWeight: 600,
                      color: "#0f172a",
                      textDecoration: "underline",
                      cursor: "pointer",
                    }}
                  >
                    {showAllImages ? "Show Fewer" : `View More (${allImages.length})`}
                  </button>
                )}
              </>
            ) : (
              <div
                style={{
                  padding: "14px 16px",
                  borderRadius: 12,
                  border: "1px dashed #cbd5e1",
                  background: "#f8fafc",
                  display: "flex",
                  alignItems: "center",
                  gap: 10,
                  color: "#64748b",
                  fontSize: "0.8rem",
                }}
              >
                <i className="fas fa-lock" style={{ color: "#0f766e" }}></i>
                <span>Photos are hidden for security until ownership is verified.</span>
              </div>
            )}
          </div>

          {/* Item Details List */}
          <div>
            <div style={{ fontSize: "0.82rem", fontWeight: 700, color: "#0f172a", marginBottom: 6 }}>
              Tracking &amp; Custody
            </div>
            <div className="space-y-1.5" style={{ fontSize: "0.8rem" }}>
              {item.time_window && (
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span style={{ color: "#64748b", display: "flex", alignItems: "center", gap: 8 }}>
                    <i className="fas fa-clock" style={{ width: 14, textAlign: "center" }}></i>
                    Time Window
                  </span>
                  <strong style={{ color: "#0f172a" }}>{item.time_window}</strong>
                </div>
              )}

              {isAdminOrGuard && (
                <>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12 }}>
                    <span style={{ color: "#64748b", display: "flex", alignItems: "center", gap: 8, flexShrink: 0 }}>
                      <i className="fas fa-user" style={{ width: 14, textAlign: "center" }}></i>
                      Reported By
                    </span>
                    <strong style={{ color: "#0f172a", wordBreak: "break-all", textAlign: "right" }}>
                      {item.reported_by || "anonymous"}
                    </strong>
                  </div>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12 }}>
                    <span style={{ color: "#64748b", display: "flex", alignItems: "center", gap: 8, flexShrink: 0 }}>
                      <i className="fas fa-phone" style={{ width: 14, textAlign: "center" }}></i>
                      Contact
                    </span>
                    <strong style={{ color: "#0f172a", wordBreak: "break-all", textAlign: "right" }}>
                      {item.contact || "Not provided"}
                    </strong>
                  </div>
                </>
              )}

              {item.claimed_by_name && (
                <div
                  style={{
                    marginTop: 6,
                    padding: "10px 12px",
                    borderRadius: 10,
                    background: "#ecfdf5",
                    border: "1px solid #a7f3d0",
                    fontSize: "0.8rem",
                    color: "#065f46",
                  }}
                >
                  <strong>Claimed By:</strong> {item.claimed_by_name} ({item.claimed_by || "N/A"})
                </div>
              )}

              {(isAdminOrGuard || isOwner) && item.hidden_detail && (
                <div
                  style={{
                    marginTop: 6,
                    padding: "10px 12px",
                    borderRadius: 10,
                    background: "#fefce8",
                    border: "1px solid #fde68a",
                    fontSize: "0.8rem",
                  }}
                >
                  <strong style={{ display: "block", color: "#92400e", fontSize: "0.7rem", textTransform: "uppercase" }}>
                    Private Verification Detail
                  </strong>
                  <span style={{ color: "#78350f" }}>{item.hidden_detail}</span>
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Bottom Action Bar */}
        <div
          style={{
            padding: "12px 18px",
            borderTop: "1px solid #f1f5f9",
            background: "#ffffff",
            display: "flex",
            gap: 10,
          }}
        >
          {role === "student" && (
            <>
              {item.status === "lost" && !isOwner && onFoundThisClick && (
                <button
                  type="button"
                  onClick={() => {
                    onFoundThisClick(item);
                    onClose();
                  }}
                  className="btn-primary"
                  style={{ flex: 1, background: "#0f766e", borderRadius: 10, padding: "10px 14px" }}
                >
                  <i className="fas fa-hand-holding-heart mr-1"></i> I Found This
                </button>
              )}
              {item.status !== "lost" && item.status !== "claimed" && !isOwner && onClaimClick && (
                <button
                  type="button"
                  onClick={() => {
                    onClaimClick(item);
                    onClose();
                  }}
                  className="btn-primary"
                  style={{ flex: 1, background: "#0f766e", borderRadius: 10, padding: "10px 14px" }}
                >
                  <i className="fas fa-shield-check mr-1"></i> Verify &amp; Claim Item
                </button>
              )}
              {isOwner && item.status !== "claimed" && onRemoveReport && (
                <button
                  type="button"
                  onClick={() => onRemoveReport(item.filename)}
                  style={{
                    flex: 1,
                    background: "#ffffff",
                    color: "#dc2626",
                    border: "1px solid #fecaca",
                    borderRadius: 10,
                    padding: "10px 14px",
                    fontWeight: 600,
                    fontSize: "0.85rem",
                    cursor: "pointer",
                  }}
                >
                  <i className="fas fa-trash-can mr-1"></i> Remove Report
                </button>
              )}
              {item.status !== "disputed" && (item.status === "claimed" || item.status === "held" || !item.status) && onRaiseDispute && (
                <button
                  type="button"
                  onClick={() => {
                    onRaiseDispute(item);
                    onClose();
                  }}
                  style={{
                    flex: 1,
                    background: "#ffffff",
                    color: "#dc2626",
                    border: "1px solid #fecaca",
                    borderRadius: 10,
                    padding: "10px 14px",
                    fontWeight: 600,
                    fontSize: "0.85rem",
                    cursor: "pointer",
                  }}
                >
                  <i className="fas fa-triangle-exclamation mr-1"></i> Raise Dispute
                </button>
              )}
              {item.status === "disputed" && (
                <button
                  type="button"
                  onClick={onClose}
                  className="btn-secondary"
                  style={{ flex: 1, borderRadius: 10, padding: "10px 14px" }}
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
                  className="btn-primary"
                  style={{ flex: 1, background: "#0f766e", borderRadius: 10, padding: "10px 14px" }}
                >
                  <i className={`fas ${item.status === "disputed" ? "fa-gavel" : "fa-hand-holding-hand"} mr-1`}></i>
                  {item.status === "disputed" ? "Resolve Dispute" : "Process Claim Handover"}
                </button>
              ) : (
                <button
                  type="button"
                  onClick={onClose}
                  className="btn-secondary"
                  style={{ flex: 1, borderRadius: 10, padding: "10px 14px" }}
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
                  onClick={() => {
                    onAdminMarkClaimed(item);
                    onClose();
                  }}
                  style={{
                    flex: 1,
                    background: "#ffffff",
                    color: "#0f172a",
                    border: "1px solid #e2e8f0",
                    borderRadius: 10,
                    padding: "10px 12px",
                    fontWeight: 600,
                    fontSize: "0.82rem",
                    cursor: "pointer",
                  }}
                >
                  <i className="fas fa-check-circle mr-1" style={{ color: "#0f766e" }}></i> Mark Claimed
                </button>
              )}
              {(item.status === "held" || !item.status) && onAdminFlagDisputed && (
                <button
                  type="button"
                  onClick={() => {
                    onAdminFlagDisputed(item);
                    onClose();
                  }}
                  style={{
                    flex: 1,
                    background: "#ffffff",
                    color: "#d97706",
                    border: "1px solid #fde68a",
                    borderRadius: 10,
                    padding: "10px 12px",
                    fontWeight: 600,
                    fontSize: "0.82rem",
                    cursor: "pointer",
                  }}
                >
                  <i className="fas fa-flag mr-1"></i> Disputed
                </button>
              )}
              {onAdminDelete && (
                <button
                  type="button"
                  onClick={() => {
                    onAdminDelete(item);
                    onClose();
                  }}
                  style={{
                    flex: 1,
                    background: "#ffffff",
                    color: "#dc2626",
                    border: "1px solid #fecaca",
                    borderRadius: 10,
                    padding: "10px 12px",
                    fontWeight: 600,
                    fontSize: "0.82rem",
                    cursor: "pointer",
                  }}
                >
                  <i className="fas fa-trash-can mr-1"></i> Delete Item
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
