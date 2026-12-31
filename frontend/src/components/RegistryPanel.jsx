import { useState, useEffect, useRef } from "react";
import { createPortal } from "react-dom";
import { useNavigate } from "react-router-dom";
import API from "../api/apiClient";
import { useToast } from "./ToastContext";
import PageBanner from "./PageBanner";
import {
  ArrowLeftIcon, ArrowRightIcon, ChevronRightIcon, DownloadIcon, ImageIcon, LayersIcon, QrIcon, ScanIcon, ShareIcon, TagIcon, TrashIcon,
} from "./Icons";

// The item's QR code with the logo in the middle; the code still scans with that part covered.
function QrPicture({ reg }) {
  const [failed, setFailed] = useState(false);
  if (failed) return <span className="qr-picture empty"><QrIcon size={64} /></span>;
  return (
    <span className="qr-picture">
      <img src={API.getQrPngUrl(reg.qr_token)} alt={`QR code for ${reg.item_name}`} onError={() => setFailed(true)} />
      <img className="qr-logo" src="/logo.png" alt="" />
    </span>
  );
}

const LinkRow = ({ Icon, title, text, onOpen }) => (
  <button type="button" className="card link-row" onClick={onOpen}>
    <span className="icon-tile"><Icon size={22} /></span>
    <span><strong>{title}</strong>{text}</span>
    <ChevronRightIcon />
  </button>
);

export default function RegistryPanel() {
  const toast = useToast();
  const navigate = useNavigate();
  const [items, setItems] = useState([]);
  const [allScans, setAllScans] = useState([]);
  const [view, setView] = useState("home"); // home | new | items
  const [chosenQr, setChosenQr] = useState(null); // the item whose QR is on the first screen
  const [loading, setLoading] = useState(false);
  const [itemName, setItemName] = useState("");
  const [category, setCategory] = useState("Electronics");
  const [notes, setNotes] = useState("");
  const [file, setFile] = useState(null);
  const [submitting, setSubmitting] = useState(false);

  // Download / Print QR Sticker Modal
  const [stickerItem, setStickerItem] = useState(null);
  const [stickerMm, setStickerMm] = useState(25);
  const [stickerHeightMm, setStickerHeightMm] = useState(25);
  const [lockAspect, setLockAspect] = useState(true);
  const [includeLabel, setIncludeLabel] = useState(true);

  const updateWidthMm = (val) => {
    const clean = Math.max(15, Math.min(120, Number(val) || 25));
    setStickerMm(clean);
    if (lockAspect) setStickerHeightMm(clean);
  };

  const updateHeightMm = (val) => {
    const clean = Math.max(15, Math.min(120, Number(val) || 25));
    setStickerHeightMm(clean);
    if (lockAspect) setStickerMm(clean);
  };

  // In-Site QR Scanner Modal
  const [scannerOpen, setScannerOpen] = useState(false);
  const [manualToken, setManualToken] = useState("");
  const [cameraError, setCameraError] = useState("");
  const videoRef = useRef(null);
  const streamRef = useRef(null);

  const loadRegistry = async () => {
    setLoading(true);
    try {
      const data = await API.getRegistry();
      const regItems = data.items || [];
      setItems(regItems);
      if (regItems.length > 0) {
        const scansArrays = await Promise.all(
          regItems.map(async (reg) => {
            try {
              const r = await API.getRegistryScans(reg.qr_token);
              return (r.scans || []).map((s) => ({ ...s, item_name: reg.item_name }));
            } catch {
              return [];
            }
          })
        );
        const merged = scansArrays.flat().sort((a, b) => (b.created_at || 0) - (a.created_at || 0));
        setAllScans(merged);
      } else {
        setAllScans([]);
      }
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadRegistry();
    return () => stopCamera();
  }, []);

  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
  };

  const extractToken = (raw) => {
    const trimmed = (raw || "").trim();
    if (!trimmed) return "";
    const match = trimmed.match(/\/qr\/([A-Za-z0-9_-]+)/);
    return match ? match[1] : trimmed;
  };

  const openScanner = async () => {
    setScannerOpen(true);
    setCameraError("");
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        setCameraError("Camera not available in this browser. Paste the QR token or URL below.");
        return;
      }
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      if ("BarcodeDetector" in window) {
        const detector = new window.BarcodeDetector({ formats: ["qr_code"] });
        const tick = async () => {
          if (!streamRef.current || !videoRef.current) return;
          try {
            const codes = await detector.detect(videoRef.current);
            if (codes.length > 0 && codes[0].rawValue) {
              const token = extractToken(codes[0].rawValue);
              stopCamera();
              setScannerOpen(false);
              navigate(`/qr/${token}`);
              return;
            }
          } catch {}
          requestAnimationFrame(tick);
        };
        requestAnimationFrame(tick);
      } else {
        setCameraError("Live auto-decode is supported on Chrome/Android/Edge. You can also enter the QR code token below.");
      }
    } catch {
      setCameraError("Camera permission denied or unavailable. Enter the QR token or URL below.");
    }
  };

  const handleRegister = async (e) => {
    e.preventDefault();
    if (!itemName.trim()) {
      toast.warning("Please enter an item name");
      return;
    }
    setSubmitting(true);
    try {
      const fd = new FormData();
      fd.append("item_name", itemName.trim());
      fd.append("category", category);
      fd.append("notes", notes.trim());
      if (file) fd.append("file", file);
      const res = await API.registerBelonging(fd);
      const registeredName = itemName.trim();
      toast.success("Item registered & QR sticker generated!");
      setItemName("");
      setNotes("");
      setFile(null);
      loadRegistry();
      if (res?.qr_token) {
        setChosenQr(res.qr_token);
        goTo("home");
        setStickerItem({ qr_token: res.qr_token, item_name: registeredName, category });
      }
    } catch (err) {
      toast.error(err.message);
    } finally {
      setSubmitting(false);
    }
  };

  const downloadSizedSticker = async () => {
    if (!stickerItem) return;
    const wMm = Math.max(15, Math.min(120, Number(stickerMm) || 25));
    const hMm = Math.max(15, Math.min(120, Number(lockAspect ? wMm : stickerHeightMm) || wMm));
    const dpi = 300;
    const widthPx = Math.round((wMm / 25.4) * dpi);
    const heightPx = Math.round((hMm / 25.4) * dpi);
    const labelH = includeLabel ? Math.round(Math.min(widthPx, heightPx) * 0.2) : 0;
    const canvas = document.createElement("canvas");
    canvas.width = widthPx;
    canvas.height = heightPx + labelH;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // Subtle cut border
    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = Math.max(2, Math.round(Math.min(widthPx, heightPx) * 0.01));
    ctx.setLineDash([6, 4]);
    ctx.strokeRect(2, 2, canvas.width - 4, canvas.height - 4);
    ctx.setLineDash([]);

    try {
      const img = new Image();
      img.crossOrigin = "anonymous";
      await new Promise((resolve, reject) => {
        img.onload = resolve;
        img.onerror = reject;
        img.src = API.getQrPngUrl(stickerItem.qr_token);
      });
      const qrBox = Math.min(widthPx, heightPx);
      const pad = Math.round(qrBox * 0.07);
      const drawSize = qrBox - pad * 2;
      const offsetX = Math.round((widthPx - drawSize) / 2);
      const offsetY = Math.round((heightPx - drawSize) / 2);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(img, offsetX, offsetY, drawSize, drawSize);

      if (includeLabel) {
        ctx.fillStyle = "#0f172a";
        ctx.font = `700 ${Math.max(16, Math.round(labelH * 0.45))}px Inter, sans-serif`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        const label = `${stickerItem.item_name || "404 Found"}`.slice(0, 28);
        ctx.fillText(label, canvas.width / 2, heightPx + labelH * 0.45);
      }

      const link = document.createElement("a");
      link.download = `qr-sticker-${stickerItem.qr_token}-${wMm}x${hMm}mm.png`;
      link.href = canvas.toDataURL("image/png");
      link.click();
      toast.success(`Downloaded ${wMm}×${hMm}mm QR sticker!`);
    } catch {
      window.open(API.getQrPngUrl(stickerItem.qr_token), "_blank");
    }
  };

  const printSizedSticker = () => {
    if (!stickerItem) return;
    const wMm = Math.max(15, Math.min(120, Number(stickerMm) || 25));
    const hMm = Math.max(15, Math.min(120, Number(lockAspect ? wMm : stickerHeightMm) || wMm));
    const qrUrl = API.getQrPngUrl(stickerItem.qr_token);
    const win = window.open("", "_blank", "width=460,height=520");
    if (!win) {
      toast.warning("Please allow pop-ups to print the sticker");
      return;
    }
    win.document.write(`
      <!doctype html>
      <html>
        <head>
          <title>QR Sticker - ${stickerItem.item_name || "404 Found"}</title>
          <style>
            @page { margin: 8mm; }
            body { margin: 0; font-family: Arial, sans-serif; display: flex; flex-direction: column; align-items: center; padding: 12mm; }
            .sticker {
              width: ${wMm}mm;
              min-height: ${hMm}mm;
              border: 1px dashed #94a3b8;
              border-radius: 2mm;
              padding: 1.5mm;
              box-sizing: border-box;
              text-align: center;
              background: #fff;
              display: flex;
              flex-direction: column;
              align-items: center;
              justify-content: center;
            }
            .sticker img { width: 100%; max-height: ${Math.max(12, hMm - 3)}mm; object-fit: contain; display: block; image-rendering: pixelated; }
            .label { font-size: ${Math.max(6, Math.round(Math.min(wMm, hMm) * 0.22))}pt; font-weight: 700; color: #0f172a; margin-top: 1mm; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 100%; }
          </style>
        </head>
        <body>
          <div class="sticker">
            <img src="${qrUrl}" alt="QR Sticker" />
            ${includeLabel ? `<div class="label">${stickerItem.item_name || "404 Found"}</div>` : ""}
          </div>
          <script>window.onload = () => { setTimeout(() => window.print(), 250); };</script>
        </body>
      </html>
    `);
    win.document.close();
  };

  const handleDelete = async (qrToken) => {
    if (!confirm("Remove this item from your belongings registry?")) return;
    try {
      await API.deleteRegistryItem(qrToken);
      toast.success("Removed from registry");
      loadRegistry();
    } catch (err) {
      toast.error(err.message);
    }
  };

  const current = items.find((i) => i.qr_token === chosenQr) || items[0]; // newest first
  const scansOf = (token) => allScans.filter((s) => s.qr_token === token);
  const goTo = (next) => { setView(next); window.scrollTo(0, 0); };

  const shareQr = async (reg) => {
    const url = `${window.location.origin}/qr/${reg.qr_token}`;
    try {
      if (navigator.share) {
        await navigator.share({ title: `QR tag for ${reg.item_name}`, url });
      } else {
        await navigator.clipboard.writeText(url);
        toast.success("Link copied");
      }
    } catch (err) {
      if (err.name !== "AbortError") toast.error("Could not share the link");
    }
  };

  return (
    <div className="animate-slide-up">
      <PageBanner scene="registry" title="QR Registry" />

      {view !== "home" && (
        <button type="button" className="back-link" onClick={() => goTo("home")}><ArrowLeftIcon size={16} />QR Registry</button>
      )}

      {view === "home" && (
        <>
          <div className="registry-top">
            <div className="card qr-card">
              {current ? (
                <>
                  <QrPicture key={current.qr_token} reg={current} />
                  <div>
                    <h3>Your Registration QR</h3>
                    {items.length > 1 ? (
                      <select aria-label="Show the QR for" value={current.qr_token} onChange={(e) => setChosenQr(e.target.value)}>
                        {items.map((i) => <option key={i.qr_token} value={i.qr_token}>{i.item_name}</option>)}
                      </select>
                    ) : <strong className="truncate">{current.item_name}</strong>}
                    <p>Whoever finds it can scan this to message you.</p>
                    <div className="qr-buttons">
                      <button type="button" className="btn-primary" onClick={() => setStickerItem(current)}><DownloadIcon />Download QR</button>
                      <button type="button" className="share-btn" aria-label="Share the link to this tag" onClick={() => shareQr(current)}><ShareIcon size={18} /></button>
                    </div>
                  </div>
                </>
              ) : (
                <>
                  <span className="qr-picture empty"><QrIcon size={64} /></span>
                  <div>
                    <h3>Your Registration QR</h3>
                    <p>{loading ? "Loading..." : "Register your first item to get a QR tag for it."}</p>
                    {!loading && <div className="qr-buttons"><button type="button" className="btn-primary" onClick={() => goTo("new")}>Register an item</button></div>}
                  </div>
                </>
              )}
            </div>

            <div className="link-rows">
              <LinkRow Icon={QrIcon} title="Register a New Item" text="Add an item and generate a QR tag" onOpen={() => goTo("new")} />
              <LinkRow Icon={LayersIcon} title={`My Registered Items${items.length ? ` (${items.length})` : ""}`} text="View scans, save the QR or remove items" onOpen={() => goTo("items")} />
              <LinkRow Icon={ScanIcon} title="Scan a QR Tag" text="Found something with a tag? Tell its owner" onOpen={openScanner} />
            </div>
          </div>

          <div className="section-line"><h3>How it works</h3></div>
          <ol className="how-steps">
            {[
              [QrIcon, "1. Register", "Add your item details"],
              [TagIcon, "2. Tag", "Attach the QR to your item"],
              [ScanIcon, "3. Recover", "Anyone who signs in can scan it and message you"],
            ].map(([Icon, title, text], i) => (
              <li key={title}>
                {i > 0 && <ArrowRightIcon className="how-arrow" size={16} />}
                <span className="icon-tile"><Icon size={26} /></span>
                <strong>{title}</strong>
                <span>{text}</span>
              </li>
            ))}
          </ol>
        </>
      )}

      {view === "new" && (
        <form onSubmit={handleRegister} className="card registry-form">
          <h3>Register a New Item</h3>
          <label>Item name
            <input type="text" placeholder="E.g., Laptop, Water Bottle" value={itemName} onChange={(e) => setItemName(e.target.value)} required />
          </label>
          <label>Category
            <select value={category} onChange={(e) => setCategory(e.target.value)}>
              {["Electronics", "Bottles", "ID Cards", "Bags", "Books", "Accessories", "Others"].map((c) => <option key={c}>{c}</option>)}
            </select>
          </label>
          <label>Notes (optional)
            <input type="text" placeholder="Model, colour or sticker" value={notes} onChange={(e) => setNotes(e.target.value)} />
          </label>
          <label className="photo-pick">
            <input type="file" accept="image/*" onChange={(e) => setFile(e.target.files?.[0] || null)} />
            <ImageIcon size={24} />
            <strong>{file ? "Photo added. Tap to change" : "Add a photo (optional)"}</strong>
          </label>
          <button type="submit" disabled={submitting} className="btn-primary">
            <QrIcon />{submitting ? "Generating QR..." : "Register & Generate QR"}
          </button>
        </form>
      )}

      {view === "items" && (
        items.length === 0 ? (
          <div className="alerts-empty">
            <QrIcon size={28} />
            <p>{loading ? "Loading..." : "No registered items yet"}</p>
            {!loading && <button type="button" className="btn-primary" onClick={() => goTo("new")}>Register an item</button>}
          </div>
        ) : (
          <div className="registry-list">
            {items.map((reg) => {
              const scans = scansOf(reg.qr_token);
              return (
                <details key={reg.qr_token} className="card registry-item" open={items.length === 1}>
                  <summary>
                    <span className="icon-tile"><QrIcon size={22} /></span>
                    <span><strong>{reg.item_name}</strong>{reg.category} · {scans.length} {scans.length === 1 ? "scan" : "scans"}</span>
                    <ChevronRightIcon />
                  </summary>
                  {reg.notes && <p>{reg.notes}</p>}
                  {scans.map((log) => (
                    <div key={log.id} className="scan-entry">
                      <strong>{log.scanner_name ? `${log.scanner_name} (${log.scanner_roll || "N/A"})` : "Someone"}</strong>
                      <time>{new Date(log.created_at * 1000).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })}</time>
                      {log.finder_message && <p>{log.finder_message}</p>}
                      {log.finder_location && <p>Place: {log.finder_location}</p>}
                      {(log.finder_contact || log.scanner_email) && <p>Contact: {[...new Set([log.finder_contact, log.scanner_email])].filter(Boolean).join(", ")}</p>}
                    </div>
                  ))}
                  <div className="report-actions">
                    <button type="button" onClick={() => setStickerItem(reg)}><DownloadIcon />Save QR</button>
                    <button type="button" className="danger" onClick={() => handleDelete(reg.qr_token)}><TrashIcon />Remove</button>
                  </div>
                </details>
              );
            })}
          </div>
        )
      )}

      {/* In-Site QR Scanner Modal (portaled to body to escape parent stacking contexts) */}
      {scannerOpen && createPortal(
        <div
          className="modal-overlay"
          style={{ background: "rgba(15, 23, 42, 0.48)", backdropFilter: "blur(3px)" }}
          onClick={() => { stopCamera(); setScannerOpen(false); }}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            style={{
              width: "100%",
              maxWidth: 440,
              background: "#ffffff",
              borderRadius: 20,
              border: "1px solid #e2e8f0",
              boxShadow: "0 24px 60px rgba(15, 23, 42, 0.18)",
              overflow: "hidden",
            }}
          >
            {/* Header */}
            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                padding: "16px 20px",
                borderBottom: "1px solid #f1f5f9",
              }}
            >
              <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
                <div
                  style={{
                    width: 38,
                    height: 38,
                    borderRadius: 10,
                    background: "#e6f7f5",
                    color: "#047857",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    fontSize: "1.05rem",
                  }}
                >
                  <i className="fas fa-qrcode"></i>
                </div>
                <div>
                  <h3 style={{ margin: 0, fontSize: "1.05rem", fontWeight: 800, color: "#0f172a" }}>Scan QR Tag</h3>
                  <p style={{ margin: "2px 0 0", fontSize: "0.75rem", color: "#5f6b7a" }}>Align the QR sticker inside the frame</p>
                </div>
              </div>
              <button
                type="button"
                onClick={() => { stopCamera(); setScannerOpen(false); }}
                style={{
                  width: 30,
                  height: 30,
                  borderRadius: 8,
                  border: "1px solid #e2e8f0",
                  background: "#ffffff",
                  color: "#5f6b7a",
                  cursor: "pointer",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                }}
              >
                <i className="fas fa-times"></i>
              </button>
            </div>

            {/* Teal Gradient Viewfinder Stage */}
            <div
              style={{
                background: "linear-gradient(155deg, #f0fdfa 0%, #e6f7f5 55%, #f8fafc 100%)",
                padding: "22px 24px",
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                gap: 16,
              }}
            >
              <span
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: 6,
                  padding: "5px 12px",
                  borderRadius: 999,
                  background: "rgba(255, 255, 255, 0.9)",
                  border: "1px solid #ccfbf1",
                  color: "#047857",
                  fontSize: "0.75rem",
                  fontWeight: 600,
                }}
              >
                <i className="fas fa-camera"></i> Live Camera Scanner
              </span>

              <div style={{ position: "relative", padding: 14, width: "100%", maxWidth: 270 }}>
                <span style={{ position: "absolute", top: 0, left: 0, width: 16, height: 16, borderTop: "2px solid #99f6e4", borderLeft: "2px solid #99f6e4", borderTopLeftRadius: 6 }} />
                <span style={{ position: "absolute", top: 0, right: 0, width: 16, height: 16, borderTop: "2px solid #99f6e4", borderRight: "2px solid #99f6e4", borderTopRightRadius: 6 }} />
                <span style={{ position: "absolute", bottom: 0, left: 0, width: 16, height: 16, borderBottom: "2px solid #99f6e4", borderLeft: "2px solid #99f6e4", borderBottomLeftRadius: 6 }} />
                <span style={{ position: "absolute", bottom: 0, right: 0, width: 16, height: 16, borderBottom: "2px solid #99f6e4", borderRight: "2px solid #99f6e4", borderBottomRightRadius: 6 }} />

                <div
                  className="qr-scanner-frame"
                  style={{
                    borderRadius: 16,
                    overflow: "hidden",
                    boxShadow: "0 14px 30px rgba(4, 120, 87, 0.14)",
                    border: "3px solid #ffffff",
                    aspectRatio: "1 / 1",
                  }}
                >
                  <video
                    ref={videoRef}
                    style={{ width: "100%", height: "100%", objectFit: "cover", display: "block" }}
                    muted
                    playsInline
                  />
                  <div className="qr-scanner-overlay">
                    <div className="qr-reticle">
                      <span className="qr-corner tl" />
                      <span className="qr-corner tr" />
                      <span className="qr-corner bl" />
                      <span className="qr-corner br" />
                      <span className="qr-scan-line" />
                    </div>
                  </div>
                </div>
              </div>

              <span
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: 6,
                  padding: "5px 14px",
                  borderRadius: 999,
                  background: "#ffffff",
                  border: "1px solid #e2e8f0",
                  fontSize: "0.74rem",
                  fontWeight: 600,
                  color: "#475569",
                }}
              >
                <i className="fas fa-user-check" style={{ color: "#047857" }}></i>
                Your campus identity is shared on scan
              </span>
            </div>

            {/* Bottom Controls */}
            <div style={{ padding: "16px 20px", borderTop: "1px solid #f1f5f9" }} className="space-y-3">
              {cameraError && (
                <p style={{ fontSize: "0.78rem", color: "#b45309", background: "#fffbeb", border: "1px solid #fde68a", padding: "8px 12px", borderRadius: 10, margin: 0 }}>
                  {cameraError}
                </p>
              )}
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  const tok = extractToken(manualToken);
                  if (!tok) return;
                  stopCamera();
                  setScannerOpen(false);
                  navigate(`/qr/${tok}`);
                }}
                className="flex gap-2"
              >
                <input
                  type="text"
                  placeholder="Or paste QR token / URL..."
                  value={manualToken}
                  onChange={(e) => setManualToken(e.target.value)}
                  style={{ flex: 1, minWidth: 0, borderRadius: 10 }}
                />
                <button type="submit" className="btn-primary" style={{ padding: "0 18px", background: "#047857", borderRadius: 10, flexShrink: 0 }}>
                  Open
                </button>
              </form>
            </div>
          </div>
        </div>,
        document.body
      )}

      {/* Download / Print Sized QR Sticker Modal */}
      {stickerItem && createPortal(
        <div
          className="modal-overlay"
          style={{ background: "rgba(15, 23, 42, 0.48)", backdropFilter: "blur(3px)" }}
          onClick={() => setStickerItem(null)}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            style={{
              width: "100%",
              maxWidth: 780,
              maxHeight: "92vh",
              background: "#ffffff",
              borderRadius: 20,
              border: "1px solid #e2e8f0",
              boxShadow: "0 24px 60px rgba(15, 23, 42, 0.18)",
              overflow: "hidden",
              display: "flex",
              flexDirection: "column",
            }}
          >
            <div
              style={{
                display: "grid",
                gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))",
                overflowY: "auto",
              }}
            >
              {/* Left Preview Column */}
              <div
                style={{
                  background: "linear-gradient(155deg, #f0fdfa 0%, #e6f7f5 55%, #f8fafc 100%)",
                  padding: "28px 24px",
                  display: "flex",
                  flexDirection: "column",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 20,
                  borderRight: "1px solid #e2e8f0",
                }}
              >
                <span
                  style={{
                    display: "inline-flex",
                    alignItems: "center",
                    gap: 6,
                    padding: "5px 12px",
                    borderRadius: 999,
                    background: "rgba(255, 255, 255, 0.85)",
                    border: "1px solid #ccfbf1",
                    color: "#047857",
                    fontSize: "0.76rem",
                    fontWeight: 600,
                  }}
                >
                  <i className="fas fa-eye"></i> Sticker Preview
                </span>

                {/* Corner-bracketed preview stage */}
                <div style={{ position: "relative", padding: 18 }}>
                  {/* 4 Corner Crop Marks */}
                  <span style={{ position: "absolute", top: 0, left: 0, width: 16, height: 16, borderTop: "2px solid #99f6e4", borderLeft: "2px solid #99f6e4", borderTopLeftRadius: 6 }} />
                  <span style={{ position: "absolute", top: 0, right: 0, width: 16, height: 16, borderTop: "2px solid #99f6e4", borderRight: "2px solid #99f6e4", borderTopRightRadius: 6 }} />
                  <span style={{ position: "absolute", bottom: 0, left: 0, width: 16, height: 16, borderBottom: "2px solid #99f6e4", borderLeft: "2px solid #99f6e4", borderBottomLeftRadius: 6 }} />
                  <span style={{ position: "absolute", bottom: 0, right: 0, width: 16, height: 16, borderBottom: "2px solid #99f6e4", borderRight: "2px solid #99f6e4", borderBottomRightRadius: 6 }} />

                  <div
                    style={{
                      padding: 14,
                      background: "#ffffff",
                      borderRadius: 16,
                      boxShadow: "0 14px 30px rgba(4, 120, 87, 0.1)",
                      border: "1px solid #e2e8f0",
                      textAlign: "center",
                      width: Math.min(200, Math.max(124, stickerMm * 3.8)),
                    }}
                  >
                    <img
                      src={API.getQrPngUrl(stickerItem.qr_token)}
                      alt="QR Sticker Preview"
                      style={{ width: "100%", aspectRatio: "1 / 1", display: "block", imageRendering: "pixelated" }}
                    />
                    {includeLabel && (
                      <div
                        className="truncate"
                        style={{ fontSize: "0.86rem", fontWeight: 700, color: "#0f172a", marginTop: 8 }}
                      >
                        {stickerItem.item_name || "404 Found"}
                      </div>
                    )}
                  </div>
                </div>

                <div style={{ textAlign: "center" }}>
                  <span
                    style={{
                      display: "inline-flex",
                      alignItems: "center",
                      gap: 6,
                      padding: "5px 14px",
                      borderRadius: 999,
                      background: "#ffffff",
                      border: "1px solid #e2e8f0",
                      fontSize: "0.78rem",
                      fontWeight: 600,
                      color: "#0f172a",
                    }}
                  >
                    <i className="fas fa-ruler-combined" style={{ color: "#047857", fontSize: "0.75rem" }}></i>
                    {stickerMm} × {lockAspect ? stickerMm : stickerHeightMm} mm
                  </span>
                  <div style={{ fontSize: "0.7rem", color: "#5f6b7a", marginTop: 6 }}>
                    Actual print size ({(stickerMm / 10).toFixed(1)} × {((lockAspect ? stickerMm : stickerHeightMm) / 10).toFixed(1)} cm)
                  </div>
                </div>
              </div>

              {/* Right Customization Column */}
              <div style={{ padding: "24px 24px 20px", display: "flex", flexDirection: "column", justifyContent: "space-between", gap: 20 }}>
                <div className="space-y-5">
                  {/* Title + Close */}
                  <div style={{ display: "flex", alignItems: "flex-start", justifyContent: "space-between", gap: 12 }}>
                    <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
                      <div
                        style={{
                          width: 42,
                          height: 42,
                          borderRadius: 12,
                          background: "#e6f7f5",
                          color: "#047857",
                          display: "flex",
                          alignItems: "center",
                          justifyContent: "center",
                          fontSize: "1.15rem",
                          flexShrink: 0,
                        }}
                      >
                        <i className="fas fa-qrcode"></i>
                      </div>
                      <div>
                        <h3 style={{ margin: 0, fontSize: "1.15rem", fontWeight: 800, color: "#0f172a" }}>
                          Download QR Sticker
                        </h3>
                        <p style={{ margin: "2px 0 0", fontSize: "0.78rem", color: "#5f6b7a" }}>
                          Customize your sticker before downloading or printing.
                        </p>
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => setStickerItem(null)}
                      style={{
                        width: 30,
                        height: 30,
                        borderRadius: 8,
                        border: "1px solid #e2e8f0",
                        background: "#ffffff",
                        color: "#5f6b7a",
                        cursor: "pointer",
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "center",
                      }}
                    >
                      <i className="fas fa-times"></i>
                    </button>
                  </div>

                  {/* Select Sticker Size */}
                  <div>
                    <div style={{ display: "flex", alignItems: "center", gap: 7, fontSize: "0.82rem", fontWeight: 700, color: "#0f172a", marginBottom: 10 }}>
                      <i className="fas fa-expand-arrows-alt" style={{ color: "#047857" }}></i>
                      Select Sticker Size
                    </div>
                    <div className="grid gap-2.5" style={{ gridTemplateColumns: "repeat(3, 1fr)" }}>
                      {[
                        { mm: 20, label: "20 mm", sub: "Keys / Buds", icon: "fa-key" },
                        { mm: 25, label: "25 mm", sub: "Bottle / Card", icon: "fa-bottle-water" },
                        { mm: 40, label: "40 mm", sub: "Laptop / Bag", icon: "fa-laptop" },
                      ].map((preset) => {
                        const active = stickerMm === preset.mm && (!lockAspect ? stickerHeightMm === preset.mm : true);
                        return (
                          <button
                            key={preset.mm}
                            type="button"
                            onClick={() => {
                              setStickerMm(preset.mm);
                              setStickerHeightMm(preset.mm);
                            }}
                            style={{
                              position: "relative",
                              padding: "12px 8px",
                              borderRadius: 12,
                              border: active ? "1.5px solid #047857" : "1px solid #e2e8f0",
                              background: active ? "#f0fdfa" : "#ffffff",
                              color: "#0f172a",
                              display: "flex",
                              flexDirection: "column",
                              alignItems: "center",
                              gap: 4,
                              cursor: "pointer",
                            }}
                          >
                            {active && (
                              <span
                                style={{
                                  position: "absolute",
                                  top: 6,
                                  right: 6,
                                  width: 16,
                                  height: 16,
                                  borderRadius: "50%",
                                  background: "#047857",
                                  color: "#ffffff",
                                  fontSize: "0.55rem",
                                  display: "flex",
                                  alignItems: "center",
                                  justifyContent: "center",
                                }}
                              >
                                <i className="fas fa-check"></i>
                              </span>
                            )}
                            <i className={`fas ${preset.icon}`} style={{ color: active ? "#047857" : "#5f6b7a", fontSize: "0.95rem", marginBottom: 2 }}></i>
                            <span style={{ fontSize: "0.82rem", fontWeight: 700 }}>{preset.label}</span>
                            <span style={{ fontSize: "0.68rem", color: "#5f6b7a" }}>{preset.sub}</span>
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  {/* Custom Dimensions */}
                  <div>
                    <div style={{ display: "flex", alignItems: "center", gap: 7, fontSize: "0.82rem", fontWeight: 700, color: "#0f172a", marginBottom: 8 }}>
                      <i className="fas fa-up-right-and-down-left-from-center" style={{ color: "#047857" }}></i>
                      Custom Dimensions
                    </div>
                    <div style={{ display: "flex", alignItems: "flex-end", gap: 10 }}>
                      <div style={{ flex: 1 }}>
                        <label style={{ display: "block", fontSize: "0.7rem", color: "#5f6b7a", marginBottom: 4 }}>
                          Width (mm)
                        </label>
                        <input
                          type="number"
                          min="15"
                          max="120"
                          value={stickerMm}
                          onChange={(e) => updateWidthMm(e.target.value)}
                          style={{ borderRadius: 10, padding: "8px 10px" }}
                        />
                      </div>

                      <button
                        type="button"
                        onClick={() => {
                          const next = !lockAspect;
                          setLockAspect(next);
                          if (next) setStickerHeightMm(stickerMm);
                        }}
                        title={lockAspect ? "Aspect ratio locked" : "Aspect ratio unlocked"}
                        style={{
                          width: 34,
                          height: 36,
                          borderRadius: 10,
                          border: "none",
                          background: lockAspect ? "#ccfbf1" : "#f1f5f9",
                          color: lockAspect ? "#047857" : "#5f6b7a",
                          cursor: "pointer",
                          display: "flex",
                          alignItems: "center",
                          justifyContent: "center",
                          flexShrink: 0,
                        }}
                      >
                        <i className={`fas ${lockAspect ? "fa-lock" : "fa-lock-open"}`} style={{ fontSize: "0.8rem" }}></i>
                      </button>

                      <div style={{ flex: 1 }}>
                        <label style={{ display: "block", fontSize: "0.7rem", color: "#5f6b7a", marginBottom: 4 }}>
                          Height (mm)
                        </label>
                        <input
                          type="number"
                          min="15"
                          max="120"
                          value={lockAspect ? stickerMm : stickerHeightMm}
                          onChange={(e) => updateHeightMm(e.target.value)}
                          style={{ borderRadius: 10, padding: "8px 10px" }}
                        />
                      </div>
                    </div>
                  </div>

                  {/* Include Sticker Label Toggle */}
                  <div
                    style={{
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: 12,
                      paddingTop: 6,
                    }}
                  >
                    <div style={{ display: "flex", alignItems: "flex-start", gap: 8 }}>
                      <i className="fas fa-tag" style={{ color: "#047857", marginTop: 3 }}></i>
                      <div>
                        <div style={{ fontSize: "0.84rem", fontWeight: 700, color: "#0f172a" }}>
                          Include Sticker Label
                        </div>
                        <div style={{ fontSize: "0.72rem", color: "#5f6b7a" }}>
                          Show item name below the QR code.
                        </div>
                      </div>
                    </div>

                    <button
                      type="button"
                      role="switch"
                      aria-checked={includeLabel}
                      onClick={() => setIncludeLabel((v) => !v)}
                      style={{
                        width: 44,
                        height: 24,
                        borderRadius: 999,
                        border: "none",
                        background: includeLabel ? "#047857" : "#cbd5e1",
                        position: "relative",
                        cursor: "pointer",
                        transition: "background 0.2s ease",
                        flexShrink: 0,
                      }}
                    >
                      <span
                        style={{
                          position: "absolute",
                          top: 3,
                          left: includeLabel ? 23 : 3,
                          width: 18,
                          height: 18,
                          borderRadius: "50%",
                          background: "#ffffff",
                          boxShadow: "0 1px 3px rgba(0,0,0,0.2)",
                          transition: "left 0.2s ease",
                        }}
                      />
                    </button>
                  </div>
                </div>

                {/* Footer Bar */}
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: 10,
                    paddingTop: 14,
                    borderTop: "1px solid #f1f5f9",
                    flexWrap: "wrap",
                  }}
                >
                  <span style={{ fontSize: "0.72rem", color: "#5f6b7a", display: "flex", alignItems: "center", gap: 6 }}>
                    <i className="fas fa-info-circle"></i>
                    High-resolution PNG · Print-ready
                  </span>
                  <div style={{ display: "flex", gap: 8 }}>
                    <button
                      type="button"
                      onClick={printSizedSticker}
                      className="btn-secondary"
                      style={{ padding: "9px 14px", borderRadius: 10 }}
                    >
                      <i className="fas fa-print mr-1"></i> Print
                    </button>
                    <button
                      type="button"
                      onClick={downloadSizedSticker}
                      className="btn-primary"
                      style={{ padding: "9px 16px", borderRadius: 10, background: "#047857" }}
                    >
                      <i className="fas fa-download mr-1"></i> Download PNG
                    </button>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>,
        document.body
      )}
    </div>
  );
}
