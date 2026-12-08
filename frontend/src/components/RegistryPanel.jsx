import { useState, useEffect, useRef } from "react";
import { createPortal } from "react-dom";
import { useNavigate } from "react-router-dom";
import API from "../api/apiClient";
import { useToast } from "./ToastContext";

export default function RegistryPanel() {
  const toast = useToast();
  const navigate = useNavigate();
  const [items, setItems] = useState([]);
  const [allScans, setAllScans] = useState([]);
  const [selectedQrFilter, setSelectedQrFilter] = useState("all");
  const [loading, setLoading] = useState(false);
  const [itemName, setItemName] = useState("");
  const [category, setCategory] = useState("Electronics");
  const [notes, setNotes] = useState("");
  const [file, setFile] = useState(null);
  const [submitting, setSubmitting] = useState(false);

  // Floating "How it Works" (i) Card
  const [showInfo, setShowInfo] = useState(false);
  const [expandedQr, setExpandedQr] = useState(null);

  // Download / Print QR Sticker Modal
  const [stickerItem, setStickerItem] = useState(null);
  const [stickerMm, setStickerMm] = useState(25);
  const [includeLabel, setIncludeLabel] = useState(true);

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
    const mm = Math.max(15, Math.min(120, Number(stickerMm) || 25));
    const dpi = 300;
    const sizePx = Math.round((mm / 25.4) * dpi);
    const labelH = includeLabel ? Math.round(sizePx * 0.2) : 0;
    const canvas = document.createElement("canvas");
    canvas.width = sizePx;
    canvas.height = sizePx + labelH;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // Subtle cut border
    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = Math.max(2, Math.round(sizePx * 0.01));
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
      const pad = Math.round(sizePx * 0.07);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(img, pad, pad, sizePx - pad * 2, sizePx - pad * 2);

      if (includeLabel) {
        ctx.fillStyle = "#0f172a";
        ctx.font = `700 ${Math.max(16, Math.round(labelH * 0.45))}px Inter, sans-serif`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        const label = `Scan if found · ${stickerItem.item_name || "404 Found"}`.slice(0, 28);
        ctx.fillText(label, canvas.width / 2, sizePx + labelH * 0.45);
      }

      const link = document.createElement("a");
      link.download = `qr-sticker-${stickerItem.qr_token}-${mm}mm.png`;
      link.href = canvas.toDataURL("image/png");
      link.click();
      toast.success(`Downloaded ${mm}×${mm}mm QR sticker!`);
    } catch {
      window.open(API.getQrPngUrl(stickerItem.qr_token), "_blank");
    }
  };

  const printSizedSticker = () => {
    if (!stickerItem) return;
    const mm = Math.max(15, Math.min(120, Number(stickerMm) || 25));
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
              width: ${mm}mm;
              border: 1px dashed #94a3b8;
              border-radius: 2mm;
              padding: 1.5mm;
              box-sizing: border-box;
              text-align: center;
              background: #fff;
            }
            .sticker img { width: 100%; aspect-ratio: 1 / 1; display: block; image-rendering: pixelated; }
            .label { font-size: ${Math.max(6, Math.round(mm * 0.22))}pt; font-weight: 700; color: #0f172a; margin-top: 1mm; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
          </style>
        </head>
        <body>
          <div class="sticker">
            <img src="${qrUrl}" alt="QR Sticker" />
            ${includeLabel ? `<div class="label">Scan if found · ${stickerItem.item_name || "404 Found"}</div>` : ""}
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
      if (selectedQrFilter === qrToken) setSelectedQrFilter("all");
      loadRegistry();
    } catch (err) {
      toast.error(err.message);
    }
  };

  const visibleScans =
    selectedQrFilter === "all"
      ? allScans
      : allScans.filter((s) => s.qr_token === selectedQrFilter);

  return (
    <div className="space-y-6 animate-slide-up">
      {/* Header with (i) Floating Info Button + Scan QR CTA */}
      <div className="flex justify-between items-start flex-wrap gap-3 relative">
        <div>
          <div className="flex items-center gap-2">
            <h2 style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "clamp(1.2rem, 4vw, 1.55rem)", margin: 0, display: "flex", alignItems: "center", gap: 8 }}>
              <i className="fas fa-qrcode" style={{ color: "var(--primary)" }}></i>
              <span>Belongings Registry &amp; QR</span>
            </h2>
            <div className="relative">
              <button
                type="button"
                onClick={() => setShowInfo((v) => !v)}
                title="How it works"
                style={{
                  width: 26, height: 26, borderRadius: "50%",
                  border: "1px solid var(--border)",
                  background: showInfo ? "#0f766e" : "#ffffff",
                  color: showInfo ? "#ffffff" : "#0f766e",
                  fontSize: "0.78rem", fontWeight: 800, cursor: "pointer",
                  display: "flex", alignItems: "center", justifyContent: "center",
                }}
              >
                i
              </button>

              {showInfo && (
                <div
                  className="card animate-scale-in registry-info-card"
                  style={{
                    position: "absolute",
                    top: 34,
                    left: 0,
                    width: 320,
                    maxWidth: "85vw",
                    padding: 18,
                    zIndex: 60,
                    background: "#ffffff",
                    backdropFilter: "none",
                    WebkitBackdropFilter: "none",
                    boxShadow: "0 16px 36px rgba(15, 23, 42, 0.14)",
                  }}
                >
                  <div className="flex justify-between items-center mb-3">
                    <h4 style={{ margin: 0, fontSize: "0.95rem", fontWeight: 700 }}>How it Works</h4>
                    <button
                      type="button"
                      onClick={() => setShowInfo(false)}
                      style={{ background: "none", border: "none", cursor: "pointer", color: "var(--text-muted)" }}
                    >
                      <i className="fas fa-times"></i>
                    </button>
                  </div>
                  <div className="space-y-3">
                    {[
                      { num: 1, title: "Register your item", desc: "Add basic details and an optional reference photo of your belonging." },
                      { num: 2, title: "Get a QR sticker", desc: "Download and stick the generated QR code onto your laptop, bottle, or charger." },
                      { num: 3, title: "Scan & Track Logs", desc: "When someone scans your QR (in-site or via phone), you get notified and can view full scan logs." },
                    ].map((step) => (
                      <div key={step.num} className="flex items-start gap-3">
                        <div style={{
                          width: 24, height: 24, borderRadius: "50%", background: "#f0fdfa", color: "#0f766e",
                          fontWeight: 800, fontSize: "0.74rem", display: "flex", alignItems: "center", justifyContent: "center", flexShrink: 0,
                          border: "1px solid #ccfbf1"
                        }}>
                          {step.num}
                        </div>
                        <div>
                          <p style={{ margin: 0, fontWeight: 700, fontSize: "0.82rem" }}>{step.title}</p>
                          <p style={{ margin: "2px 0 0", fontSize: "0.74rem", color: "var(--text-muted)" }}>{step.desc}</p>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
          <p style={{ color: "var(--text-muted)", fontSize: "0.85rem", marginTop: 4 }}>
            Register your valuable items to get a printable QR sticker, or scan a found item's QR tag in-site.
          </p>
        </div>
        <button onClick={openScanner} className="btn-primary desktop-only-block" style={{ padding: "10px 18px", fontSize: "0.84rem" }}>
          <i className="fas fa-camera mr-2"></i> Scan QR Tag
        </button>
      </div>

      {/* Mobile-Only Register | Scan QR Switcher */}
      <div className="mobile-only-block">
        <div className="tab-switcher" style={{ width: "100%", maxWidth: "100%" }}>
          <button type="button" className="active">
            <i className="fas fa-tag mr-1"></i> Register
          </button>
          <button type="button" onClick={openScanner}>
            <i className="fas fa-qrcode mr-1"></i> Scan QR
          </button>
        </div>
      </div>

      {/* 2-Column Top: Register a Belonging (Left) + Registered QRs (Right) */}
      <div className="grid gap-5" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(290px, 1fr))", alignItems: "stretch" }}>
        {/* Left: Register Form */}
        <div className="card" style={{ borderRadius: "var(--radius-xl)" }}>
          <div className="card-body mobile-compact-card-body" style={{ padding: "var(--space-6)" }}>
            <h3 style={{ margin: "0 0 16px", fontSize: "1.05rem", fontWeight: 700 }}>Register a Belonging</h3>
            <form onSubmit={handleRegister} className="space-y-4">
              <div className="grid gap-3" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))" }}>
                <div>
                  <label style={{ display: "block", fontSize: "0.75rem", fontWeight: 700, marginBottom: 6 }}>Item Name *</label>
                  <input
                    type="text"
                    placeholder="E.g., Laptop, Water Bottle"
                    value={itemName}
                    onChange={(e) => setItemName(e.target.value)}
                    required
                  />
                </div>
                <div>
                  <label style={{ display: "block", fontSize: "0.75rem", fontWeight: 700, marginBottom: 6 }}>Category *</label>
                  <select value={category} onChange={(e) => setCategory(e.target.value)}>
                    <option>Electronics</option>
                    <option>Bottles</option>
                    <option>ID Cards</option>
                    <option>Bags</option>
                    <option>Books</option>
                    <option>Accessories</option>
                    <option>Others</option>
                  </select>
                </div>
              </div>
              <div>
                <label style={{ display: "block", fontSize: "0.75rem", fontWeight: 700, marginBottom: 6 }}>Optional Notes</label>
                <input
                  type="text"
                  placeholder="Model, colour, or sticker (private)"
                  value={notes}
                  onChange={(e) => setNotes(e.target.value)}
                />
              </div>

              <div>
                <label style={{ display: "block", fontSize: "0.75rem", fontWeight: 700, marginBottom: 6 }}>Reference Photo (Optional)</label>
                <label style={{ display: "block", cursor: "pointer" }}>
                  <div className="upload-zone" style={{ padding: "10px 12px", borderRadius: 12, display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10 }}>
                    <input type="file" accept="image/*" onChange={(e) => setFile(e.target.files?.[0] || null)} style={{ display: "none" }} />
                    <div className="flex items-center gap-2" style={{ minWidth: 0, flex: 1 }}>
                      <div style={{ width: 30, height: 30, borderRadius: 8, background: "#f0fdfa", color: "#0f766e", display: "flex", alignItems: "center", justifyContent: "center", flexShrink: 0 }}>
                        <i className="fas fa-cloud-arrow-up"></i>
                      </div>
                      <span className="truncate" style={{ fontSize: "0.78rem", fontWeight: 600, color: file ? "#0f766e" : "var(--text-secondary)" }}>
                        {file ? file.name : "Upload photo"}
                      </span>
                    </div>
                    <span className="btn-secondary" style={{ padding: "6px 12px", fontSize: "0.74rem", borderRadius: 8, whiteSpace: "nowrap", flexShrink: 0 }}>
                      {file ? "Change" : "Choose File"}
                    </span>
                  </div>
                </label>
              </div>

              <button type="submit" disabled={submitting} className="btn-primary btn-full" style={{ height: 42 }}>
                <i className="fas fa-qrcode"></i>
                <span>{submitting ? "Generating QR..." : "Register & Generate QR"}</span>
              </button>
            </form>
          </div>
        </div>

        {/* Right: Registered QRs */}
        <div className="card" style={{ borderRadius: "var(--radius-xl)", height: "100%", display: "flex", flexDirection: "column" }}>
          <div className="card-body mobile-compact-card-body" style={{ padding: "var(--space-6)", flex: 1, display: "flex", flexDirection: "column" }}>
            <div className="flex justify-between items-center mb-4">
              <h3 style={{ margin: 0, fontSize: "1.05rem", fontWeight: 700 }}>
                Registered QRs ({items.length})
              </h3>
              {selectedQrFilter !== "all" && (
                <button
                  onClick={() => setSelectedQrFilter("all")}
                  style={{ background: "none", border: "none", color: "var(--primary)", fontSize: "0.75rem", fontWeight: 600, cursor: "pointer" }}
                >
                  Show All Logs
                </button>
              )}
            </div>

            {loading ? (
              <p style={{ color: "var(--text-muted)", fontSize: "0.85rem" }}>Loading your registered QRs...</p>
            ) : items.length === 0 ? (
              <div style={{ textAlign: "center", padding: "28px 12px", color: "var(--text-muted)", fontSize: "0.84rem" }}>
                No registered belongings yet. Register your first item on the left to generate a printable QR sticker!
              </div>
            ) : (
              <>
                {/* Desktop List */}
                <div className="desktop-only-block space-y-3" style={{ maxHeight: 360, overflowY: "auto", paddingRight: 2 }}>
                  {items.map((reg) => (
                    <div
                      key={reg.qr_token}
                      style={{
                        padding: 12,
                        borderRadius: 12,
                        border: selectedQrFilter === reg.qr_token ? "1.5px solid #0f766e" : "1px solid var(--border)",
                        background: selectedQrFilter === reg.qr_token ? "#f0fdfa" : "#f8fafc",
                      }}
                    >
                      <div className="flex justify-between items-start gap-3">
                        <div style={{ minWidth: 0, flex: 1 }}>
                          <h4 style={{ margin: 0, fontWeight: 700, fontSize: "0.92rem" }}>{reg.item_name}</h4>
                          <div className="flex items-center gap-2 mt-1 flex-wrap">
                            <span className="badge badge-info" style={{ fontSize: "0.65rem" }}>{reg.category}</span>
                            <span style={{ fontSize: "0.7rem", color: "var(--text-muted)" }}>
                              <code>{reg.qr_token}</code> · {reg.scan_count || 0} scan(s)
                            </span>
                          </div>
                          {reg.notes && <p style={{ fontSize: "0.75rem", color: "var(--text-muted)", margin: "6px 0 0" }}>{reg.notes}</p>}
                        </div>
                        <img
                          src={API.getQrPngUrl(reg.qr_token)}
                          alt={`QR for ${reg.item_name}`}
                          style={{ width: 68, height: 68, borderRadius: 8, background: "white", padding: 3, border: "1px solid var(--border)", flexShrink: 0 }}
                        />
                      </div>
                      <div className="flex gap-2 mt-3 flex-wrap">
                        <button
                          onClick={() => setSelectedQrFilter(selectedQrFilter === reg.qr_token ? "all" : reg.qr_token)}
                          className="btn-secondary"
                          style={{ flex: 1, fontSize: "0.72rem", padding: "5px 8px" }}
                        >
                          <i className="fas fa-filter mr-1"></i> {selectedQrFilter === reg.qr_token ? "Showing Logs" : "Filter Logs"}
                        </button>
                        <button
                          type="button"
                          onClick={() => setStickerItem(reg)}
                          className="btn-secondary"
                          style={{ flex: 1, textAlign: "center", fontSize: "0.72rem", padding: "5px 8px" }}
                        >
                          <i className="fas fa-download mr-1"></i> Save QR
                        </button>
                        <button
                          onClick={() => handleDelete(reg.qr_token)}
                          className="btn-danger"
                          style={{ fontSize: "0.72rem", padding: "5px 10px" }}
                        >
                          <i className="fas fa-trash"></i>
                        </button>
                      </div>
                    </div>
                  ))}
                </div>

                {/* Mobile Clean Row Cards */}
                <div className="mobile-only-block space-y-2">
                  {items.map((reg) => {
                    const isOpen = expandedQr === reg.qr_token;
                    return (
                      <div
                        key={reg.qr_token}
                        style={{
                          padding: 12,
                          borderRadius: 14,
                          border: isOpen || selectedQrFilter === reg.qr_token ? "1.5px solid #0f766e" : "1px solid var(--border)",
                          background: "#ffffff",
                        }}
                      >
                        <div
                          onClick={() => setExpandedQr(isOpen ? null : reg.qr_token)}
                          className="flex items-center justify-between gap-3"
                          style={{ cursor: "pointer" }}
                        >
                          <div className="flex items-center gap-3" style={{ minWidth: 0, flex: 1 }}>
                            <div className="mobile-icon-box" style={{ width: 40, height: 40, borderRadius: 10 }}>
                              <i className={
                                reg.category === "Electronics" ? "fas fa-laptop"
                                  : reg.category === "Bottles" ? "fas fa-bottle-water"
                                  : "fas fa-qrcode"
                              }></i>
                            </div>
                            <div style={{ minWidth: 0 }}>
                              <div className="truncate" style={{ fontWeight: 700, fontSize: "0.88rem", color: "var(--text-primary)" }}>{reg.item_name}</div>
                              <div style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>{reg.category}</div>
                            </div>
                          </div>
                          <div className="flex items-center gap-2" style={{ flexShrink: 0 }}>
                            <span style={{
                              display: "inline-flex", alignItems: "center", gap: 4,
                              padding: "4px 9px", borderRadius: 999,
                              background: "#ecfdf5", color: "#0f766e",
                              fontSize: "0.7rem", fontWeight: 700
                            }}>
                              <i className="fas fa-qrcode"></i> QR Active
                            </span>
                            <i className={`fas fa-chevron-${isOpen ? "down" : "right"}`} style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}></i>
                          </div>
                        </div>
                        {isOpen && (
                          <div style={{ marginTop: 12, paddingTop: 12, borderTop: "1px solid var(--border)" }}>
                            <div className="flex items-center gap-3">
                              <img
                                src={API.getQrPngUrl(reg.qr_token)}
                                alt={`QR for ${reg.item_name}`}
                                style={{ width: 64, height: 64, borderRadius: 8, background: "white", padding: 3, border: "1px solid var(--border)", flexShrink: 0 }}
                              />
                              <div style={{ fontSize: "0.74rem", color: "var(--text-muted)" }}>
                                <div>Token: <code>{reg.qr_token}</code></div>
                                <div>Scans: {reg.scan_count || 0}</div>
                                {reg.notes && <div style={{ marginTop: 2 }}>{reg.notes}</div>}
                              </div>
                            </div>
                            <div className="flex gap-2 mt-3">
                              <button
                                onClick={() => setSelectedQrFilter(selectedQrFilter === reg.qr_token ? "all" : reg.qr_token)}
                                className="btn-secondary"
                                style={{ flex: 1, fontSize: "0.72rem", padding: "6px 8px" }}
                              >
                                {selectedQrFilter === reg.qr_token ? "Showing Logs" : "Filter Logs"}
                              </button>
                              <button
                                type="button"
                                onClick={() => setStickerItem(reg)}
                                className="btn-secondary"
                                style={{ flex: 1, textAlign: "center", fontSize: "0.72rem", padding: "6px 8px" }}
                              >
                                Save QR
                              </button>
                              <button
                                onClick={() => handleDelete(reg.qr_token)}
                                className="btn-danger"
                                style={{ fontSize: "0.72rem", padding: "6px 10px" }}
                              >
                                <i className="fas fa-trash"></i>
                              </button>
                            </div>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </>
            )}
          </div>
        </div>
      </div>

      {/* Bottom: Scan Logs Section */}
      <div className="card" style={{ borderRadius: "var(--radius-xl)" }}>
        <div className="card-body" style={{ padding: "var(--space-6)" }}>
          <div className="flex justify-between items-center flex-wrap gap-2 mb-4">
            <h3 style={{ margin: 0, fontSize: "1.05rem", fontWeight: 700 }}>
              <i className="fas fa-history mr-2" style={{ color: "var(--primary)" }}></i>
              QR Scan Logs ({visibleScans.length})
            </h3>
            {selectedQrFilter !== "all" && (
              <span className="badge badge-info">Filtered by token: {selectedQrFilter}</span>
            )}
          </div>

          {visibleScans.length === 0 ? (
            <p style={{ color: "var(--text-muted)", fontSize: "0.84rem", textAlign: "center", padding: "12px 0", margin: 0 }}>
              No QR scans recorded yet. When someone scans your QR tag, their user info, location, and message will appear here.
            </p>
          ) : (
            <div className="overflow-x-auto">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Item</th>
                    <th>Scanned By</th>
                    <th>Location</th>
                    <th>Message</th>
                    <th>Contact</th>
                    <th>Time</th>
                  </tr>
                </thead>
                <tbody>
                  {visibleScans.map((log) => (
                    <tr key={log.id}>
                      <td style={{ fontWeight: 700 }}>{log.item_name}</td>
                      <td>
                        {log.scanner_name ? (
                          <div>
                            <div style={{ fontWeight: 600 }}>{log.scanner_name} ({log.scanner_roll || "N/A"})</div>
                            <div style={{ fontSize: "0.72rem", color: "var(--primary)" }}>{log.scanner_email}</div>
                          </div>
                        ) : (
                          <span style={{ color: "var(--text-muted)" }}>Anonymous / External</span>
                        )}
                      </td>
                      <td>{log.finder_location || "Not specified"}</td>
                      <td>{log.finder_message || "—"}</td>
                      <td>{log.finder_contact || "—"}</td>
                      <td style={{ fontSize: "0.76rem", color: "var(--text-muted)" }}>
                        {new Date(log.created_at * 1000).toLocaleString()}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>

      {/* In-Site QR Scanner Modal (portaled to body to escape parent stacking contexts) */}
      {scannerOpen && createPortal(
        <div className="modal-overlay" onClick={() => { stopCamera(); setScannerOpen(false); }}>
          <div className="modal-card" style={{ maxWidth: 420, background: "#ffffff" }} onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <div>
                <h3>Scan QR Tag</h3>
                <p>Align the QR sticker inside the frame</p>
              </div>
              <button className="modal-close" onClick={() => { stopCamera(); setScannerOpen(false); }}>
                <i className="fas fa-times"></i>
              </button>
            </div>
            <div className="modal-body space-y-4">
              <div className="qr-scanner-frame">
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
                <div style={{
                  position: "absolute",
                  bottom: 10,
                  left: "50%",
                  transform: "translateX(-50%)",
                  padding: "4px 12px",
                  borderRadius: 999,
                  background: "rgba(15, 23, 42, 0.7)",
                  color: "#f8fafc",
                  fontSize: "0.7rem",
                  fontWeight: 600,
                  whiteSpace: "nowrap",
                  backdropFilter: "blur(6px)",
                }}>
                  <i className="fas fa-qrcode mr-1" style={{ color: "#2dd4bf" }}></i>
                  Your campus identity is logged on scan
                </div>
              </div>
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
                  style={{ flex: 1, minWidth: 0 }}
                />
                <button type="submit" className="btn-primary" style={{ padding: "0 16px", background: "#0f766e", flexShrink: 0 }}>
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
        <div className="modal-overlay" onClick={() => setStickerItem(null)}>
          <div className="modal-card" style={{ maxWidth: 420, background: "#ffffff" }} onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <div>
                <h3>Download QR Sticker</h3>
                <p>Choose compact physical dimensions to paste on objects</p>
              </div>
              <button className="modal-close" onClick={() => setStickerItem(null)}>
                <i className="fas fa-times"></i>
              </button>
            </div>
            <div className="modal-body space-y-4">
              <div style={{
                display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center",
                padding: 16, borderRadius: 14, background: "#f8fafc", border: "1px dashed #cbd5e1"
              }}>
                <div style={{
                  padding: 8, background: "#ffffff", border: "1px dashed #94a3b8", borderRadius: 8,
                  textAlign: "center", width: Math.min(180, Math.max(84, stickerMm * 3))
                }}>
                  <img
                    src={API.getQrPngUrl(stickerItem.qr_token)}
                    alt="QR Sticker Preview"
                    style={{ width: "100%", aspectRatio: "1 / 1", display: "block", imageRendering: "pixelated" }}
                  />
                  {includeLabel && (
                    <div className="truncate" style={{ fontSize: "0.66rem", fontWeight: 700, color: "#0f172a", marginTop: 4 }}>
                      Scan if found · {stickerItem.item_name || "404 Found"}
                    </div>
                  )}
                </div>
                <span style={{ fontSize: "0.72rem", color: "var(--text-muted)", marginTop: 8 }}>
                  Print size: <strong>{stickerMm} × {stickerMm} mm</strong> ({(stickerMm / 10).toFixed(1)} cm)
                </span>
              </div>

              <div>
                <label style={{ display: "block", fontSize: "0.75rem", fontWeight: 700, marginBottom: 8 }}>
                  Quick Sticker Size
                </label>
                <div className="grid gap-2" style={{ gridTemplateColumns: "repeat(3, 1fr)" }}>
                  {[
                    { mm: 20, label: "20 mm", sub: "Keys / Buds" },
                    { mm: 25, label: "25 mm", sub: "Bottle / Card" },
                    { mm: 40, label: "40 mm", sub: "Laptop / Bag" },
                  ].map((preset) => (
                    <button
                      key={preset.mm}
                      type="button"
                      onClick={() => setStickerMm(preset.mm)}
                      className={stickerMm === preset.mm ? "btn-primary" : "btn-secondary"}
                      style={{
                        padding: "8px 6px", fontSize: "0.76rem", flexDirection: "column", gap: 2,
                        background: stickerMm === preset.mm ? "#0f766e" : undefined
                      }}
                    >
                      <span>{preset.label}</span>
                      <span style={{ fontSize: "0.62rem", opacity: 0.85 }}>{preset.sub}</span>
                    </button>
                  ))}
                </div>
              </div>

              <div className="flex items-center gap-3">
                <div style={{ flex: 1 }}>
                  <label style={{ display: "block", fontSize: "0.74rem", fontWeight: 700, marginBottom: 4 }}>
                    Custom Width/Height (mm)
                  </label>
                  <input
                    type="number"
                    min="15"
                    max="120"
                    value={stickerMm}
                    onChange={(e) => setStickerMm(Number(e.target.value) || 25)}
                  />
                </div>
                <label className="flex items-center gap-2" style={{ fontSize: "0.78rem", fontWeight: 600, cursor: "pointer", paddingTop: 18 }}>
                  <input
                    type="checkbox"
                    checked={includeLabel}
                    onChange={(e) => setIncludeLabel(e.target.checked)}
                    style={{ width: "auto" }}
                  />
                  Include Label
                </label>
              </div>

              <div className="flex gap-2">
                <button
                  type="button"
                  onClick={downloadSizedSticker}
                  className="btn-primary flex-1"
                  style={{ padding: "10px 14px", background: "#0f766e" }}
                >
                  <i className="fas fa-download mr-1"></i> Download PNG
                </button>
                <button
                  type="button"
                  onClick={printSizedSticker}
                  className="btn-secondary"
                  style={{ padding: "10px 14px" }}
                >
                  <i className="fas fa-print mr-1"></i> Print
                </button>
              </div>
            </div>
          </div>
        </div>,
        document.body
      )}
    </div>
  );
}
