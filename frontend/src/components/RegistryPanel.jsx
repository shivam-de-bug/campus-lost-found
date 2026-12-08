import { useState, useEffect, useRef } from "react";
import { useNavigate } from "react-router-dom";
import API from "../api/apiClient";
import { useToast } from "./ToastContext";

export default function RegistryPanel() {
  const toast = useToast();
  const navigate = useNavigate();
  const [items, setItems] = useState([]);
  const [loading, setLoading] = useState(false);
  const [itemName, setItemName] = useState("");
  const [category, setCategory] = useState("Electronics");
  const [notes, setNotes] = useState("");
  const [file, setFile] = useState(null);
  const [submitting, setSubmitting] = useState(false);

  // Scan Logs Modal
  const [logsItem, setLogsItem] = useState(null);
  const [scanLogs, setScanLogs] = useState([]);
  const [loadingLogs, setLoadingLogs] = useState(false);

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
      setItems(data.items || []);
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

  const handleOpenLogs = async (reg) => {
    setLogsItem(reg);
    setLoadingLogs(true);
    try {
      const res = await API.getRegistryScans(reg.qr_token);
      setScanLogs(res.scans || []);
    } finally {
      setLoadingLogs(false);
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
      await API.registerBelonging(fd);
      toast.success("Item registered & QR sticker generated!");
      setItemName("");
      setNotes("");
      setFile(null);
      loadRegistry();
    } catch (err) {
      toast.error(err.message);
    } finally {
      setSubmitting(false);
    }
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

  return (
    <div className="space-y-6 animate-slide-up">
      <div className="flex justify-between items-start flex-wrap gap-3">
        <div>
          <h2 style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "1.6rem", margin: 0, display: "flex", alignItems: "center", gap: 10 }}>
            <i className="fas fa-qrcode" style={{ color: "var(--primary)" }}></i>
            Belongings Registry &amp; QR Stickers
          </h2>
          <p style={{ color: "var(--text-muted)", fontSize: "0.85rem", marginTop: 4 }}>
            Register your valuable items to get a printable QR sticker, or scan a found item's QR tag in-site.
          </p>
        </div>
        <button onClick={openScanner} className="btn-primary" style={{ padding: "10px 18px", fontSize: "0.84rem" }}>
          <i className="fas fa-camera mr-2"></i> Scan QR Tag
        </button>
      </div>

      {/* 2-Column Register Form + How it Works */}
      <div className="grid gap-5" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))" }}>
        <div className="card" style={{ borderRadius: "var(--radius-xl)" }}>
          <div className="card-body" style={{ padding: "var(--space-6)" }}>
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
                  placeholder="E.g., model, colour, sticker on lid (not shown publicly)"
                  value={notes}
                  onChange={(e) => setNotes(e.target.value)}
                />
              </div>

              {/* Premium File Picker */}
              <div>
                <label style={{ display: "block", fontSize: "0.75rem", fontWeight: 700, marginBottom: 6 }}>Reference Photo (Optional)</label>
                <label style={{ display: "block", cursor: "pointer" }}>
                  <div className="upload-zone" style={{ padding: "14px 16px", borderRadius: 12, display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12 }}>
                    <input type="file" accept="image/*" onChange={(e) => setFile(e.target.files?.[0] || null)} style={{ display: "none" }} />
                    <div className="flex items-center gap-3">
                      <div style={{ width: 34, height: 34, borderRadius: 8, background: "#f0fdfa", color: "#0f766e", display: "flex", alignItems: "center", justifyContent: "center" }}>
                        <i className="fas fa-cloud-arrow-up"></i>
                      </div>
                      <span style={{ fontSize: "0.8rem", fontWeight: 600, color: file ? "#0f766e" : "var(--text-secondary)" }}>
                        {file ? file.name : "Upload reference photo"}
                      </span>
                    </div>
                    <span className="btn-secondary" style={{ padding: "5px 12px", fontSize: "0.74rem", borderRadius: 8 }}>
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

        <div className="card" style={{ borderRadius: "var(--radius-xl)" }}>
          <div className="card-body" style={{ padding: "var(--space-6)" }}>
            <h3 style={{ margin: "0 0 16px", fontSize: "1.05rem", fontWeight: 700 }}>How it Works</h3>
            <div className="space-y-4">
              {[
                { num: 1, title: "Register your item", desc: "Add basic details and an optional reference photo of your belonging." },
                { num: 2, title: "Get a QR sticker", desc: "Download and stick the generated QR code onto your laptop, bottle, or charger." },
                { num: 3, title: "Scan & Track Logs", desc: "When someone scans your QR (in-site or via phone), you get notified and can view full scan logs." },
              ].map((step) => (
                <div key={step.num} className="flex items-start gap-3">
                  <div style={{
                    width: 28, height: 28, borderRadius: "50%", background: "#f0fdfa", color: "#0f766e",
                    fontWeight: 800, fontSize: "0.8rem", display: "flex", alignItems: "center", justifyContent: "center", flexShrink: 0,
                    border: "1px solid #ccfbf1"
                  }}>
                    {step.num}
                  </div>
                  <div>
                    <p style={{ margin: 0, fontWeight: 700, fontSize: "0.88rem" }}>{step.title}</p>
                    <p style={{ margin: "2px 0 0", fontSize: "0.78rem", color: "var(--text-muted)" }}>{step.desc}</p>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Registered Items Grid */}
      {loading ? (
        <p style={{ color: "var(--text-muted)" }}>Loading your registered belongings...</p>
      ) : items.length === 0 ? (
        <div className="card" style={{ padding: "var(--space-6)", textAlign: "center", color: "var(--text-muted)" }}>
          No registered belongings yet. Add your first item above to generate a printable QR tag!
        </div>
      ) : (
        <div className="grid gap-4" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(290px, 1fr))" }}>
          {items.map((reg) => (
            <div key={reg.qr_token} className="card" style={{ borderRadius: "var(--radius-xl)" }}>
              <div className="card-body" style={{ padding: "var(--space-4)" }}>
                <div className="flex justify-between items-start gap-3">
                  <div>
                    <h4 style={{ margin: 0, fontWeight: 700 }}>{reg.item_name}</h4>
                    <span className="badge badge-info" style={{ marginTop: 4 }}>{reg.category}</span>
                    {reg.notes && <p style={{ fontSize: "0.78rem", color: "var(--text-muted)", marginTop: 6 }}>{reg.notes}</p>}
                    <p style={{ fontSize: "0.72rem", color: "var(--text-muted)", marginTop: 6 }}>
                      Token: <code>{reg.qr_token}</code> · Scans: <strong>{reg.scan_count || 0}</strong>
                    </p>
                  </div>
                  <img
                    src={API.getQrPngUrl(reg.qr_token)}
                    alt={`QR for ${reg.item_name}`}
                    style={{ width: 88, height: 88, borderRadius: 8, background: "white", padding: 4, border: "1px solid var(--border)" }}
                  />
                </div>
                <div className="flex gap-2 mt-4 flex-wrap">
                  <button
                    onClick={() => handleOpenLogs(reg)}
                    className="btn-secondary"
                    style={{ flex: 1, fontSize: "0.75rem", padding: "6px 10px" }}
                  >
                    <i className="fas fa-history mr-1"></i> Scan Logs ({reg.scan_count || 0})
                  </button>
                  <a
                    href={API.getQrPngUrl(reg.qr_token)}
                    download={`qr-${reg.qr_token}.png`}
                    className="btn-secondary"
                    style={{ flex: 1, textAlign: "center", fontSize: "0.75rem", padding: "6px 10px" }}
                  >
                    <i className="fas fa-download mr-1"></i> Save QR
                  </a>
                  <button
                    onClick={() => handleDelete(reg.qr_token)}
                    className="btn-danger"
                    style={{ fontSize: "0.75rem", padding: "6px 10px" }}
                  >
                    <i className="fas fa-trash"></i>
                  </button>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* In-Site QR Scanner Modal */}
      {scannerOpen && (
        <div className="modal-overlay" onClick={() => { stopCamera(); setScannerOpen(false); }}>
          <div className="modal-card" style={{ maxWidth: 460 }} onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <div>
                <h3>In-Site QR Scanner</h3>
                <p>Your campus identity will be logged to help the owner</p>
              </div>
              <button className="modal-close" onClick={() => { stopCamera(); setScannerOpen(false); }}>
                <i className="fas fa-times"></i>
              </button>
            </div>
            <div className="modal-body space-y-4">
              <video ref={videoRef} style={{ width: "100%", borderRadius: 12, background: "#0f172a", maxHeight: 240, objectFit: "cover" }} muted playsInline />
              {cameraError && <p style={{ fontSize: "0.78rem", color: "var(--warning)", margin: 0 }}>{cameraError}</p>}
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
                  style={{ flex: 1 }}
                />
                <button type="submit" className="btn-primary" style={{ padding: "0 16px" }}>Open</button>
              </form>
            </div>
          </div>
        </div>
      )}

      {/* QR Scan Logs Modal */}
      {logsItem && (
        <div className="modal-overlay" onClick={() => setLogsItem(null)}>
          <div className="modal-card" style={{ maxWidth: 520 }} onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <div>
                <h3>Scan Logs: {logsItem.item_name}</h3>
                <p>History of everyone who scanned this QR tag</p>
              </div>
              <button className="modal-close" onClick={() => setLogsItem(null)}>
                <i className="fas fa-times"></i>
              </button>
            </div>
            <div className="modal-body">
              {loadingLogs ? (
                <p style={{ color: "var(--text-muted)" }}>Loading scan logs...</p>
              ) : scanLogs.length === 0 ? (
                <p style={{ color: "var(--text-muted)", textAlign: "center", padding: "16px 0" }}>
                  No scans recorded for this QR sticker yet.
                </p>
              ) : (
                <div className="space-y-3">
                  {scanLogs.map((log) => (
                    <div key={log.id} style={{ padding: 12, borderRadius: 10, border: "1px solid var(--border)", background: "#f8fafc" }}>
                      <div className="flex justify-between items-center">
                        <strong style={{ fontSize: "0.84rem" }}>
                          {log.scanner_name ? `${log.scanner_name} (${log.scanner_roll || "N/A"})` : "Anonymous / External Scan"}
                        </strong>
                        <span style={{ fontSize: "0.7rem", color: "var(--text-muted)" }}>
                          {new Date(log.created_at * 1000).toLocaleString()}
                        </span>
                      </div>
                      {log.scanner_email && (
                        <p style={{ margin: "2px 0 0", fontSize: "0.75rem", color: "var(--primary)" }}>{log.scanner_email}</p>
                      )}
                      <p style={{ margin: "6px 0 0", fontSize: "0.8rem" }}>
                        <strong>Location:</strong> {log.finder_location || "Not specified"}
                      </p>
                      {log.finder_message && (
                        <p style={{ margin: "2px 0 0", fontSize: "0.8rem", color: "var(--text-secondary)" }}>
                          <strong>Message:</strong> {log.finder_message}
                        </p>
                      )}
                      {log.finder_contact && (
                        <p style={{ margin: "2px 0 0", fontSize: "0.75rem", color: "var(--text-muted)" }}>
                          <strong>Contact:</strong> {log.finder_contact}
                        </p>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
