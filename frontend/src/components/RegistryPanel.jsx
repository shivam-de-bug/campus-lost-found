import { useState, useEffect } from "react";
import API from "../api/apiClient";
import { useToast } from "./ToastContext";

export default function RegistryPanel() {
  const toast = useToast();
  const [items, setItems] = useState([]);
  const [loading, setLoading] = useState(false);
  const [itemName, setItemName] = useState("");
  const [category, setCategory] = useState("Electronics");
  const [notes, setNotes] = useState("");
  const [file, setFile] = useState(null);
  const [submitting, setSubmitting] = useState(false);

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
  }, []);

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
      <div>
        <h2 style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "1.6rem", margin: 0, display: "flex", alignItems: "center", gap: 10 }}>
          <i className="fas fa-qrcode" style={{ color: "var(--primary)" }}></i>
          Belongings Registry &amp; QR Stickers
        </h2>
        <p style={{ color: "var(--text-muted)", fontSize: "0.85rem", marginTop: 4 }}>
          Register your valuable items (laptop, bottle, ID card, etc.) to get a printable QR sticker. If found, others can scan the QR and notify you anonymously.
        </p>
      </div>

      {/* 2-Column Register Form + How it Works */}
      <div className="grid gap-5" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))" }}>
        <div className="card" style={{ borderRadius: "var(--radius-xl)" }}>
          <div className="card-body" style={{ padding: "var(--space-6)" }}>
            <h3 style={{ margin: "0 0 16px", fontSize: "1.05rem", fontWeight: 700 }}>Register a Belonging</h3>
            <form onSubmit={handleRegister} className="space-y-4">
              <div className="grid gap-3" style={{ gridTemplateColumns: "1fr 1fr" }}>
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
              <div>
                <label style={{ display: "block", fontSize: "0.75rem", fontWeight: 700, marginBottom: 6 }}>Reference Photo (Optional)</label>
                <input type="file" accept="image/*" onChange={(e) => setFile(e.target.files?.[0] || null)} />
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
                { num: 3, title: "Get notified anonymously", desc: "If someone finds it and scans the QR, you're alerted immediately without exposing your contact details." },
              ].map((step) => (
                <div key={step.num} className="flex items-start gap-3">
                  <div style={{
                    width: 28, height: 28, borderRadius: "50%", background: "#eff6ff", color: "#1d4ed8",
                    fontWeight: 800, fontSize: "0.8rem", display: "flex", alignItems: "center", justifyContent: "center", flexShrink: 0,
                    border: "1px solid #dbeafe"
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
        <div className="grid gap-4" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(280px, 1fr))" }}>
          {items.map((reg) => (
            <div key={reg.qr_token} className="card" style={{ borderRadius: "var(--radius-xl)" }}>
              <div className="card-body" style={{ padding: "var(--space-4)" }}>
                <div className="flex justify-between items-start gap-3">
                  <div>
                    <h4 style={{ margin: 0, fontWeight: 700 }}>{reg.item_name}</h4>
                    <span className="badge badge-info" style={{ marginTop: 4 }}>{reg.category}</span>
                    {reg.notes && <p style={{ fontSize: "0.78rem", color: "var(--text-muted)", marginTop: 6 }}>{reg.notes}</p>}
                    <p style={{ fontSize: "0.72rem", color: "var(--text-muted)", marginTop: 6 }}>
                      QR Scans: <strong>{reg.scan_count || 0}</strong>
                    </p>
                  </div>
                  <img
                    src={API.getQrPngUrl(reg.qr_token)}
                    alt={`QR for ${reg.item_name}`}
                    style={{ width: 88, height: 88, borderRadius: 8, background: "white", padding: 4, border: "1px solid var(--border)" }}
                  />
                </div>
                <div className="flex gap-2 mt-4">
                  <a
                    href={API.getQrPngUrl(reg.qr_token)}
                    download={`qr-${reg.qr_token}.png`}
                    className="btn-secondary"
                    style={{ flex: 1, textAlign: "center", fontSize: "0.78rem", padding: "6px 10px" }}
                  >
                    <i className="fas fa-download"></i> Print / Save QR
                  </a>
                  <button
                    onClick={() => handleDelete(reg.qr_token)}
                    className="btn-danger"
                    style={{ fontSize: "0.78rem", padding: "6px 10px" }}
                  >
                    <i className="fas fa-trash"></i>
                  </button>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
