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
    <div className="space-y-6">
      <div className="card" style={{ borderRadius: "var(--radius-xl)" }}>
        <div className="card-body" style={{ padding: "var(--space-5)" }}>
          <h3 style={{ margin: "0 0 6px", fontSize: "1.1rem", fontWeight: 800 }}>
            <i className="fas fa-qrcode" style={{ color: "var(--primary-light)", marginRight: 8 }}></i>
            Belongings Registry & QR Stickers
          </h3>
          <p style={{ margin: "0 0 16px", fontSize: "0.8rem", color: "var(--text-muted)" }}>
            Register valuables (laptop, bottle, charger, ID card) to get a printable QR sticker. Finders can notify you anonymously, and newly found items are matched against your registry automatically.
          </p>

          <form onSubmit={handleRegister} className="grid gap-3" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(200px, 1fr))" }}>
            <input
              type="text"
              placeholder="Item Name (e.g. MacBook Pro 14)"
              value={itemName}
              onChange={(e) => setItemName(e.target.value)}
              required
            />
            <select value={category} onChange={(e) => setCategory(e.target.value)}>
              <option>Electronics</option>
              <option>Bottles</option>
              <option>ID Cards</option>
              <option>Bags</option>
              <option>Books</option>
              <option>Accessories</option>
              <option>Others</option>
            </select>
            <input
              type="text"
              placeholder="Optional notes (e.g. sticker on lid)"
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
            />
            <input
              type="file"
              accept="image/*"
              onChange={(e) => setFile(e.target.files?.[0] || null)}
            />
            <button type="submit" disabled={submitting} className="btn-primary">
              {submitting ? "Generating QR..." : "Register & Get QR"}
            </button>
          </form>
        </div>
      </div>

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
                    style={{ width: 88, height: 88, borderRadius: 8, background: "white", padding: 4 }}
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
