import { useState, useEffect } from "react";
import { useParams, Link } from "react-router-dom";
import API from "../api/apiClient";

export default function QrLanding() {
  const { token } = useParams();
  const [item, setItem] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [location, setLocation] = useState("");
  const [message, setMessage] = useState("");
  const [contact, setContact] = useState("");
  const [sent, setSent] = useState(false);
  const [sending, setSending] = useState(false);

  useEffect(() => {
    API.getQrPublicInfo(token)
      .then((data) => {
        setItem(data);
        setLoading(false);
      })
      .catch(() => {
        setError("This QR tag is invalid or has been deactivated by the owner.");
        setLoading(false);
      });
  }, [token]);

  const handleNotify = async (e) => {
    e.preventDefault();
    setSending(true);
    try {
      await API.notifyQrOwner(token, { location, message, contact });
      setSent(true);
    } catch (err) {
      setError(err.message || "Failed to notify owner");
    } finally {
      setSending(false);
    }
  };

  return (
    <div style={{
      minHeight: "100vh",
      width: "100%",
      display: "flex",
      flexDirection: "column",
      justifyContent: "center",
      alignItems: "center",
      padding: "20px 14px",
      background: "#f6f8f9",
      boxSizing: "border-box",
    }}>
      <div className="card" style={{ maxWidth: 460, width: "100%", borderRadius: "var(--radius-2xl)", background: "#ffffff" }}>
        <div className="card-body" style={{ padding: "22px 20px" }}>
          <div style={{ textAlign: "center", marginBottom: "var(--space-5)" }}>
            <span className="badge badge-info" style={{ marginBottom: 8 }}>404 Found · QR Tag Relay</span>
            <h2 style={{ margin: "6px 0 0", fontSize: "1.4rem", fontWeight: 800 }}>Found a Tagged Belonging?</h2>
          </div>

          {loading ? (
            <p style={{ textAlign: "center", color: "var(--text-muted)" }}>Loading item details...</p>
          ) : error ? (
            <div style={{ textAlign: "center" }}>
              <p style={{ color: "var(--danger)", marginBottom: 16 }}>{error}</p>
              <Link to="/login" className="btn-primary">Go to 404 Found</Link>
            </div>
          ) : sent ? (
            <div style={{ textAlign: "center", padding: "var(--space-4) 0" }}>
              <div style={{ fontSize: "2.2rem", color: "var(--success)", marginBottom: 12 }}>
                <i className="fas fa-check-circle"></i>
              </div>
              <h3 style={{ margin: "0 0 8px" }}>Owner Notified!</h3>
              <p style={{ color: "var(--text-muted)", fontSize: "0.9rem", lineHeight: 1.5 }}>
                Thank you for helping return <strong>{item.item_name}</strong>. The owner has been informed of your scan and your campus details so they can coordinate the return.
              </p>
            </div>
          ) : (
            <>
              <div style={{ background: "#f8fafc", border: "1px solid var(--border)", borderRadius: "var(--radius-lg)", padding: 14, marginBottom: "var(--space-5)" }}>
                {item.filename && (
                  <img
                    src={API.getRegistryImageUrl(item.filename)}
                    alt={item.item_name}
                    style={{ width: "100%", maxHeight: 180, objectFit: "cover", borderRadius: "var(--radius-md)", marginBottom: 12 }}
                  />
                )}
                <p style={{ margin: 0, fontWeight: 700, fontSize: "1.05rem" }}>{item.item_name}</p>
                <p style={{ margin: "4px 0 0", fontSize: "0.8rem", color: "var(--text-muted)" }}>
                  Category: {item.category || "Others"}
                </p>
                {item.notes && (
                  <p style={{ margin: "8px 0 0", fontSize: "0.85rem", color: "var(--text-secondary)" }}>{item.notes}</p>
                )}
              </div>

              <form onSubmit={handleNotify} className="space-y-4">
                <div>
                  <label style={{ display: "block", fontSize: "0.75rem", fontWeight: 700, marginBottom: 6 }}>
                    Where did you find it? *
                  </label>
                  <input
                    type="text"
                    required
                    value={location}
                    onChange={(e) => setLocation(e.target.value)}
                    placeholder="e.g. Library 2nd Floor / Guard Desk"
                  />
                </div>
                <div>
                  <label style={{ display: "block", fontSize: "0.75rem", fontWeight: 700, marginBottom: 6 }}>
                    Message for the owner
                  </label>
                  <textarea
                    rows="3"
                    value={message}
                    onChange={(e) => setMessage(e.target.value)}
                    placeholder="e.g. Left it with the Academic Block security guard."
                  />
                </div>
                <div>
                  <label style={{ display: "block", fontSize: "0.75rem", fontWeight: 700, marginBottom: 6 }}>
                    Your Contact (optional)
                  </label>
                  <input
                    type="text"
                    value={contact}
                    onChange={(e) => setContact(e.target.value)}
                    placeholder="Phone or email if you want them to reach back"
                  />
                </div>
                <p style={{ margin: 0, fontSize: "0.75rem", color: "var(--text-muted)", textAlign: "center" }}>
                  Your campus identity is shared with the owner so they know who found the item.
                </p>
                <button type="submit" disabled={sending} className="btn-primary btn-full" style={{ background: "#0f766e", height: 44 }}>
                  {sending ? "Sending Alert..." : "Notify Owner"}
                </button>
              </form>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
