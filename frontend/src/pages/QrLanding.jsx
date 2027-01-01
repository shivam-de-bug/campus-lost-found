import { useState, useEffect } from "react";
import { useParams, Link } from "react-router-dom";
import API from "../api/apiClient";
import PageBanner from "../components/PageBanner";
import Form, { FieldNote, SubmitButton } from "../components/Form";
import { useToast } from "../components/ToastContext";
import PlaceInput from "../components/PlaceInput";

export default function QrLanding() {
  const { token } = useParams();
  const toast = useToast();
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
      .catch((err) => {
        setError(/not found/i.test(err.message)
          ? "This tag does not exist, or its owner removed it."
          : "Could not load this tag. Check your connection and reload the page.");
        setLoading(false);
      });
  }, [token]);

  const handleNotify = async (e) => {
    e.preventDefault();
    toast.clear();
    setSending(true);
    try {
      await API.notifyQrOwner(token, { location, message, contact });
      setSent(true);
    } catch (err) {
      toast.failed("Could not notify the owner", err); // the form stays as it was filled in
    } finally {
      setSending(false);
    }
  };

  return (
    <div className="min-h-screen" style={{
      width: "100%",
      display: "flex",
      flexDirection: "column",
      alignItems: "center",
      padding: "14px 14px 40px",
      boxSizing: "border-box",
    }}>
      <PageBanner scene="scan" as="h1" title="Found a Tagged Belonging?" />
      <div className="card" style={{ maxWidth: 460, width: "100%", borderRadius: "var(--radius-2xl)", background: "var(--c-surface)" }}>
        <div className="card-body" style={{ padding: "22px 20px" }}>
          {loading ? (
            <p style={{ textAlign: "center", color: "var(--text-muted)" }}>Loading item details...</p>
          ) : error ? (
            <div style={{ textAlign: "center" }}>
              <p style={{ color: "var(--c-red)", marginBottom: 16 }}>{error}</p>
              <Link to="/" className="btn-primary" style={{ textDecoration: "none" }}>Go to 404 Found</Link>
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
              <Link to="/" className="btn-primary" style={{ marginTop: 16, textDecoration: "none" }}>Go to 404 Found</Link>
            </div>
          ) : (
            <>
              <div style={{ background: "var(--c-soft)", border: "1px solid var(--border)", borderRadius: "var(--radius-lg)", padding: 14, marginBottom: "var(--space-5)" }}>
                {item.filename && (
                  <img
                    src={API.getRegistryImageUrl(item.filename)}
                    alt={item.item_name}
                    style={{ width: "100%", maxHeight: 220, objectFit: "contain", borderRadius: "var(--radius-md)", marginBottom: 12 }}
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

              {item.owner_told && (
                <p style={{ margin: "0 0 18px", padding: "10px 14px", borderRadius: 12, background: "var(--c-mint)", color: "var(--c-ink)", fontSize: "0.8125rem", lineHeight: 1.45 }}>
                  We told the owner that you scanned this tag. Add where you found it so they can get it back.
                </p>
              )}

              <Form onSubmit={handleNotify} className="space-y-4">
                <div>
                  <label style={{ display: "block", fontSize: "0.75rem", fontWeight: 700, marginBottom: 6 }}>
                    Where did you find it? *
                  </label>
                  <PlaceInput
                    name="location"
                    title="Where you found it"
                    required
                    value={location}
                    onChange={setLocation}
                    placeholder="e.g. Library 2nd Floor / Guard Desk"
                  />
                  <FieldNote name="location">Say where you found it</FieldNote>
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
                    placeholder="Phone number or email"
                  />
                </div>
                <p style={{ margin: 0, fontSize: "0.75rem", color: "var(--text-muted)", textAlign: "center" }}>
                  Your campus identity is shared with the owner so they know who found the item.
                </p>
                <SubmitButton disabled={sending} className="btn-primary btn-full" style={{ background: "#047857", height: 44 }}>
                  {sending ? "Sending Alert..." : "Notify Owner"}
                </SubmitButton>
              </Form>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
