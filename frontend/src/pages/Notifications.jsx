import { useState, useEffect } from "react";
import { useNavigate } from "react-router-dom";
import API from "../api/apiClient";
import Header from "../components/Header";
import { useToast } from "../components/ToastContext";

export default function Notifications() {
  const navigate = useNavigate();
  const toast = useToast();
  const user = API.getCurrentUser() || { email: "", role: "student" };
  const currentEmail = (user.email || "").trim().toLowerCase();

  const [notifications, setNotifications] = useState([]);
  const [lostTips, setLostTips] = useState([]);
  const [filter, setFilter] = useState("all");
  const [loading, setLoading] = useState(true);

  const dashboardPath =
    user.role === "admin" ? "/admin" : user.role === "guard" ? "/guard" : "/";

  const loadData = async () => {
    try {
      const [notifRes, tipsRes] = await Promise.all([
        API.getNotifications().catch(() => ({ notifications: [] })),
        API.getLostTips().catch(() => ({ tips: [] })),
      ]);
      setNotifications(notifRes.notifications || []);
      setLostTips(tipsRes.tips || []);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  const unreadCount = notifications.filter((n) => !n.is_read).length;

  const handleMarkRead = async (id) => {
    try {
      await API.markNotificationRead(id);
      setNotifications((prev) => prev.map((n) => (n.id === id ? { ...n, is_read: 1 } : n)));
    } catch {}
  };

  const handleMarkAllRead = async () => {
    const unread = notifications.filter((n) => !n.is_read);
    await Promise.all(unread.map((n) => API.markNotificationRead(n.id).catch(() => {})));
    setNotifications((prev) => prev.map((n) => ({ ...n, is_read: 1 })));
    toast.success("All notifications marked as read");
  };

  const handleDecideTip = async (tipId, decision) => {
    try {
      await API.decideLostTip(tipId, decision);
      toast.success(decision === "accept" ? "Accepted! Open Chat & Support to coordinate." : "Tip dismissed.");
      loadData();
    } catch (err) {
      toast.error(err.message || "Action failed");
    }
  };

  const pendingTips = lostTips.filter(
    (t) => (t.owner_email || "").trim().toLowerCase() === currentEmail && t.status === "pending"
  );

  const visible = notifications.filter((n) => {
    if (filter === "unread") return !n.is_read;
    if (filter === "matches") return (n.title || "").toLowerCase().includes("match");
    if (filter === "updates") return !(n.title || "").toLowerCase().includes("match");
    return true;
  });

  return (
    <div className="page page-standalone animate-fade-in">
      <Header />

      <main style={{ maxWidth: 680, margin: "0 auto", padding: "14px 14px 40px", width: "100%" }}>
        <div className="flex items-center justify-between gap-2 mb-3">
          <button
            type="button"
            onClick={() => navigate(dashboardPath)}
            className="btn-secondary"
            style={{ padding: "6px 12px", fontSize: "0.78rem", borderRadius: 10 }}
          >
            <i className="fas fa-arrow-left mr-1"></i>Back
          </button>

          {unreadCount > 0 && (
            <button
              type="button"
              onClick={handleMarkAllRead}
              className="btn-secondary"
              style={{ padding: "6px 12px", fontSize: "0.76rem", borderRadius: 10, color: "#0f766e" }}
            >
              <i className="fas fa-check-double mr-1"></i>Mark all read ({unreadCount})
            </button>
          )}
        </div>

        <div className="mb-3">
          <h1
            style={{
              fontFamily: "'Plus Jakarta Sans', sans-serif",
              fontSize: "1.35rem",
              fontWeight: 800,
              margin: 0,
              color: "#0f172a",
            }}
          >
            <i className="fas fa-bell mr-2" style={{ color: "#0f766e" }}></i>
            Notifications
          </h1>
          <p style={{ margin: "2px 0 0", fontSize: "0.8rem", color: "#5f6b7a" }}>
            Proactive AI matches, found tips, and claim updates.
          </p>
        </div>

        {/* Filter Pills */}
        <div className="flex flex-wrap gap-1.5 mb-3">
          {[
            { id: "all", label: `All (${notifications.length})` },
            { id: "unread", label: `Unread (${unreadCount})` },
            { id: "matches", label: "Matches" },
            { id: "updates", label: "Updates" },
          ].map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setFilter(tab.id)}
              className={`filter-chip ${filter === tab.id ? "active" : ""}`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        {/* Pending Found Tips */}
        {pendingTips.length > 0 && (
          <div className="card mb-4" style={{ borderRadius: 16, borderColor: "#99f6e4", background: "#f0fdfa", padding: 14 }}>
            <div style={{ fontSize: "0.88rem", fontWeight: 700, color: "#0f766e", marginBottom: 10 }}>
              <i className="fas fa-hand-holding-heart mr-2"></i>
              Found Tips on Your Lost Items ({pendingTips.length})
            </div>
            <div className="space-y-3">
              {pendingTips.map((tip) => (
                <div key={tip.id} style={{ background: "#ffffff", borderRadius: 12, padding: 12, border: "1px solid #ccfbf1" }}>
                  <div className="flex items-start justify-between gap-3">
                    <div style={{ flex: 1, minWidth: 0 }}>
                      <div style={{ fontSize: "0.82rem", fontWeight: 700, color: "#0f172a" }}>
                        {tip.handoff_type === "guard_desk" ? "Dropped at Security Desk" : "Finder wants to connect"}
                      </div>
                      <p style={{ fontSize: "0.78rem", color: "#334155", margin: "4px 0 0" }}>{tip.note}</p>
                    </div>
                    {tip.proof_filename && (
                      <img
                        src={`${API.baseURL}/lost_items/${tip.proof_filename}`}
                        alt="Proof"
                        style={{ width: 56, height: 56, objectFit: "cover", borderRadius: 8, border: "1px solid #e2e8f0" }}
                      />
                    )}
                  </div>
                  <div className="flex gap-2 mt-3">
                    <button
                      type="button"
                      onClick={() => handleDecideTip(tip.id, "accept")}
                      className="btn-primary"
                      style={{ padding: "6px 12px", fontSize: "0.75rem", background: "#0f766e" }}
                    >
                      <i className="fas fa-comments mr-1"></i>Accept &amp; Chat
                    </button>
                    <button
                      type="button"
                      onClick={() => handleDecideTip(tip.id, "dismiss")}
                      className="btn-secondary"
                      style={{ padding: "6px 12px", fontSize: "0.75rem", color: "#dc2626" }}
                    >
                      Dismiss
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Notifications List */}
        {loading ? (
          <div className="card" style={{ borderRadius: 14, padding: 24, textAlign: "center", color: "#5f6b7a", fontSize: "0.84rem" }}>
            Loading notifications...
          </div>
        ) : visible.length === 0 ? (
          <div className="card" style={{ borderRadius: 14, padding: "28px 16px", textAlign: "center", color: "#5f6b7a" }}>
            <i className="fas fa-bell-slash" style={{ fontSize: "1.5rem", color: "#cbd5e1", marginBottom: 8 }}></i>
            <p style={{ margin: "0 0 4px", fontSize: "0.85rem", fontWeight: 600 }}>No notifications here yet.</p>
            <p style={{ margin: "0 0 12px", fontSize: "0.8rem" }}>Alerts appear here when a matching item is found or a handover needs your action.</p>
            <button
              type="button"
              onClick={() => navigate(dashboardPath)}
              className="btn-secondary"
              style={{ padding: "7px 14px", fontSize: "0.8rem" }}
            >
              Back to dashboard
            </button>
          </div>
        ) : (
          <div className="space-y-2.5">
            {visible.map((n) => (
              <div
                key={n.id}
                onClick={() => !n.is_read && handleMarkRead(n.id)}
                style={{
                  padding: "12px 14px",
                  borderRadius: 14,
                  background: n.is_read ? "#ffffff" : "#f0fdfa",
                  border: n.is_read ? "1px solid #e2e8f0" : "1px solid #99f6e4",
                  boxShadow: "0 1px 2px rgba(15, 23, 42, 0.03)",
                  cursor: n.is_read ? "default" : "pointer",
                }}
              >
                <div className="flex items-start justify-between gap-2 mb-1">
                  <span style={{ fontSize: "0.84rem", fontWeight: 700, color: "#0f172a", display: "flex", alignItems: "flex-start", gap: 7, lineHeight: 1.3 }}>
                    {!n.is_read && (
                      <span style={{ width: 7, height: 7, borderRadius: "50%", background: "#0f766e", flexShrink: 0, marginTop: 5 }} />
                    )}
                    <span>{n.title}</span>
                  </span>
                  <span style={{ fontSize: "0.68rem", color: "#5f6b7a", flexShrink: 0, marginTop: 2 }}>
                    {n.created_at ? new Date(n.created_at * 1000).toLocaleDateString() : ""}
                  </span>
                </div>
                <p style={{ margin: 0, fontSize: "0.78rem", color: "#475569", lineHeight: 1.45, paddingLeft: !n.is_read ? 14 : 0 }}>
                  {n.message}
                </p>
              </div>
            ))}
          </div>
        )}
      </main>
    </div>
  );
}
