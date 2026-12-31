import { useState, useEffect } from "react";
import { useNavigate } from "react-router-dom";
import API from "../api/apiClient";
import Header from "../components/Header";
import TelegramConnect from "../components/TelegramConnect";
import PageBanner from "../components/PageBanner";

export default function Profile() {
  const navigate = useNavigate();
  const user = API.getCurrentUser() || { name: "Student", email: "", role: "student", roll_number: "N/A" };
  const [stats, setStats] = useState({ reports: 0, qrTags: 0, unreadAlerts: 0 });
  const [loading, setLoading] = useState(true);

  const dashboardPath =
    user.role === "admin" ? "/admin" : user.role === "guard" ? "/guard" : "/";

  useEffect(() => {
    let mounted = true;
    const loadStats = async () => {
      try {
        const emailLower = (user.email || "").trim().toLowerCase();
        const [foundRes, regRes, notifRes] = await Promise.all([
          API.getAllFound().catch(() => ({ items: [] })),
          API.getRegistry().catch(() => ({ items: [] })),
          API.getNotifications().catch(() => ({ notifications: [] })),
        ]);
        if (!mounted) return;
        const myReports = (foundRes.items || []).filter(
          (i) => emailLower && (i.reported_by || "").trim().toLowerCase() === emailLower
        ).length;
        const qrTags = (regRes.items || regRes.belongings || []).length;
        const unreadAlerts = (notifRes.notifications || []).filter((n) => !n.is_read).length;
        setStats({ reports: myReports, qrTags, unreadAlerts });
      } finally {
        if (mounted) setLoading(false);
      }
    };
    loadStats();
    return () => {
      mounted = false;
    };
  }, [user.email]);

  const handleLogout = () => {
    API.logout();
    navigate("/login");
  };

  return (
    <div className="page page-standalone animate-fade-in">
      <Header title="Profile" />

      <main style={{ maxWidth: 680, margin: "0 auto", padding: "14px 14px 40px", width: "100%" }}>
        <PageBanner scene="profile" title="Profile" />
        <div className="flex items-center justify-between mb-3">
          <button
            type="button"
            onClick={() => navigate(dashboardPath)}
            className="btn-secondary"
            style={{ padding: "6px 12px", fontSize: "0.78rem", borderRadius: 10 }}
          >
            <i className="fas fa-arrow-left mr-1"></i>Back to Dashboard
          </button>
          <span
            className="badge"
            style={{
              background: "#e6f4f1",
              color: "#0f766e",
              border: "1px solid #99f6e4",
              fontSize: "0.72rem",
              textTransform: "uppercase",
            }}
          >
            {user.role || "student"}
          </span>
        </div>

        {/* Profile Identity Card */}
        <div className="card mb-3" style={{ borderRadius: 18, padding: "18px" }}>
          <div className="flex items-center gap-4 flex-wrap">
            <div
              style={{
                width: 72,
                height: 72,
                borderRadius: 18,
                background: "linear-gradient(135deg, var(--primary), var(--accent))",
                color: "#ffffff",
                fontWeight: 800,
                fontSize: "1.75rem",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                overflow: "hidden",
                flexShrink: 0,
                boxShadow: "0 8px 20px rgba(15, 118, 110, 0.18)",
              }}
            >
              {user.picture ? (
                <img
                  src={user.picture}
                  alt={user.name || "User"}
                  referrerPolicy="no-referrer"
                  style={{ width: "100%", height: "100%", objectFit: "cover" }}
                  onError={(e) => {
                    e.target.style.display = "none";
                  }}
                />
              ) : (
                (user.name || "U").charAt(0).toUpperCase()
              )}
            </div>

            <div style={{ flex: 1, minWidth: 200 }}>
              <h1
                style={{
                  fontFamily: "'Plus Jakarta Sans', sans-serif",
                  fontSize: "1.45rem",
                  fontWeight: 800,
                  margin: 0,
                  color: "#0f172a",
                }}
              >
                {user.name || "Campus Member"}
              </h1>
              <p style={{ margin: "4px 0 0", fontSize: "0.86rem", color: "#475569" }}>
                {user.email || "No email"}
              </p>
              <div className="flex flex-wrap gap-2 mt-2">
                <span
                  style={{
                    fontSize: "0.74rem",
                    fontWeight: 600,
                    color: "#0f766e",
                    background: "#f0fdfa",
                    border: "1px solid #ccfbf1",
                    padding: "3px 10px",
                    borderRadius: 999,
                  }}
                >
                  <i className="fas fa-id-badge mr-1"></i>
                  Roll / ID: {user.roll_number || "N/A"}
                </span>
                <span
                  style={{
                    fontSize: "0.74rem",
                    fontWeight: 600,
                    color: "#334155",
                    background: "#f8fafc",
                    border: "1px solid #e2e8f0",
                    padding: "3px 10px",
                    borderRadius: 999,
                  }}
                >
                  <i className="fas fa-university mr-1"></i>IIIT-Delhi
                </span>
              </div>
            </div>
          </div>
        </div>

        {/* Activity Stats */}
        <div className="grid gap-3 mb-3" style={{ gridTemplateColumns: "repeat(3, minmax(0, 1fr))" }}>
          <div className="card" style={{ borderRadius: 14, padding: "12px 14px" }}>
            <div style={{ fontSize: "0.7rem", fontWeight: 600, color: "#5f6b7a" }}>My Reports</div>
            <div style={{ fontSize: "1.35rem", fontWeight: 800, color: "#0f172a", marginTop: 2 }}>
              {loading ? "—" : stats.reports}
            </div>
          </div>
          <div className="card" style={{ borderRadius: 14, padding: "12px 14px" }}>
            <div style={{ fontSize: "0.7rem", fontWeight: 600, color: "#5f6b7a" }}>QR Tags</div>
            <div style={{ fontSize: "1.35rem", fontWeight: 800, color: "#0f766e", marginTop: 2 }}>
              {loading ? "—" : stats.qrTags}
            </div>
          </div>
          <div
            className="card"
            onClick={() => navigate("/notifications")}
            style={{ borderRadius: 14, padding: "12px 14px", cursor: "pointer" }}
          >
            <div style={{ fontSize: "0.7rem", fontWeight: 600, color: "#5f6b7a" }}>Alerts</div>
            <div style={{ fontSize: "1.35rem", fontWeight: 800, color: stats.unreadAlerts > 0 ? "#dc2626" : "#0f172a", marginTop: 2 }}>
              {loading ? "—" : stats.unreadAlerts}
            </div>
          </div>
        </div>

        <TelegramConnect />

        {/* Account Actions */}
        <div className="card" style={{ borderRadius: 16, padding: "14px 16px" }}>
          <h3 style={{ margin: "0 0 12px", fontSize: "0.95rem", fontWeight: 700, color: "#0f172a" }}>
            Account &amp; Quick Links
          </h3>
          <div className="space-y-3">
            <button
              type="button"
              onClick={() => navigate("/notifications")}
              className="btn-secondary btn-full"
              style={{ justifyContent: "space-between", padding: "11px 14px", borderRadius: 12 }}
            >
              <span>
                <i className="fas fa-bell mr-2" style={{ color: "#0f766e" }}></i>View Notifications
              </span>
              <i className="fas fa-chevron-right" style={{ fontSize: "0.75rem", color: "#5f6b7a" }}></i>
            </button>

            <button
              type="button"
              onClick={() => navigate(dashboardPath)}
              className="btn-secondary btn-full"
              style={{ justifyContent: "space-between", padding: "11px 14px", borderRadius: 12 }}
            >
              <span>
                <i className="fas fa-compass mr-2" style={{ color: "#0f766e" }}></i>Open Main Dashboard
              </span>
              <i className="fas fa-chevron-right" style={{ fontSize: "0.75rem", color: "#5f6b7a" }}></i>
            </button>

            <button
              type="button"
              onClick={handleLogout}
              className="btn-danger btn-full"
              style={{ justifyContent: "center", padding: "11px 14px", borderRadius: 12 }}
            >
              <i className="fas fa-sign-out-alt mr-2"></i>Sign Out
            </button>
          </div>
        </div>
      </main>
    </div>
  );
}
