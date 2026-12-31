import { useState, useEffect } from "react";
import { Link, useNavigate } from "react-router-dom";
import API from "../api/apiClient";

export default function Header({ title }) {
  const navigate = useNavigate();
  const [showDropdown, setShowDropdown] = useState(false);
  const [showNotifications, setShowNotifications] = useState(false);
  const [notifications, setNotifications] = useState([]);
  const [scrolled, setScrolled] = useState(false);
  const user = API.getCurrentUser();

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 90);
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  useEffect(() => {
    if (user) {
      API.getNotifications()
        .then((d) => setNotifications(d.notifications || []))
        .catch(() => {});
    }
  }, []);

  const unreadCount = notifications.filter((n) => !n.is_read).length;

  const handleMarkRead = async (id) => {
    try {
      await API.markNotificationRead(id);
      setNotifications((prev) => prev.map((n) => (n.id === id ? { ...n, is_read: 1 } : n)));
    } catch {}
  };

  const handleLogout = () => {
    API.logout();
    navigate("/login");
  };

  const getDashboardLink = () => {
    if (!user) return "/";
    if (user.role === "admin") return "/admin";
    if (user.role === "guard") return "/guard";
    return "/";
  };

  return (
    <header className="app-header">
      <div className="app-header-inner">
        {/* Brand logo (shown on mobile/tablet; desktop uses left sidebar brand) */}
        <Link to={getDashboardLink()} className="flex items-center gap-2 no-underline header-brand-mobile" style={{ textDecoration: "none" }}>
          <img src="/logo.png" alt="404 Found Logo" style={{
            width: 30,
            height: 30,
            borderRadius: 8,
            objectFit: "contain",
          }} />
          <h1 style={{
            fontFamily: "'Plus Jakarta Sans', sans-serif",
            fontSize: "1.05rem",
            fontWeight: 800,
            margin: 0,
            color: "var(--text-primary)",
          }}>
            {(scrolled && title) || "404 Found"}
          </h1>
        </Link>

        {/* User context menu */}
        {user ? (
          <div className="flex items-center gap-3" style={{ marginLeft: "auto" }}>
            {/* Notification Bell (opens /notifications page on mobile, popover on desktop) */}
            <div className="relative">
              <button
                onClick={() => {
                  if (window.innerWidth < 768) {
                    setShowNotifications(false);
                    setShowDropdown(false);
                    navigate("/notifications");
                    return;
                  }
                  setShowNotifications(!showNotifications);
                  setShowDropdown(false);
                }}
                className="btn-icon"
                style={{
                  width: 32,
                  height: 32,
                  borderRadius: 10,
                  background: "var(--bg-elevated)",
                  border: "1px solid var(--border)",
                  color: "var(--text-secondary)",
                  position: "relative",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                }}
              >
                <i className="fas fa-bell"></i>
                {unreadCount > 0 && (
                  <span style={{
                    position: "absolute",
                    top: 6,
                    right: 6,
                    width: 8,
                    height: 8,
                    background: "var(--danger)",
                    borderRadius: "50%",
                    boxShadow: "0 0 0 2px var(--bg-surface)",
                  }}></span>
                )}
              </button>

              {/* Notifications Popover Dropdown */}
              {showNotifications && (
                <div className="dropdown notification-dropdown">
                  <div style={{ padding: "0 0 var(--space-2) 0", borderBottom: "1px solid var(--border)", display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "var(--space-2)" }}>
                    <span style={{ fontWeight: 700, fontSize: "0.85rem", color: "var(--text-primary)" }}>Notifications</span>
                    <span className="badge badge-primary" style={{ fontSize: "0.6rem" }}>{unreadCount} New</span>
                  </div>
                  <div style={{ display: "flex", flexDirection: "column", gap: "var(--space-2)", maxHeight: 260, overflowY: "auto" }}>
                    {notifications.length === 0 ? (
                      <p style={{ fontSize: "0.75rem", color: "var(--text-muted)", padding: "8px 0", textAlign: "center" }}>
                        No proactive alerts yet.
                      </p>
                    ) : notifications.map((n) => (
                      <div
                        key={n.id}
                        onClick={() => !n.is_read && handleMarkRead(n.id)}
                        style={{
                          padding: "var(--space-2) var(--space-3)",
                          background: n.is_read ? "transparent" : "var(--primary-subtle)",
                          borderRadius: "var(--radius-lg)",
                          border: "1px solid var(--border-subtle)",
                          textAlign: "left",
                          cursor: n.is_read ? "default" : "pointer",
                        }}
                      >
                        <div className="flex justify-between items-center" style={{ marginBottom: 4 }}>
                          <span style={{ fontSize: "0.75rem", fontWeight: 700, color: "var(--text-primary)" }}>{n.title}</span>
                          <span style={{ fontSize: "0.6rem", color: "var(--text-muted)" }}>
                            {n.created_at ? new Date(n.created_at * 1000).toLocaleDateString() : ""}
                          </span>
                        </div>
                        <p style={{ fontSize: "0.7rem", color: "var(--text-secondary)", margin: 0, lineHeight: 1.3 }}>{n.message}</p>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>

            {/* User Avatar (opens /profile on mobile, dropdown with My Profile on desktop) */}
            <div className="relative">
            <button
              type="button"
              onClick={() => {
                if (window.innerWidth < 768) {
                  setShowDropdown(false);
                  setShowNotifications(false);
                  navigate("/profile");
                  return;
                }
                setShowDropdown(!showDropdown);
                setShowNotifications(false);
              }}
              data-tooltip={`${user.name} (${user.role})`}
              style={{
                width: 34,
                height: 34,
                borderRadius: 10,
                background: "linear-gradient(135deg, var(--primary), var(--accent))",
                color: "white",
                fontWeight: 700,
                fontSize: "0.85rem",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                border: "none",
                cursor: "pointer",
                overflow: "hidden",
                padding: 0,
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
                user.name.charAt(0).toUpperCase()
              )}
            </button>

            {/* Dropdown Menu */}
            {showDropdown && (
              <div className="dropdown">
                <div style={{ padding: "var(--space-3) var(--space-4)", borderBottom: "1px solid var(--border)" }}>
                  <p style={{ fontWeight: 700, color: "var(--text-primary)", fontSize: "0.85rem" }}>{user.name}</p>
                  <p style={{ color: "var(--text-muted)", fontSize: "0.7rem", marginTop: 2 }}>{user.email}</p>
                </div>

                <div style={{ padding: "var(--space-1)" }}>
                  <Link
                    to="/profile"
                    onClick={() => setShowDropdown(false)}
                    className="dropdown-item"
                  >
                    <i className="fas fa-user-circle" style={{ width: 16 }}></i>My Profile
                  </Link>
                  {user.role !== "student" && (
                    <Link
                      to={getDashboardLink()}
                      onClick={() => setShowDropdown(false)}
                      className="dropdown-item"
                    >
                      <i className="fas fa-gauge" style={{ width: 16 }}></i>My Dashboard
                    </Link>
                  )}

                  <div className="dropdown-divider"></div>

                  <button
                    onClick={() => {
                      setShowDropdown(false);
                      handleLogout();
                    }}
                    className="dropdown-item dropdown-item-danger"
                  >
                    <i className="fas fa-sign-out-alt" style={{ width: 16 }}></i>Sign Out
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      ) : (
          <Link
            to="/login"
            className="btn-primary"
            style={{ textDecoration: "none", fontSize: "0.85rem", padding: "8px 20px" }}
          >
            Access Platform
          </Link>
        )}
      </div>
    </header>
  );
}
