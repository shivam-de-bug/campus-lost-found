import { useState, useEffect, useRef } from "react";
import { Link, useNavigate } from "react-router-dom";
import API from "../api/apiClient";

// `alerts` and `setAlerts` come from the page, so the bell and the Alerts page always agree.
// On phones the bell is the only way to Alerts: `onOpenAlerts` opens it in place, `alertsOpen` marks the bell.
export default function Header({ title, alerts, setAlerts, onOpenAlerts, alertsOpen = false }) {
  const navigate = useNavigate();
  const [showDropdown, setShowDropdown] = useState(false);
  const [showNotifications, setShowNotifications] = useState(false);
  const menusRef = useRef(null);
  const [scrolled, setScrolled] = useState(false);
  const user = API.getCurrentUser();

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 90);
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  const menuOpen = showDropdown || showNotifications;
  useEffect(() => {
    if (!menuOpen) return undefined;
    const close = () => { setShowDropdown(false); setShowNotifications(false); };
    const onPress = (e) => { if (!menusRef.current?.contains(e.target)) close(); };
    const onKey = (e) => { if (e.key === "Escape") close(); };
    document.addEventListener("pointerdown", onPress);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("pointerdown", onPress);
      document.removeEventListener("keydown", onKey);
    };
  }, [menuOpen]);

  const pageTitle = scrolled && title; // takes the place of the site's name further down a page
  const openAlerts = onOpenAlerts || (() => navigate("/notifications"));
  const unreadCount = alerts.filter((n) => !n.is_read).length;

  const handleMarkRead = async (id) => {
    try {
      await API.markNotificationRead(id);
      setAlerts((prev) => prev.map((n) => (n.id === id ? { ...n, is_read: 1 } : n)));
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
          <img src="/logo-small.webp" alt="404 Found Logo" style={{
            width: 30,
            height: 30,
            borderRadius: 8,
            objectFit: "contain",
          }} />
          <div style={{ minWidth: 0 }}>
            <h1 style={{
              fontFamily: "'Plus Jakarta Sans', sans-serif",
              fontSize: "1.05rem",
              fontWeight: 800,
              lineHeight: 1.2,
              margin: 0,
              color: "var(--text-primary)",
            }}>
              {pageTitle || "404 Found"}
            </h1>
            {!pageTitle && (
              <span style={{ display: "block", fontSize: "0.66rem", lineHeight: 1.3, color: "var(--text-muted)", whiteSpace: "nowrap" }}>IIITD Lost &amp; Found</span>
            )}
          </div>
        </Link>

        {/* User context menu */}
        {user ? (
          <div ref={menusRef} className="flex items-center gap-3" style={{ marginLeft: "auto" }}>
            {/* Notification Bell (opens Alerts on mobile, popover on desktop) */}
            <div className="relative">
              <button
                onClick={() => {
                  if (window.innerWidth < 768) {
                    setShowNotifications(false);
                    setShowDropdown(false);
                    openAlerts();
                    return;
                  }
                  setShowNotifications(!showNotifications);
                  setShowDropdown(false);
                }}
                className="btn-icon"
                aria-label={unreadCount ? `Alerts, ${unreadCount} unread` : "Alerts"}
                aria-current={alertsOpen ? "page" : undefined}
                style={{
                  width: 38,
                  height: 38,
                  borderRadius: 10,
                  background: alertsOpen ? "var(--mint)" : "var(--bg-elevated)",
                  border: "1px solid var(--border)",
                  color: alertsOpen ? "var(--c-green)" : "var(--text-secondary)",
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
                    <span style={{ fontWeight: 700, fontSize: "0.85rem", color: "var(--text-primary)" }}>Alerts</span>
                    <span className="badge badge-primary" style={{ fontSize: "0.6rem" }}>{unreadCount} new</span>
                  </div>
                  <div style={{ display: "flex", flexDirection: "column", gap: "var(--space-2)", maxHeight: 260, overflowY: "auto" }}>
                    {alerts.length === 0 ? (
                      <p style={{ fontSize: "0.75rem", color: "var(--text-muted)", padding: "8px 0", textAlign: "center" }}>
                        No alerts yet
                      </p>
                    ) : alerts.map((n) => (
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
                  <button type="button" className="soft-btn" style={{ width: "100%", marginTop: 10 }} onClick={() => { setShowNotifications(false); openAlerts(); }}>
                    See all alerts
                  </button>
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
              aria-label="Your account"
              data-tooltip={`${user.name} (${user.role})`}
              style={{
                width: 38,
                height: 38,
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
                (user.name || "U").charAt(0).toUpperCase()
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
