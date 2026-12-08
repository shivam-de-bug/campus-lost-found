import { useState, useEffect, useRef } from "react";
import { Link, useNavigate } from "react-router-dom";
import API from "../api/apiClient";

export default function Header({ onGlobalSearch }) {
  const navigate = useNavigate();
  const [showDropdown, setShowDropdown] = useState(false);
  const [showNotifications, setShowNotifications] = useState(false);
  const [notifications, setNotifications] = useState([]);
  const [globalQ, setGlobalQ] = useState("");
  const searchInputRef = useRef(null);
  const user = API.getCurrentUser();

  useEffect(() => {
    if (user) {
      API.getNotifications()
        .then((d) => setNotifications(d.notifications || []))
        .catch(() => {});
    }
  }, []);

  useEffect(() => {
    if (!onGlobalSearch) return;
    const onKey = (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        searchInputRef.current?.focus();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onGlobalSearch]);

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
            404 Found
          </h1>
        </Link>

        {/* Global Search Bar (Desktop) */}
        {onGlobalSearch && (
          <form
            onSubmit={(e) => {
              e.preventDefault();
              if (globalQ.trim()) onGlobalSearch(globalQ.trim());
            }}
            className="sm-hidden"
            style={{
              flex: 1,
              maxWidth: 420,
              margin: "0 20px",
              display: "flex",
              alignItems: "center",
              background: "#f8fafc",
              border: "1px solid var(--border)",
              borderRadius: 10,
              padding: "4px 10px",
              gap: 8,
            }}
          >
            <i className="fas fa-search" style={{ color: "var(--text-muted)", fontSize: "0.8rem" }}></i>
            <input
              ref={searchInputRef}
              type="text"
              placeholder="Search items, categories, or locations..."
              value={globalQ}
              onChange={(e) => setGlobalQ(e.target.value)}
              style={{ border: "none", background: "transparent", padding: "4px 0", fontSize: "0.8rem", boxShadow: "none", flex: 1 }}
            />
            <span style={{ fontSize: "0.65rem", color: "var(--text-muted)", background: "#ffffff", border: "1px solid var(--border)", padding: "2px 6px", borderRadius: 5, fontWeight: 600 }}>
              Ctrl K
            </span>
          </form>
        )}

        {/* User context menu */}
        {user ? (
          <div className="flex items-center gap-3">
            {/* Notification Bell */}
            <div className="relative">
              <button
                onClick={() => { setShowNotifications(!showNotifications); setShowDropdown(false); }}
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

            {/* User Dropdown */}
            <div className="relative">
            <div
              onClick={() => setShowDropdown(!showDropdown)}
              className="flex items-center gap-3 cursor-pointer select-none"
              style={{
                background: "var(--bg-elevated)",
                border: "1px solid var(--border)",
                padding: "4px 10px",
                borderRadius: 10,
                transition: "all var(--transition-fast)",
              }}
            >
              {/* User avatar */}
              <div style={{
                width: 26,
                height: 26,
                borderRadius: 8,
                background: "linear-gradient(135deg, var(--primary), #2563eb)",
                color: "white",
                fontWeight: 700,
                fontSize: "0.78rem",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
              }}>
                {user.name.charAt(0).toUpperCase()}
              </div>

              <div className="sm-hidden">
                <span style={{ fontWeight: 700, color: "var(--text-primary)", fontSize: "0.85rem", display: "block", lineHeight: 1.2 }}>
                  {user.name}
                </span>
                <span style={{ fontSize: "0.6rem", color: "var(--text-muted)", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.05em", display: "block", marginTop: 2 }}>
                  {user.role === "student" ? `Student • ${user.roll_number}` : user.role}
                </span>
              </div>

              <span style={{ color: "var(--text-muted)", fontSize: "0.7rem" }}>
                <i className={`fas fa-chevron-${showDropdown ? "up" : "down"}`}></i>
              </span>
            </div>

            {/* Dropdown Menu */}
            {showDropdown && (
              <div className="dropdown">
                <div style={{ padding: "var(--space-3) var(--space-4)", borderBottom: "1px solid var(--border)" }}>
                  <p style={{ fontWeight: 700, color: "var(--text-primary)", fontSize: "0.85rem" }}>{user.name}</p>
                  <p style={{ color: "var(--text-muted)", fontSize: "0.7rem", marginTop: 2 }}>{user.email}</p>
                </div>

                <div style={{ padding: "var(--space-1)" }}>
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
