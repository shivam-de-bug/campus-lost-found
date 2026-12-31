import { useNavigate } from "react-router-dom";
import API from "../api/apiClient";
import useInstall from "../utils/useInstall";
import { closeSmoothly } from "../utils/motion";
import {
  AiIcon, BellIcon, ChatIcon, CollapseLeftIcon, DownloadIcon, ExpandRightIcon, FileTextIcon, HomeIcon, MoreHorizontalIcon, PlusCircleIcon, QrIcon,
} from "./Icons";

// The student menu: at the side on laptops, at the bottom on phones, where `showMore` opens the rest.
export default function StudentMenu({ active, onGo, unread, collapsed, onCollapse, showMore, onMore }) {
  const navigate = useNavigate();
  const user = API.getCurrentUser() || { name: "Demo Student", roll_number: "2023504" };
  const [install] = useInstall();
  const closeMore = () => closeSmoothly(".mobile-more-popover", () => onMore(false));

  return (
    <nav className={`bottom-nav ${collapsed ? "collapsed" : ""}`}>
      <div className="sidebar-brand" style={{ alignItems: "center", justifyContent: "space-between", gap: 8 }}>
        <div className="flex items-center gap-2">
          <img src="/logo.png" alt="404 Found" style={{ width: 32, height: 32, borderRadius: 8, objectFit: "contain", flexShrink: 0 }} />
          <div className="sidebar-brand-text">
            <h1 style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "1.02rem", fontWeight: 800, margin: 0, color: "#0f172a" }}>
              404 Found
            </h1>
            <span style={{ fontSize: "0.66rem", color: "var(--text-muted)", display: "block" }}>IIITD Lost &amp; Found</span>
          </div>
        </div>
        <button
          type="button"
          onClick={onCollapse}
          title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          style={{
            width: 36, height: 36, borderRadius: 10, border: "1px solid var(--border)",
            background: "#f8fafc", color: "var(--text-secondary)", cursor: "pointer",
            display: "flex", alignItems: "center", justifyContent: "center", flexShrink: 0
          }}
        >
          {collapsed ? <ExpandRightIcon /> : <CollapseLeftIcon />}
        </button>
      </div>

      <div className="sidebar-nav-links">
        <button onClick={() => onGo("home")} data-tooltip="Browse Items" className={`nav-item ${active === "home" || active === "found" ? "active" : ""}`}>
          <HomeIcon />
          <span className="nav-label-desktop">Browse Items</span>
          <span className="nav-label-mobile">Browse</span>
        </button>
        <button onClick={() => onGo("lost")} data-tooltip="AI Search" className={`nav-item ${active === "lost" ? "active" : ""}`}>
          <AiIcon />
          <span>AI Search</span>
        </button>
        <button onClick={() => onGo("report")} data-tooltip="Report Item" className={`nav-item ${active === "report" ? "active" : ""}`}>
          <PlusCircleIcon />
          <span className="nav-label-desktop">Report Item</span>
          <span className="nav-label-mobile">Report</span>
        </button>
        <button onClick={() => onGo("chat")} data-tooltip="Chat & Support" className={`nav-item ${active === "chat" ? "active" : ""}`}>
          <ChatIcon />
          <span className="nav-label-desktop">Chat &amp; Support</span>
          <span className="nav-label-mobile">Chat</span>
        </button>
        <button onClick={() => onGo("registry")} data-tooltip="QR Registry" className={`nav-item nav-desktop-only ${active === "registry" ? "active" : ""}`}>
          <QrIcon /><span>QR Registry</span>
        </button>
        <button onClick={() => onGo("alerts")} data-tooltip="Alerts" className={`nav-item nav-desktop-only ${active === "alerts" ? "active" : ""}`} style={{ position: "relative" }}>
          <BellIcon /><span>Alerts</span>
          {unread > 0 && (
            <span style={{
              marginLeft: "auto",
              fontSize: "0.65rem",
              fontWeight: 700,
              padding: "1px 6px",
              borderRadius: 999,
              background: "#f0fdfa",
              color: "#047857",
            }}>
              {unread}
            </span>
          )}
        </button>
        <button onClick={() => onGo("my-reports")} data-tooltip="My Reports" className={`nav-item nav-desktop-only ${active === "my-reports" ? "active" : ""}`}>
          <FileTextIcon /><span>My Reports</span>
        </button>

        {/* Mobile "More" button */}
        <button
          type="button"
          onClick={() => (showMore ? closeMore() : onMore(true))}
          aria-label="More options"
          className={`nav-item nav-mobile-only ${showMore || ["registry", "my-reports"].includes(active) ? "active" : ""}`}
          style={{ position: "relative" }}
        >
          <MoreHorizontalIcon />
          <span>More</span>
        </button>
      </div>

      {/* Mobile "More" Popover Menu */}
      {showMore && (
        <>
          <div className="mobile-more-backdrop" onClick={closeMore} />
          <div className="mobile-more-popover" role="menu">
            <button
              type="button"
              onClick={() => { onGo("registry"); onMore(false); }}
              className={`mobile-more-item ${active === "registry" ? "active" : ""}`}
            >
              <QrIcon />
              <span>QR Registry</span>
            </button>
            <button
              type="button"
              onClick={() => { onGo("my-reports"); onMore(false); }}
              className={`mobile-more-item ${active === "my-reports" ? "active" : ""}`}
            >
              <FileTextIcon />
              <span>My Reports</span>
            </button>
            {install && (
              <button type="button" className="mobile-more-item" onClick={() => { onMore(false); install(); }}>
                <DownloadIcon />
                <span>Install app</span>
              </button>
            )}
          </div>
        </>
      )}

      <div className="sidebar-user">
        <div style={{ padding: "4px 6px" }}>
          <img
            src="/campus-sketch.png"
            alt="IIIT Delhi Campus"
            style={{ width: "100%", height: "auto", objectFit: "contain", marginBottom: 6, opacity: 0.92 }}
          />
          <div style={{ fontSize: "0.76rem", fontWeight: 700, color: "var(--text-primary)" }}>IIIT Delhi</div>
          <div style={{ fontSize: "0.66rem", color: "var(--text-muted)", marginBottom: 10 }}>Campus Lost &amp; Found</div>
        </div>

        <div style={{
          display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8,
          paddingTop: 10, borderTop: "1px solid var(--border)"
        }}>
          <div
            className="flex items-center gap-2"
            style={{ minWidth: 0, cursor: "pointer" }}
            onClick={() => navigate("/profile")}
            data-tooltip="View Profile"
          >
            <div style={{
              width: 30, height: 30, borderRadius: 8,
              background: "linear-gradient(135deg, var(--primary), var(--accent))",
              color: "#ffffff", fontWeight: 700, fontSize: "0.78rem",
              display: "flex", alignItems: "center", justifyContent: "center",
              flexShrink: 0, overflow: "hidden"
            }}>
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
            <div style={{ minWidth: 0 }}>
              <div style={{ fontSize: "0.76rem", fontWeight: 700, color: "var(--text-primary)" }} className="truncate">
                {user.name || "Student"}
              </div>
              <div style={{ fontSize: "0.64rem", color: "var(--text-muted)" }}>
                {user.roll_number || "IIITD"}
              </div>
            </div>
          </div>
          <button
            type="button"
            onClick={() => { API.logout(); window.location.href = "/login"; }}
            data-tooltip="Sign Out"
            aria-label="Sign Out"
            style={{
              width: 36, height: 36, borderRadius: 10,
              border: "1px solid var(--border)", background: "#fff",
              color: "var(--danger)", cursor: "pointer",
              display: "flex", alignItems: "center", justifyContent: "center", flexShrink: 0
            }}
          >
            <i className="fas fa-sign-out-alt" style={{ fontSize: "0.75rem" }}></i>
          </button>
        </div>
      </div>
    </nav>
  );
}
