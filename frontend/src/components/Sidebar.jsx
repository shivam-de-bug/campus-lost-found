import { useState } from "react";
import { useNavigate } from "react-router-dom";
import API from "../api/apiClient";
import { useLanguage } from "./LanguageContext";
import { MoreHorizontalIcon } from "./Icons";
import { closeSmoothly } from "../utils/motion";

// The staff menu: at the side on laptops, at the bottom on phones.
// `links` is [{ id, label, Icon, count, inMore }]. Phones keep those with `inMore` behind the More button.
export default function Sidebar({ links, active, onGo }) {
  const navigate = useNavigate();
  const { t } = useLanguage();
  const user = API.getCurrentUser() || {};
  const [showMore, setShowMore] = useState(false);
  const more = links.filter((l) => l.inMore);

  const closeMore = () => closeSmoothly(".mobile-more-popover", () => setShowMore(false));
  const go = (id) => { setShowMore(false); onGo(id); };
  const signOut = () => { API.logout(); navigate("/login"); };

  return (
    <nav className="bottom-nav">
      <div className="sidebar-brand" style={{ alignItems: "center", gap: 10 }}>
        <img src="/logo.png" alt="404 Found" style={{ width: 32, height: 32, borderRadius: 8, objectFit: "contain", flexShrink: 0 }} />
        <div>
          <h1 style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "1.02rem", fontWeight: 800, margin: 0, color: "#0f172a" }}>404 Found</h1>
          <span style={{ fontSize: "0.66rem", color: "var(--text-muted)", display: "block" }}>IIITD Lost &amp; Found</span>
        </div>
      </div>

      <div className="sidebar-nav-links">
        {links.map(({ id, label, Icon, count = 0, inMore }) => (
          <button key={id} type="button" onClick={() => go(id)} className={`nav-item ${inMore ? "nav-desktop-only" : ""} ${active === id ? "active" : ""}`}>
            <Icon />
            <span>{label}</span>
            {count > 0 && <span className="nav-count">{count}</span>}
          </button>
        ))}
        {more.length > 0 && (
          <button type="button" aria-label="More options" aria-expanded={showMore} onClick={() => (showMore ? closeMore() : setShowMore(true))}
            className={`nav-item nav-mobile-only ${showMore || more.some((l) => l.id === active) ? "active" : ""}`}>
            <MoreHorizontalIcon />
            <span>More</span>
            {more.some((l) => l.count > 0) && <span className="mobile-more-dot" aria-label="Unread alerts" />}
          </button>
        )}
      </div>

      {showMore && (
        <>
          <div className="mobile-more-backdrop" onClick={closeMore} />
          <div className="mobile-more-popover" role="menu">
            {more.map(({ id, label, Icon, count }) => (
              <button key={id} type="button" role="menuitem" onClick={() => go(id)} className={`mobile-more-item ${active === id ? "active" : ""}`}>
                <Icon /><span>{label}</span>
                {count > 0 && <span className="mobile-more-badge">{count}</span>}
              </button>
            ))}
            <button type="button" role="menuitem" onClick={signOut} className="mobile-more-item is-sign-out"><span>{t("signOut")}</span></button>
          </div>
        </>
      )}

      <div className="sidebar-user staff-user">
        <button type="button" onClick={() => navigate("/profile")}>
          <span className="chat-avatar">{(user.name || "S").charAt(0).toUpperCase()}</span>
          <span><strong>{user.name || t("securityStaff")}</strong><span>{t("viewProfile")}</span></span>
        </button>
        <button type="button" className="line-btn is-danger" onClick={signOut}>{t("signOut")}</button>
      </div>
    </nav>
  );
}
