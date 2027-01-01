import { useState } from "react";
import { useNavigate } from "react-router-dom";
import API from "../api/apiClient";
import { useLanguage } from "./LanguageContext";
import CollapseButton from "./CollapseButton";
import { MoreHorizontalIcon } from "./Icons";
import { useBackCloses } from "../utils/back";
import { closeSmoothly } from "../utils/motion";

// The staff menu: at the side on laptops, at the bottom on phones.
// `links` is [{ id, label, Icon, count, inMore, inHeader, inProfile, to }]. Phones keep those with `inMore` behind
// the More button, and leave out those with a button at the top or on the Profile page. `to` is a page of its own.
export default function Sidebar({ links, active, onGo, collapsed, onCollapse }) {
  const navigate = useNavigate();
  const { t } = useLanguage();
  const user = API.getCurrentUser() || {};
  const [showMore, setShowMore] = useState(false);
  const more = links.filter((l) => l.inMore);

  const closeMore = () => closeSmoothly(".mobile-more-popover", () => setShowMore(false));
  useBackCloses(closeMore, showMore);
  const go = ({ id, to }) => { setShowMore(false); if (to) navigate(to); else onGo(id); };
  const signOut = () => { API.logout(); navigate("/login"); };

  return (
    <nav className={`bottom-nav ${collapsed ? "collapsed" : ""}`}>
      <div className="sidebar-brand" style={{ alignItems: "center", justifyContent: "space-between", gap: 8 }}>
        <div className="flex items-center gap-2">
          <img src="/logo-small.webp" alt="404 Found" style={{ width: 32, height: 32, borderRadius: 8, objectFit: "contain", flexShrink: 0 }} />
          <div className="sidebar-brand-text">
            <h1 style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "1.02rem", fontWeight: 800, margin: 0, color: "var(--c-ink)" }}>404 Found</h1>
            <span style={{ fontSize: "0.66rem", color: "var(--text-muted)", display: "block" }}>IIITD Lost &amp; Found</span>
          </div>
        </div>
        <CollapseButton collapsed={collapsed} onClick={onCollapse} label={t(collapsed ? "expandMenu" : "collapseMenu")} />
      </div>

      <div className="sidebar-nav-links">
        {links.map(({ id, label, Icon, count = 0, inMore, inHeader, inProfile, to }) => (
          <button key={id} type="button" onClick={() => go({ id, to })} data-tooltip={label} className={`nav-item ${inMore || inHeader || inProfile ? "nav-desktop-only" : ""} ${active === id ? "active" : ""}`}>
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
          </button>
        )}
      </div>

      {showMore && (
        <>
          <div className="mobile-more-backdrop" onClick={closeMore} />
          <div className="mobile-more-popover" role="menu">
            {more.map(({ id, label, Icon, to }) => (
              <button key={id} type="button" role="menuitem" onClick={() => go({ id, to })} className={`mobile-more-item ${active === id ? "active" : ""}`}>
                <Icon /><span>{label}</span>
              </button>
            ))}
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
