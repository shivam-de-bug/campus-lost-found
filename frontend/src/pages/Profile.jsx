import { useState, useEffect } from "react";
import { useNavigate } from "react-router-dom";
import API from "../api/apiClient";
import Header from "../components/Header";
import TelegramConnect from "../components/TelegramConnect";
import PageBanner from "../components/PageBanner";
import useAlerts from "../utils/useAlerts";
import useInstall from "../utils/useInstall";
import useWide from "../utils/useWide";
import { readSaved } from "../utils/savedItems";
import { adminLinks, countWaiting, guardLinks } from "../utils/staffLinks";
import { formatLocation } from "../utils/formatLocation";
import { itemName } from "../utils/claimStatus";
import { EnglishOnly, useLanguage } from "../components/LanguageContext";
import StudentMenu from "../components/StudentMenu";
import Sidebar from "../components/Sidebar";
import ItemRows from "../components/ItemRows";
import CampusArt from "../components/CampusArt";

const SAVED_SHOWN = 4;
const ACTIVITY_SHOWN = 4;
const STATUS = { lost: "Lost", ready: "Being collected", claimed: "Handed over", disputed: "Disputed" };

const dayOf = (seconds) => {
  const date = new Date(seconds * 1000);
  return date.toDateString() === new Date().toDateString()
    ? date.toLocaleTimeString("en-US", { hour: "2-digit", minute: "2-digit" })
    : date.toLocaleDateString("en-US", { month: "short", day: "numeric" });
};

function RowsLoading() {
  return (
    <ul className="item-rows" aria-hidden="true">
      {[1, 2, 3].map((i) => (
        <li key={i}><div><span className="row-photo skeleton"></span><span><span className="skeleton skeleton-text"></span><span className="skeleton skeleton-text-sm"></span></span></div></li>
      ))}
    </ul>
  );
}

export default function Profile() {
  const navigate = useNavigate();
  const user = API.getCurrentUser() || { name: "Student", email: "", role: "student" };
  const [stats, setStats] = useState({ reports: 0, qrTags: 0 });
  const [loading, setLoading] = useState(true);
  const [alerts, setAlerts, unreadAlerts] = useAlerts();
  const [install, showAppleSteps] = useInstall();
  const laptop = useWide(); // the menu is at the side, and saved items and activity are beside the account
  const { t } = useLanguage();
  const [items, setItems] = useState([]);
  const [claims, setClaims] = useState([]);
  const [collapsed, setCollapsed] = useState(false);
  const email = (user.email || "").trim().toLowerCase();
  const isStudent = user.role !== "admin" && user.role !== "guard";

  const dashboardPath =
    user.role === "admin" ? "/admin" : user.role === "guard" ? "/guard" : "/";

  useEffect(() => {
    let mounted = true;
    const loadStats = async () => {
      try {
        const emailLower = (user.email || "").trim().toLowerCase();
        const [foundRes, regRes, claimsRes] = await Promise.all([
          API.getAllFound().catch(() => ({ items: [] })),
          API.getRegistry().catch(() => ({ items: [] })),
          isStudent ? {} : API.getClaims().catch(() => ({})),
        ]);
        if (!mounted) return;
        setItems(foundRes.items || []);
        setClaims(claimsRes.claims || []);
        const myReports = (foundRes.items || []).filter(
          (i) => emailLower && (i.reported_by || "").trim().toLowerCase() === emailLower
        ).length;
        const qrTags = (regRes.items || regRes.belongings || []).length;
        setStats({ reports: myReports, qrTags });
      } finally {
        if (mounted) setLoading(false);
      }
    };
    loadStats();
    return () => {
      mounted = false;
    };
  }, [user.email, isStudent]);

  const handleLogout = () => {
    API.logout();
    navigate("/login");
  };

  const openTab = (tab, more) => navigate(dashboardPath, { state: { tab, ...more } });

  const savedNames = laptop && isStudent ? readSaved(email) : [];
  const saved = items.filter((i) => savedNames.includes(i.filename) && i.status !== "resolved");

  // Alerts and the user's own reports in one list, newest first
  const activity = [
    ...alerts.map((n) => {
      const item = items.find((i) => i.filename === (n.found_filename || n.lost_filename));
      return { id: `alert-${n.id}`, at: n.created_at, item, title: n.title, text: item ? itemName(items, item.filename) : n.message, onOpen: () => openTab("alerts") };
    }),
    ...items.filter((i) => email && (i.reported_by || "").trim().toLowerCase() === email).map((i) => ({
      id: `report-${i.filename}`, at: i.timestamp, item: i, title: `You reported a ${i.status === "lost" || i.status === "resolved" ? "lost" : "found"} item`, text: itemName(items, i.filename),
      onOpen: () => (isStudent ? openTab("my-reports") : openTab(user.role === "admin" ? "items" : "desk")),
    })),
  ].filter((a) => a.at).sort((a, b) => b.at - a.at).slice(0, ACTIVITY_SHOWN).map((a) => ({ ...a, side: dayOf(a.at) }));

  const waiting = countWaiting(claims, items);
  const menu = isStudent
    ? <StudentMenu active="" onGo={openTab} unread={unreadAlerts} collapsed={collapsed} onCollapse={() => setCollapsed((c) => !c)} />
    : user.role === "admin"
      ? <EnglishOnly><Sidebar links={adminLinks(waiting, unreadAlerts)} active="" onGo={openTab} /></EnglishOnly>
      : <Sidebar links={guardLinks(t, waiting, unreadAlerts)} active="" onGo={openTab} />;

  return (
    <div className={`page page-standalone animate-fade-in ${collapsed ? "sidebar-collapsed" : ""}`}>
      <Header title="Profile" alerts={alerts} setAlerts={setAlerts} />

      <main className={laptop ? "page-content" : "profile-phone"}>
        <PageBanner scene="profile" title="Profile" />
        <div className="profile-columns">
        <div>
        {!laptop && <div className="flex items-center justify-between mb-3">
          <button
            type="button"
            onClick={() => navigate(dashboardPath)}
            className="btn-secondary"
          >
            <i className="fas fa-arrow-left mr-1"></i>Back to Dashboard
          </button>
          <span
            className="badge"
            style={{
              background: "#e6f4f1",
              color: "#047857",
              border: "1px solid #99f6e4",
              fontSize: "0.72rem",
              textTransform: "uppercase",
            }}
          >
            {user.role || "student"}
          </span>
        </div>}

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
                boxShadow: "0 8px 20px rgba(4, 120, 87, 0.18)",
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
              <p style={{ margin: "4px 0 0", fontSize: "0.86rem", color: "#475569", overflowWrap: "anywhere" }}>
                {user.email || "No email"}
              </p>
              {laptop && <span className="profile-role">{user.role || "student"}</span>}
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
            <div style={{ fontSize: "1.35rem", fontWeight: 800, color: "#047857", marginTop: 2 }}>
              {loading ? "—" : stats.qrTags}
            </div>
          </div>
          <div
            className="card"
            onClick={() => navigate("/notifications")}
            style={{ borderRadius: 14, padding: "12px 14px", cursor: "pointer" }}
          >
            <div style={{ fontSize: "0.7rem", fontWeight: 600, color: "#5f6b7a" }}>Alerts</div>
            <div style={{ fontSize: "1.35rem", fontWeight: 800, color: unreadAlerts > 0 ? "#dc2626" : "#0f172a", marginTop: 2 }}>
              {loading ? "—" : unreadAlerts}
            </div>
          </div>
        </div>

        <TelegramConnect />

        {/* Account Actions */}
        <div className="card" style={{ borderRadius: 16, padding: "14px 16px" }}>
          <h3 style={{ margin: "0 0 12px", fontSize: "0.95rem", fontWeight: 700, color: "#0f172a" }}>
            {laptop ? "Account" : <>Account &amp; Quick Links</>}
          </h3>
          <div className="space-y-3">
            {!laptop && <>
            <button
              type="button"
              onClick={() => navigate("/notifications")}
              className="btn-secondary btn-full"
              style={{ justifyContent: "space-between", minHeight: 46, padding: "0 14px" }}
            >
              <span>
                <i className="fas fa-bell mr-2" style={{ color: "#047857" }}></i>View Notifications
              </span>
              <i className="fas fa-chevron-right" style={{ fontSize: "0.75rem", color: "#5f6b7a" }}></i>
            </button>

            <button
              type="button"
              onClick={() => navigate(dashboardPath)}
              className="btn-secondary btn-full"
              style={{ justifyContent: "space-between", minHeight: 46, padding: "0 14px" }}
            >
              <span>
                <i className="fas fa-compass mr-2" style={{ color: "#047857" }}></i>Open Main Dashboard
              </span>
              <i className="fas fa-chevron-right" style={{ fontSize: "0.75rem", color: "#5f6b7a" }}></i>
            </button>
            </>}

            {install && (
              <button type="button" onClick={install} className="btn-secondary btn-full" style={{ justifyContent: "space-between", minHeight: 46, padding: "0 14px" }}>
                <span>
                  <i className="fas fa-mobile-screen mr-2" style={{ color: "#047857" }}></i>Install the App
                </span>
                <i className="fas fa-chevron-right" style={{ fontSize: "0.75rem", color: "#5f6b7a" }}></i>
              </button>
            )}
            {showAppleSteps && (
              <p style={{ margin: 0, fontSize: "0.82rem", lineHeight: 1.5, color: "#475569" }}>
                <i className="fas fa-mobile-screen mr-2" style={{ color: "#047857" }}></i>
                To install the app, tap Share in Safari, then &quot;Add to Home Screen&quot;.
              </p>
            )}

            <button
              type="button"
              onClick={handleLogout}
              className="btn-danger btn-full"
              style={{ minHeight: 46 }}
            >
              <i className="fas fa-sign-out-alt mr-2"></i>Sign Out
            </button>
          </div>
        </div>
        </div>

        {laptop && (
          <div>
            {isStudent && (
              <section className="card panel">
                <div className="panel-head">
                  <h3>Saved items</h3>
                  {saved.length > SAVED_SHOWN && <button type="button" onClick={() => openTab("home", { list: "saved" })}>View all ({saved.length})</button>}
                </div>
                {loading ? <RowsLoading /> : saved.length ? (
                  <ItemRows rows={saved.slice(0, SAVED_SHOWN).map((i) => ({
                    id: i.filename, item: i, title: itemName(items, i.filename), text: formatLocation(i.location) || "Campus", side: STATUS[i.status] || "Found",
                    onOpen: () => openTab("home", { item: i.filename }),
                  }))} />
                ) : (
                  <div className="panel-next">
                    <p>Nothing saved yet. Tap the bookmark on an item to keep it here.</p>
                    <button type="button" className="soft-btn" onClick={() => openTab("home")}>Browse items</button>
                  </div>
                )}
              </section>
            )}
            <section className="card panel">
              <div className="panel-head">
                <h3>Latest activity</h3>
                {alerts.length > 0 && <button type="button" onClick={() => openTab("alerts")}>View alerts</button>}
              </div>
              {loading ? <RowsLoading /> : activity.length ? <ItemRows rows={activity} /> : (
                <div className="panel-next">
                  <p>{isStudent ? "Your reports and alerts will show up here." : "New claims, disputes and messages will show up here."}</p>
                  {isStudent && <button type="button" className="soft-btn" onClick={() => openTab("report")}>Report an item</button>}
                </div>
              )}
            </section>
          </div>
        )}
        </div>
        {laptop && <CampusArt />}
      </main>
      {laptop && menu}
    </div>
  );
}
