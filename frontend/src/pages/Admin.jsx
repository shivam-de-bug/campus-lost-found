import { useState, useEffect, useMemo } from "react";
import { createPortal } from "react-dom";
import { Link, useNavigate } from "react-router-dom";
import API from "../api/apiClient";
import { useToast } from "../components/ToastContext";
import Sidebar from "../components/Sidebar";
import CampusChat from "../components/CampusChat";
import {
  BoxIcon,
  UsersIcon,
  GavelIcon,
  CheckCircleIcon,
  TrendingUpIcon,
  ClockIcon,
  BoltIcon,
  FileTextIcon,
  DownloadIcon,
  TrashIcon,
  UndoIcon,
  ShieldCheckIcon,
} from "../components/Icons";

export default function Admin() {
  const navigate = useNavigate();
  const toast = useToast();
  const [activeSection, setActiveSection] = useState("dashboard");
  const [items, setItems] = useState([]);
  const [users, setUsers] = useState([]);
  const [claims, setClaims] = useState([]);
  const [analyticsData, setAnalyticsData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [stats, setStats] = useState({ total: 0, held: 0, claimed: 0, disputed: 0, activeUsers: 0, matchRate: 92 });

  const [statusFilter, setStatusFilter] = useState("all");
  const [dateRangeDays, setDateRangeDays] = useState("30");
  const [inventoryTab, setInventoryTab] = useState("all");
  const [categoryFilter, setCategoryFilter] = useState("All");
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedDispute, setSelectedDispute] = useState(null);
  const [disputeTab, setDisputeTab] = useState("all");
  const [inspectorCase, setInspectorCase] = useState(null);
  const [detailItem, setDetailItem] = useState(null);
  const [resolutionClaimant, setResolutionClaimant] = useState("");
  const [resolutionRoll, setResolutionRoll] = useState("");
  const [actionLoading, setActionLoading] = useState(false);

  const [reportType, setReportType] = useState("Inventory Report");
  const [reportCat, setReportCat] = useState("All");
  const [reportLoc, setReportLoc] = useState("All");
  const [generatedReports, setGeneratedReports] = useState([
    { id: 1, name: "Campus Inventory Summary", type: "Inventory", range: "Last 30 Days", by: "Admin", status: "Ready" },
    { id: 2, name: "Recovery & Handover Log", type: "Recovery", range: "Last 30 Days", by: "Security Desk", status: "Ready" },
    { id: 3, name: "Disputes & Claims Audit", type: "Disputes", range: "Last 30 Days", by: "Admin", status: "Ready" },
  ]);

  const categoryBreakdown = useMemo(() => {
    const counts = {};
    items.forEach((it) => {
      const cat = (it.category || "Others").trim();
      counts[cat] = (counts[cat] || 0) + 1;
    });
    const colors = ["#0f766e", "#14b8a6", "#0d9488", "#2dd4bf", "#64748b", "#94a3b8"];
    const total = items.length || 1;
    let offset = 0;
    return Object.entries(counts)
      .sort((a, b) => b[1] - a[1])
      .map(([label, count], idx) => {
        const pct = Math.round((count / total) * 100);
        const seg = { label, count, pct, color: colors[idx % colors.length], dash: `${pct} 100`, offset: -offset };
        offset += pct;
        return seg;
      });
  }, [items]);

  const trendSeries = useMemo(() => {
    const days = [];
    const now = new Date();
    for (let i = 6; i >= 0; i--) {
      const d = new Date(now);
      d.setDate(now.getDate() - i);
      const label = d.toLocaleDateString([], { month: "short", day: "numeric" });
      const dayStart = new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime() / 1000;
      const dayEnd = dayStart + 86400;
      const reported = items.filter((it) => (it.timestamp || 0) >= dayStart && (it.timestamp || 0) < dayEnd).length;
      const recovered = items.filter((it) => it.status === "claimed" && (it.timestamp || 0) >= dayStart && (it.timestamp || 0) < dayEnd).length;
      days.push({ label, reported, recovered });
    }
    return days;
  }, [items]);

  const exportCsv = (filename, rows) => {
    const csv = rows.map((r) => r.map((v) => `"${String(v ?? "").replace(/"/g, '""')}"`).join(",")).join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleDownloadSystemReport = (title) => {
    const filtered = items.filter((i) =>
      (reportCat === "All" || (i.category || "Others") === reportCat) &&
      (reportLoc === "All" || (i.location || "").toLowerCase() === reportLoc.toLowerCase())
    );
    const rows = [
      ["Filename", "Description", "Category", "Location", "Status", "Reported By", "Contact", "Date"],
      ...filtered.map((i) => [
        i.filename,
        i.description || "",
        i.category || "Others",
        i.location || "",
        i.status || "held",
        i.reported_by || "anonymous",
        i.contact || "",
        i.timestamp ? new Date(i.timestamp * 1000).toLocaleString() : "",
      ]),
    ];
    exportCsv(`${title.toLowerCase().replace(/[^a-z0-9]+/g, "_")}.csv`, rows);
    toast.success(`Downloaded ${title} (${filtered.length} records)`);
  };

  const hotspots = useMemo(() => {
    const locCounts = {};
    items.forEach(item => {
      if (item.location) {
        const loc = item.location.trim().toLowerCase();
        locCounts[loc] = (locCounts[loc] || 0) + 1;
      }
    });
    return Object.entries(locCounts)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 5)
      .map(([loc, count]) => ({
        location: loc.charAt(0).toUpperCase() + loc.slice(1),
        count,
        percentage: items.length > 0 ? Math.round((count / items.length) * 100) : 0
      }));
  }, [items]);

  useEffect(() => { loadDashboardData(); }, []);

  const loadDashboardData = async () => {
    setLoading(true);
    try {
      const itemsData = await API.getAllFound();
      const allItems = itemsData.items || [];
      setItems(allItems);
      let usersList = [];
      try {
        const usersData = await API.getUsers();
        usersList = usersData.users || [];
        setUsers(usersList);
      } catch (err) { console.error("Could not load users:", err); }
      try {
        const claimsRes = await API.getClaims();
        setClaims(claimsRes.claims || []);
      } catch (err) { console.error("Could not load claims:", err); }
      try {
        const analyticsRes = await API.getAnalytics();
        setAnalyticsData(analyticsRes);
      } catch (err) { console.error("Could not load analytics:", err); }
      setStats({
        total: allItems.length,
        held: allItems.filter(i => i.status === "held" || !i.status).length,
        claimed: allItems.filter(i => i.status === "claimed").length,
        disputed: allItems.filter(i => i.status === "disputed").length,
        activeUsers: usersList.length || 3,
        matchRate: 92,
      });
    } catch (error) { console.error("Error loading admin dashboard:", error); }
    finally { setLoading(false); }
  };

  const handleUpdateStatus = async (filename, newStatus, claimant = null, roll = null) => {
    setActionLoading(true);
    try {
      await API.updateItemStatus(filename, newStatus, roll, claimant);
      toast.success(`Item status updated to ${newStatus.toUpperCase()}`);
      loadDashboardData();
    } catch (error) { toast.error("Error updating status: " + error.message); }
    finally { setActionLoading(false); }
  };

  const handleDeleteItem = async (filename) => {
    if (!confirm("Permanently delete this item? AI vector index will be rebuilt.")) return;
    setActionLoading(true);
    try {
      await API.deleteItem(filename);
      toast.success("Item deleted and AI index rebuilt!");
      loadDashboardData();
    } catch (error) { toast.error("Error deleting item: " + error.message); }
    finally { setActionLoading(false); }
  };

  const handleResolveDispute = async (e) => {
    e.preventDefault();
    if (!selectedDispute) return;
    setActionLoading(true);
    try {
      await API.updateItemStatus(selectedDispute.filename, "claimed", resolutionRoll || "DISPUTE_RESOLVED", resolutionClaimant || "Dispute Resolver");
      toast.success("Dispute resolved and item marked as Claimed!");
      setSelectedDispute(null);
      setResolutionClaimant("");
      setResolutionRoll("");
      loadDashboardData();
    } catch (error) { toast.error("Error resolving dispute: " + error.message); }
    finally { setActionLoading(false); }
  };

  const handleDecideClaim = async (claimId, decision) => {
    setActionLoading(true);
    try {
      await API.decideClaim(claimId, decision);
      toast.success(`Claim ${decision.toUpperCase()}!`);
      loadDashboardData();
    } catch (error) {
      toast.error("Error recording claim decision: " + error.message);
    } finally {
      setActionLoading(false);
    }
  };

  const handleLogout = () => { API.logout(); navigate("/login"); };

  const foundCount = items.filter(i => i.status !== "lost").length;
  const lostCount = items.filter(i => i.status === "lost").length;
  const uniqueLocations = useMemo(() => Array.from(new Set(items.map(i => (i.location || "").trim()).filter(Boolean))), [items]);

  const filteredItems = items.filter(item => {
    const tabOk =
      inventoryTab === "all" ||
      (inventoryTab === "found" && item.status !== "lost" && item.status !== "claimed") ||
      (inventoryTab === "lost" && item.status === "lost") ||
      (inventoryTab === "claimed" && item.status === "claimed");
    const catOk = categoryFilter === "All" || (item.category || "Others").toLowerCase() === categoryFilter.toLowerCase();
    const matchesStatus = statusFilter === "all" || (item.status || "held") === statusFilter;
    const matchesSearch =
      (item.description || "").toLowerCase().includes(searchQuery.toLowerCase()) ||
      (item.location || "").toLowerCase().includes(searchQuery.toLowerCase()) ||
      (item.category || "").toLowerCase().includes(searchQuery.toLowerCase());
    return tabOk && catOk && matchesStatus && matchesSearch;
  });

  const disputedItems = items.filter(item => item.status === "disputed");

  return (
    <div className="page animate-fade-in">
      <Sidebar activeSection={activeSection} onSectionChange={setActiveSection} />

      <main style={{ flex: 1, display: "flex", flexDirection: "column", minWidth: 0 }} className="page-content">
        {/* Header */}
        <header className="app-header">
          <div className="app-header-inner">
            <div>
              <h1 style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "1.2rem", margin: 0, display: "flex", alignItems: "center", gap: "var(--space-2)" }}>
                <span style={{
                  background: "linear-gradient(135deg, var(--primary), #0f766e)",
                  color: "white",
                  width: 32,
                  height: 32,
                  borderRadius: "var(--radius-md)",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  fontSize: "0.8rem",
                }}>
                  <i className="fas fa-shield-halved"></i>
                </span>
                Control Panel
              </h1>
              <p style={{ color: "var(--text-muted)", fontSize: "0.7rem", marginTop: 2 }}>Admin Management Dashboard</p>
            </div>
            <button onClick={handleLogout} className="btn-danger" style={{ fontSize: "0.8rem", padding: "8px 16px" }}>
              <i className="fas fa-sign-out-alt"></i>Sign Out
            </button>
          </div>
        </header>

        {/* Loading Overlay */}
        {actionLoading && (
          <div className="modal-overlay" style={{ zIndex: 100 }}>
            <div className="card" style={{ padding: "var(--space-6)", display: "flex", alignItems: "center", gap: "var(--space-3)" }}>
              <i className="fas fa-circle-notch fa-spin text-2xl text-violet"></i>
              <span style={{ fontWeight: 700 }}>Rebuilding AI Index & Updating...</span>
            </div>
          </div>
        )}

        {/* Content */}
        <div style={{ flex: 1, padding: "var(--space-6) var(--space-4)", overflowY: "auto", maxWidth: 1200, margin: "0 auto", width: "100%" }}>

          {/* === DASHBOARD === */}
          {activeSection === "dashboard" && (
            <div className="space-y-6 animate-slide-up">
              <div className="flex justify-between items-center flex-wrap gap-3">
                <div>
                  <h2 style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "1.6rem", margin: 0 }}>Dashboard</h2>
                  <p style={{ color: "var(--text-muted)", fontSize: "0.84rem", margin: "4px 0 0" }}>
                    Overview of lost &amp; found activity across campus
                  </p>
                </div>
                <select
                  value={dateRangeDays}
                  onChange={(e) => setDateRangeDays(e.target.value)}
                  style={{ width: "auto", padding: "7px 30px 7px 12px", fontSize: "0.8rem", fontWeight: 600 }}
                >
                  <option value="7">Last 7 Days</option>
                  <option value="30">Last 30 Days</option>
                  <option value="90">Last 90 Days</option>
                  <option value="all">All Time</option>
                </select>
              </div>

              {/* 4 KPI Cards */}
              <div className="grid grid-4">
                {[
                  { label: "Total Items", value: stats.total, Icon: BoxIcon, color: "var(--primary-subtle)", iconColor: "#0f766e", meta: `${stats.held} active held` },
                  { label: "Active Users", value: stats.activeUsers, Icon: UsersIcon, color: "var(--info-subtle)", iconColor: "#0f766e", meta: "Registered members" },
                  { label: "Open Disputes", value: stats.disputed, Icon: GavelIcon, color: "var(--danger-subtle)", iconColor: "var(--danger)", meta: "Requires review" },
                  { label: "Recovery Rate", value: `${stats.total > 0 ? Math.round((stats.claimed / stats.total) * 100) : 0}%`, Icon: CheckCircleIcon, color: "var(--success-subtle)", iconColor: "var(--success)", meta: `${stats.claimed} handed over` },
                ].map((s, i) => {
                  const StatIcon = s.Icon;
                  return (
                    <div key={i} className="stat-card">
                      <div className="flex justify-between items-start">
                        <div>
                          <p className="stat-label">{s.label}</p>
                          <p className="stat-value">{s.value}</p>
                        </div>
                        <div className="stat-icon" style={{ background: s.color, color: s.iconColor }}>
                          <StatIcon size={20} />
                        </div>
                      </div>
                      <p className="stat-meta"><span style={{ color: s.iconColor, fontWeight: 700 }}>{s.meta}</span></p>
                    </div>
                  );
                })}
              </div>

              {/* Chart + Recent Activity Split */}
              <div className="grid gap-5" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))" }}>
                <div className="card" style={{ padding: "var(--space-5)", gridColumn: "span 1" }}>
                  <div className="flex justify-between items-center flex-wrap gap-2 mb-4">
                    <h3 style={{ margin: 0, fontSize: "1rem", fontWeight: 700 }}>
                      <i className="fas fa-chart-line mr-2" style={{ color: "#0f766e" }}></i>
                      Items Reported vs Recovered
                    </h3>
                    <div className="flex items-center gap-3" style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
                      <span><span style={{ display: "inline-block", width: 8, height: 8, borderRadius: "50%", background: "#0f766e", marginRight: 5 }} />Reported</span>
                      <span><span style={{ display: "inline-block", width: 8, height: 8, borderRadius: "50%", background: "#2dd4bf", marginRight: 5 }} />Recovered</span>
                    </div>
                  </div>
                  {(() => {
                    const maxVal = Math.max(4, ...trendSeries.map((d) => Math.max(d.reported, d.recovered)));
                    const w = 520;
                    const h = 175;
                    const padX = 28;
                    const padY = 18;
                    const stepX = (w - padX * 2) / Math.max(1, trendSeries.length - 1);
                    const ptsRep = trendSeries.map((d, i) => `${padX + i * stepX},${h - padY - (d.reported / maxVal) * (h - padY * 2)}`).join(" ");
                    const ptsRec = trendSeries.map((d, i) => `${padX + i * stepX},${h - padY - (d.recovered / maxVal) * (h - padY * 2)}`).join(" ");
                    const areaRep = `${padX},${h - padY} ${ptsRep} ${padX + (trendSeries.length - 1) * stepX},${h - padY}`;
                    return (
                      <svg viewBox={`0 0 ${w} ${h + 22}`} style={{ width: "100%", height: "auto", display: "block" }}>
                        <defs>
                          <linearGradient id="dashAreaTeal" x1="0" y1="0" x2="0" y2="1">
                            <stop offset="0%" stopColor="#0f766e" stopOpacity="0.22" />
                            <stop offset="100%" stopColor="#0f766e" stopOpacity="0.01" />
                          </linearGradient>
                        </defs>
                        {[0, 0.5, 1].map((t, idx) => {
                          const y = h - padY - t * (h - padY * 2);
                          return (
                            <g key={idx}>
                              <line x1={padX} y1={y} x2={w - padX} y2={y} stroke="#e2e8f0" strokeDasharray="3 3" />
                              <text x={4} y={y + 4} fontSize="10" fill="#94a3b8">{Math.round(t * maxVal)}</text>
                            </g>
                          );
                        })}
                        <polygon points={areaRep} fill="url(#dashAreaTeal)" />
                        <polyline fill="none" stroke="#0f766e" strokeWidth="2.4" points={ptsRep} />
                        <polyline fill="none" stroke="#2dd4bf" strokeWidth="2.2" points={ptsRec} />
                        {trendSeries.map((d, i) => {
                          const cx = padX + i * stepX;
                          const cyRep = h - padY - (d.reported / maxVal) * (h - padY * 2);
                          const cyRec = h - padY - (d.recovered / maxVal) * (h - padY * 2);
                          return (
                            <g key={i}>
                              <circle cx={cx} cy={cyRep} r="3.5" fill="#ffffff" stroke="#0f766e" strokeWidth="2" />
                              <circle cx={cx} cy={cyRec} r="3.2" fill="#ffffff" stroke="#2dd4bf" strokeWidth="2" />
                              <text x={cx} y={h + 8} textAnchor="middle" fontSize="10" fill="#64748b">{d.label}</text>
                            </g>
                          );
                        })}
                      </svg>
                    );
                  })()}
                </div>

                <div className="card" style={{ padding: "var(--space-5)" }}>
                  <div className="flex justify-between items-center mb-4">
                    <h3 style={{ margin: 0, fontSize: "1rem", fontWeight: 700 }}>
                      <i className="fas fa-clock mr-2" style={{ color: "#0f766e" }}></i>Recent Activity
                    </h3>
                    <button onClick={() => setActiveSection("items")} style={{ background: "none", border: "none", color: "#0f766e", fontSize: "0.78rem", fontWeight: 600, cursor: "pointer" }}>
                      View All →
                    </button>
                  </div>
                  {items.length === 0 ? (
                    <p style={{ color: "var(--text-muted)", textAlign: "center", padding: "24px 0", fontSize: "0.85rem" }}>No recent activity available</p>
                  ) : (
                    <div className="space-y-3">
                      {items.slice(-4).reverse().map((item, idx) => (
                        <div
                          key={idx}
                          onClick={() => setDetailItem(item)}
                          className="flex items-center justify-between gap-3"
                          style={{ padding: "10px 12px", borderRadius: 12, background: "var(--bg-surface)", border: "1px solid var(--border-subtle)", cursor: "pointer" }}
                        >
                          <div className="flex items-center gap-3" style={{ minWidth: 0 }}>
                            <img
                              src={API.getImageUrl(item.filename)}
                              alt=""
                              style={{ width: 38, height: 38, borderRadius: 9, objectFit: "cover", border: "1px solid var(--border)", flexShrink: 0 }}
                              onError={(e) => { e.target.src = "/placeholder.svg"; }}
                            />
                            <div style={{ minWidth: 0 }}>
                              <p style={{ margin: 0, fontWeight: 700, fontSize: "0.84rem" }} className="truncate">{item.description || "Reported Item"}</p>
                              <p style={{ margin: "2px 0 0", fontSize: "0.72rem", color: "var(--text-muted)" }} className="truncate">
                                {item.location} · {item.status === "claimed" ? "Recovered" : item.status === "lost" ? "Lost" : "Held"}
                              </p>
                            </div>
                          </div>
                          <span style={{ fontSize: "0.7rem", color: "var(--text-muted)", whiteSpace: "nowrap" }}>
                            {item.timestamp ? new Date(item.timestamp * 1000).toLocaleDateString() : "Recent"}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>

              {/* Quick Actions */}
              <div className="card" style={{ padding: "var(--space-5)" }}>
                <h3 style={{ margin: "0 0 12px", fontSize: "0.95rem", fontWeight: 700 }}>
                  <i className="fas fa-bolt mr-2" style={{ color: "#0f766e" }}></i>Quick Actions
                </h3>
                <div className="grid gap-3" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(200px, 1fr))" }}>
                  {[
                    { title: "Manage Inventory", sub: "Inspect items and update status", icon: "fa-boxes-stacked", target: "items" },
                    { title: "Verify Claims", sub: "Review AI claims & disputes", icon: "fa-shield-check", target: "disputes" },
                    { title: "View Trends", sub: "Explore recovery analytics", icon: "fa-chart-line", target: "analytics" },
                    { title: "Generate Report", sub: "Export CSV summaries", icon: "fa-file-invoice", target: "reports" },
                  ].map((qa, idx) => (
                    <button
                      key={idx}
                      type="button"
                      onClick={() => setActiveSection(qa.target)}
                      className="flex items-center justify-between gap-3"
                      style={{
                        padding: 14, borderRadius: 14, border: "1px solid var(--border)",
                        background: "#ffffff", textAlign: "left", cursor: "pointer"
                      }}
                    >
                      <div className="flex items-center gap-3">
                        <div style={{ width: 38, height: 38, borderRadius: 10, background: "#f0fdfa", color: "#0f766e", display: "flex", alignItems: "center", justifyContent: "center", flexShrink: 0 }}>
                          <i className={`fas ${qa.icon}`}></i>
                        </div>
                        <div>
                          <div style={{ fontWeight: 700, fontSize: "0.86rem", color: "var(--text-primary)" }}>{qa.title}</div>
                          <div style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>{qa.sub}</div>
                        </div>
                      </div>
                      <i className="fas fa-arrow-right" style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}></i>
                    </button>
                  ))}
                </div>
              </div>
            </div>
          )}

          {/* === ITEMS === */}
          {activeSection === "items" && (
            <div className="space-y-6 animate-slide-up">
              <div>
                <h2 style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "1.6rem", margin: 0, display: "flex", alignItems: "center", gap: 10 }}>
                  <i className="fas fa-cube" style={{ color: "#0f766e" }}></i>
                  Inventory Management
                </h2>
                <p style={{ color: "var(--text-muted)", fontSize: "0.84rem", margin: "4px 0 0" }}>
                  Manage all reported lost and found items, verify claims, and update their status.
                </p>
              </div>

              <div className="grid grid-4">
                {[
                  { label: "Total Items", value: stats.total, icon: "fa-box", color: "var(--primary-subtle)", iconColor: "#0f766e", meta: "All logged records" },
                  { label: "Found Items", value: foundCount, icon: "fa-inbox", color: "var(--success-subtle)", iconColor: "var(--success)", meta: `${stats.total > 0 ? Math.round((foundCount / stats.total) * 100) : 0}% of total` },
                  { label: "Lost Reports", value: lostCount, icon: "fa-search", color: "var(--info-subtle)", iconColor: "#0f766e", meta: `${stats.total > 0 ? Math.round((lostCount / stats.total) * 100) : 0}% of total` },
                  { label: "Resolved", value: stats.claimed, icon: "fa-circle-check", color: "var(--success-subtle)", iconColor: "var(--success)", meta: `${stats.total > 0 ? Math.round((stats.claimed / stats.total) * 100) : 0}% recovery rate` },
                ].map((s, i) => (
                  <div key={i} className="stat-card">
                    <div className="flex justify-between items-start">
                      <div>
                        <p className="stat-label">{s.label}</p>
                        <p className="stat-value">{s.value}</p>
                      </div>
                      <div className="stat-icon" style={{ background: s.color, color: s.iconColor }}>
                        <i className={`fas ${s.icon}`}></i>
                      </div>
                    </div>
                    <p className="stat-meta"><span style={{ color: s.iconColor, fontWeight: 700 }}>{s.meta}</span></p>
                  </div>
                ))}
              </div>

              <div className="card">
                <div className="card-body" style={{ padding: "var(--space-6)" }}>
                  <div className="flex justify-between items-center flex-wrap gap-3 mb-4">
                    <div className="flex flex-wrap gap-2">
                      {[
                        { id: "all", label: `All Items (${items.length})` },
                        { id: "found", label: `Found (${stats.held})` },
                        { id: "lost", label: `Lost (${lostCount})` },
                        { id: "claimed", label: `Resolved (${stats.claimed})` },
                      ].map((t) => (
                        <button
                          key={t.id}
                          type="button"
                          onClick={() => setInventoryTab(t.id)}
                          className={inventoryTab === t.id ? "btn-primary" : "btn-secondary"}
                          style={{ padding: "6px 14px", fontSize: "0.78rem", borderRadius: 999 }}
                        >
                          {t.label}
                        </button>
                      ))}
                    </div>
                  </div>
                  <div className="flex flex-wrap gap-3 mb-5">
                    <div className="input-icon-wrapper" style={{ flex: "1 1 220px" }}>
                      <span className="input-icon"><i className="fas fa-search"></i></span>
                      <input type="text" placeholder="Search by item name, description, or location..." value={searchQuery} onChange={(e) => setSearchQuery(e.target.value)} style={{ paddingLeft: "2.5rem" }} />
                    </div>
                    <select value={categoryFilter} onChange={(e) => setCategoryFilter(e.target.value)} style={{ width: 150 }}>
                      <option value="All">All Categories</option>
                      {["Electronics", "Bottles", "ID Cards", "Bags", "Books", "Accessories", "Others"].map((c) => (
                        <option key={c} value={c}>{c}</option>
                      ))}
                    </select>
                    <select value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)} style={{ width: 140 }}>
                      <option value="all">All Statuses</option>
                      <option value="held">Held</option>
                      <option value="lost">Lost</option>
                      <option value="claimed">Claimed</option>
                      <option value="disputed">Disputed</option>
                    </select>
                  </div>

                {filteredItems.length === 0 ? (
                  <div className="empty-state">
                    <div className="empty-state-icon"><i className="fas fa-box-open"></i></div>
                    <p>No items found matching the selected filters.</p>
                  </div>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Item</th>
                          <th>Category</th>
                          <th>Location</th>
                          <th>Reporter</th>
                          <th>Reported On</th>
                          <th>Status</th>
                          <th style={{ textAlign: "center" }}>Actions</th>
                        </tr>
                      </thead>
                      <tbody>
                        {filteredItems.map((item, idx) => (
                          <tr key={idx} onClick={() => setDetailItem(item)} style={{ cursor: "pointer" }}>
                            <td>
                              <div className="flex items-center gap-3">
                                <img
                                  src={API.getImageUrl(item.filename)}
                                  alt=""
                                  style={{ width: 42, height: 42, borderRadius: 9, objectFit: "cover", border: "1px solid var(--border)", flexShrink: 0 }}
                                  onError={(e) => { e.target.src = "/placeholder.svg"; }}
                                />
                                <div style={{ minWidth: 0 }}>
                                  <div style={{ fontWeight: 700, color: "var(--text-primary)", fontSize: "0.86rem" }} className="line-clamp-1">{item.description || "Unidentified"}</div>
                                  <div style={{ fontSize: "0.7rem", color: "var(--text-muted)" }} className="truncate">{item.filename}</div>
                                </div>
                              </div>
                            </td>
                            <td><span className="badge badge-info">{item.category || "Others"}</span></td>
                            <td style={{ fontSize: "0.82rem", color: "var(--text-secondary)" }}>
                              <i className="fas fa-location-dot mr-1" style={{ color: "var(--text-muted)" }}></i>{item.location}
                            </td>
                            <td><span className="font-mono text-xs">{item.reported_by || "anonymous"}</span></td>
                            <td style={{ fontSize: "0.78rem", color: "var(--text-muted)", whiteSpace: "nowrap" }}>
                              {item.timestamp ? new Date(item.timestamp * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : "Recent"}
                            </td>
                            <td>
                              <span className={`badge ${item.status === "claimed" ? "badge-success" : item.status === "disputed" ? "badge-danger" : item.status === "lost" ? "badge-warning" : "badge-primary"}`}>
                                {item.status || "held"}
                              </span>
                            </td>
                            <td onClick={(e) => e.stopPropagation()}>
                              <div className="flex gap-2 justify-center">
                                {item.status !== "claimed" && (
                                  <button onClick={() => handleUpdateStatus(item.filename, "claimed", "Verified Owner", "CLAIMED_BY_ADMIN")} className="btn-icon" style={{ color: "var(--success)", background: "var(--success-subtle)", borderColor: "rgba(16,185,129,0.18)" }} title="Mark Claimed">
                                    <CheckCircleIcon size={15} />
                                  </button>
                                )}
                                {(item.status === "held" || !item.status) && (
                                  <button onClick={() => handleUpdateStatus(item.filename, "disputed")} className="btn-icon" style={{ color: "var(--danger)", background: "var(--danger-subtle)", borderColor: "rgba(239,68,68,0.18)" }} title="Flag Disputed">
                                    <GavelIcon size={15} />
                                  </button>
                                )}
                                {(item.status === "disputed" || item.status === "claimed") && (
                                  <button onClick={() => handleUpdateStatus(item.filename, "held")} className="btn-icon" title="Restore Held">
                                    <UndoIcon />
                                  </button>
                                )}
                                <button onClick={() => handleDeleteItem(item.filename)} className="btn-icon" style={{ color: "var(--danger)", background: "var(--danger-subtle)", borderColor: "rgba(239,68,68,0.18)" }} title="Delete Item">
                                  <TrashIcon />
                                </button>
                              </div>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

              {/* AI Agent Claim Verifications (Admin Final Decision) */}
              <div className="card-body" style={{ padding: "var(--space-6)", borderTop: "1px solid var(--border)" }}>
                <div className="section-header mb-4">
                  <i className="fas fa-robot"></i>
                  <h3>AI Agent Claim Verifications</h3>
                </div>
                {claims.length === 0 ? (
                  <p style={{ color: "var(--text-muted)", fontSize: "0.85rem" }}>No ownership verification claims submitted yet.</p>
                ) : (
                  <div className="space-y-4">
                    {claims.map((c) => {
                      const qaList = (() => {
                        try {
                          const qs = JSON.parse(c.questions_json || "[]");
                          const ans = JSON.parse(c.answers_json || "[]");
                          return qs.map((q, idx) => ({ q, a: ans[idx] || "Pending" }));
                        } catch { return []; }
                      })();
                      return (
                        <div key={c.id} style={{ padding: "var(--space-4)", borderRadius: "var(--radius-xl)", border: "1px solid var(--border)", background: "var(--bg-surface)" }}>
                          <div className="flex justify-between items-start gap-4 flex-wrap">
                            <div>
                              <strong>{c.item_filename}</strong> · Claimant: {c.claimant_name} ({c.claimant_email})
                              <div className="flex gap-2 mt-2">
                                <span className={`badge ${c.recommendation === "accept" ? "badge-success" : c.recommendation === "reject" ? "badge-danger" : "badge-warning"}`}>
                                  Agent: {String(c.recommendation || "pending").toUpperCase()} ({Math.round((c.confidence || 0) * 100)}%)
                                </span>
                                <span className="badge badge-info">Admin: {String(c.admin_decision || "pending").toUpperCase()}</span>
                              </div>
                            </div>
                            {c.admin_decision === "pending" && (
                              <div className="flex gap-2">
                                <button disabled={actionLoading} onClick={() => handleDecideClaim(c.id, "approved")} className="btn-success" style={{ padding: "6px 12px", fontSize: "0.75rem" }}>
                                  Approve Claim
                                </button>
                                <button disabled={actionLoading} onClick={() => handleDecideClaim(c.id, "rejected")} className="btn-danger" style={{ padding: "6px 12px", fontSize: "0.75rem" }}>
                                  Reject Claim
                                </button>
                              </div>
                            )}
                          </div>
                          {c.reasoning && <p style={{ fontSize: "0.8rem", color: "var(--text-secondary)", marginTop: 8 }}>{c.reasoning}</p>}
                          {qaList.length > 0 && (
                            <div className="mt-3 space-y-1" style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
                              {qaList.map((pair, i) => (
                                <div key={i}><strong>Q{i + 1}:</strong> {pair.q} — <em>{pair.a}</em></div>
                              ))}
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            </div>
            </div>
          )}

          {/* === DISPUTES === */}
          {activeSection === "disputes" && (
            <div className="space-y-6 animate-slide-up">
              <div>
                <h2 style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "1.6rem", margin: 0, display: "flex", alignItems: "center", gap: 10 }}>
                  <i className="fas fa-gavel" style={{ color: "#0f766e" }}></i>
                  Disputes &amp; Claim Verifications
                </h2>
                <p style={{ color: "var(--text-muted)", fontSize: "0.84rem", margin: "4px 0 0" }}>
                  Manage conflicting claims, verify ownership, and resolve disputes.
                </p>
              </div>

              <div className="grid grid-4">
                {[
                  { label: "Open Cases", value: disputedItems.length + claims.filter(c => c.admin_decision === "pending").length, icon: "fa-folder-open", color: "var(--primary-subtle)", iconColor: "#0f766e", meta: "Awaiting action" },
                  { label: "Under Review", value: claims.filter(c => c.admin_decision === "pending").length, icon: "fa-hourglass-half", color: "var(--warning-subtle)", iconColor: "var(--warning)", meta: "AI claim checks" },
                  { label: "Resolved", value: claims.filter(c => c.admin_decision !== "pending").length + stats.claimed, icon: "fa-circle-check", color: "var(--success-subtle)", iconColor: "var(--success)", meta: "Verified & closed" },
                  { label: "Flagged Disputes", value: disputedItems.length, icon: "fa-triangle-exclamation", color: "var(--danger-subtle)", iconColor: "var(--danger)", meta: "Requires admin decision" },
                ].map((s, i) => (
                  <div key={i} className="stat-card">
                    <div className="flex justify-between items-start">
                      <div>
                        <p className="stat-label">{s.label}</p>
                        <p className="stat-value">{s.value}</p>
                      </div>
                      <div className="stat-icon" style={{ background: s.color, color: s.iconColor }}>
                        <i className={`fas ${s.icon}`}></i>
                      </div>
                    </div>
                    <p className="stat-meta"><span style={{ color: s.iconColor, fontWeight: 700 }}>{s.meta}</span></p>
                  </div>
                ))}
              </div>

              <div className="grid gap-5" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(310px, 1fr))", alignItems: "start" }}>
                {/* Left: Cases List */}
                <div className="card" style={{ padding: "var(--space-5)" }}>
                  <div className="flex flex-wrap gap-2 mb-4">
                    {[
                      { id: "all", label: `All Cases (${disputedItems.length + claims.length})` },
                      { id: "disputed", label: `Disputed (${disputedItems.length})` },
                      { id: "claims", label: `AI Claims (${claims.length})` },
                    ].map((t) => (
                      <button
                        key={t.id}
                        type="button"
                        onClick={() => setDisputeTab(t.id)}
                        className={disputeTab === t.id ? "btn-primary" : "btn-secondary"}
                        style={{ padding: "6px 12px", fontSize: "0.76rem", borderRadius: 999 }}
                      >
                        {t.label}
                      </button>
                    ))}
                  </div>

                  {disputedItems.length === 0 && claims.length === 0 ? (
                    <div className="empty-state" style={{ padding: "28px 12px" }}>
                      <div style={{ width: 52, height: 52, borderRadius: "50%", background: "var(--success-subtle)", color: "var(--success)", display: "flex", alignItems: "center", justifyContent: "center", fontSize: "1.25rem", margin: "0 auto 10px" }}>
                        <i className="fas fa-circle-check"></i>
                      </div>
                      <h4 style={{ margin: "0 0 4px" }}>No Active Disputes</h4>
                      <p style={{ margin: 0, fontSize: "0.82rem", color: "var(--text-muted)" }}>All campus claims are verified. No disputes pending.</p>
                    </div>
                  ) : (
                    <div className="space-y-3">
                      {(disputeTab === "all" || disputeTab === "disputed") && disputedItems.map((item, idx) => (
                        <div
                          key={`disp-${idx}`}
                          onClick={() => setInspectorCase({ kind: "dispute", data: item })}
                          style={{
                            padding: 12,
                            borderRadius: 12,
                            border: inspectorCase?.data?.filename === item.filename ? "1.5px solid #0f766e" : "1px solid var(--border)",
                            background: inspectorCase?.data?.filename === item.filename ? "#f0fdfa" : "var(--bg-surface)",
                            cursor: "pointer",
                          }}
                        >
                          <div className="flex items-center justify-between gap-3">
                            <div className="flex items-center gap-3" style={{ minWidth: 0 }}>
                              <img src={API.getImageUrl(item.filename)} alt="" style={{ width: 44, height: 44, borderRadius: 9, objectFit: "cover", border: "1px solid var(--border)" }}
                                onError={(e) => { e.target.src = "/placeholder.svg"; }} />
                              <div style={{ minWidth: 0 }}>
                                <div style={{ fontWeight: 700, fontSize: "0.86rem" }} className="truncate">{item.description || "Disputed Item"}</div>
                                <div style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>{item.location} · {item.reported_by || "anonymous"}</div>
                              </div>
                            </div>
                            <span className="badge badge-danger">Disputed</span>
                          </div>
                        </div>
                      ))}

                      {(disputeTab === "all" || disputeTab === "claims") && claims.map((c) => (
                        <div
                          key={`claim-${c.id}`}
                          onClick={() => setInspectorCase({ kind: "claim", data: c })}
                          style={{
                            padding: 12,
                            borderRadius: 12,
                            border: inspectorCase?.kind === "claim" && inspectorCase?.data?.id === c.id ? "1.5px solid #0f766e" : "1px solid var(--border)",
                            background: inspectorCase?.kind === "claim" && inspectorCase?.data?.id === c.id ? "#f0fdfa" : "var(--bg-surface)",
                            cursor: "pointer",
                          }}
                        >
                          <div className="flex items-center justify-between gap-3">
                            <div className="flex items-center gap-3" style={{ minWidth: 0 }}>
                              <img src={API.getImageUrl(c.item_filename)} alt="" style={{ width: 44, height: 44, borderRadius: 9, objectFit: "cover", border: "1px solid var(--border)" }}
                                onError={(e) => { e.target.src = "/placeholder.svg"; }} />
                              <div style={{ minWidth: 0 }}>
                                <div style={{ fontWeight: 700, fontSize: "0.86rem" }} className="truncate">{c.claimant_name} ({c.claimant_email})</div>
                                <div style={{ fontSize: "0.72rem", color: "var(--text-muted)" }} className="truncate">
                                  Agent: {String(c.recommendation || "pending").toUpperCase()} ({Math.round((c.confidence || 0) * 100)}%)
                                </div>
                              </div>
                            </div>
                            <span className={`badge ${c.admin_decision === "approved" ? "badge-success" : c.admin_decision === "rejected" ? "badge-danger" : "badge-warning"}`}>
                              {String(c.admin_decision || "pending").toUpperCase()}
                            </span>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                {/* Right: Dispute / Claim Details Inspector */}
                <div className="card" style={{ padding: "var(--space-5)" }}>
                  <h3 style={{ margin: "0 0 12px", fontSize: "1rem", fontWeight: 700 }}>Dispute &amp; Claim Details</h3>
                  {!inspectorCase ? (
                    <p style={{ color: "var(--text-muted)", fontSize: "0.84rem", margin: 0 }}>
                      Select a disputed item or AI verification claim on the left to inspect evidence and take action.
                    </p>
                  ) : inspectorCase.kind === "dispute" ? (
                    <div className="space-y-4">
                      <div className="flex items-center gap-3">
                        <img src={API.getImageUrl(inspectorCase.data.filename)} alt="" style={{ width: 64, height: 64, borderRadius: 12, objectFit: "cover", border: "1px solid var(--border)" }}
                          onError={(e) => { e.target.src = "/placeholder.svg"; }} />
                        <div>
                          <span className="badge badge-danger mb-1">Disputed</span>
                          <h4 style={{ margin: 0, fontSize: "0.95rem" }}>{inspectorCase.data.description || "Item"}</h4>
                          <p style={{ margin: "2px 0 0", fontSize: "0.75rem", color: "var(--text-muted)" }}>{inspectorCase.data.location}</p>
                        </div>
                      </div>
                      <div className="flex gap-2">
                        <button onClick={() => setSelectedDispute(inspectorCase.data)} className="btn-primary flex-1" style={{ padding: "8px 12px", fontSize: "0.78rem", background: "#0f766e" }}>
                          Resolve Dispute
                        </button>
                        <button onClick={() => { handleUpdateStatus(inspectorCase.data.filename, "held"); setInspectorCase(null); }} className="btn-secondary flex-1" style={{ padding: "8px 12px", fontSize: "0.78rem" }}>
                          Restore Held
                        </button>
                      </div>
                    </div>
                  ) : (
                    (() => {
                      const c = inspectorCase.data;
                      const qaList = (() => {
                        try {
                          const qs = JSON.parse(c.questions_json || "[]");
                          const ans = JSON.parse(c.answers_json || "[]");
                          return qs.map((q, idx) => ({ q, a: ans[idx] || "Pending" }));
                        } catch { return []; }
                      })();
                      return (
                        <div className="space-y-3">
                          <div className="flex items-center gap-3">
                            <img src={API.getImageUrl(c.item_filename)} alt="" style={{ width: 58, height: 58, borderRadius: 10, objectFit: "cover", border: "1px solid var(--border)" }}
                              onError={(e) => { e.target.src = "/placeholder.svg"; }} />
                            <div>
                              <div style={{ fontWeight: 700, fontSize: "0.92rem" }}>{c.claimant_name}</div>
                              <div style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>{c.claimant_email}</div>
                            </div>
                          </div>
                          {c.reasoning && <p style={{ fontSize: "0.8rem", color: "var(--text-secondary)", margin: 0 }}>{c.reasoning}</p>}
                          {qaList.length > 0 && (
                            <div className="space-y-1" style={{ fontSize: "0.76rem", color: "var(--text-muted)", background: "var(--bg-surface)", padding: 10, borderRadius: 10 }}>
                              {qaList.map((pair, i) => (
                                <div key={i}><strong>Q{i + 1}:</strong> {pair.q} — <em>{pair.a}</em></div>
                              ))}
                            </div>
                          )}
                          {c.admin_decision === "pending" && (
                            <div className="flex gap-2 pt-1">
                              <button disabled={actionLoading} onClick={() => handleDecideClaim(c.id, "approved")} className="btn-success flex-1" style={{ padding: "8px 12px", fontSize: "0.78rem" }}>
                                Approve Claim
                              </button>
                              <button disabled={actionLoading} onClick={() => handleDecideClaim(c.id, "rejected")} className="btn-danger flex-1" style={{ padding: "8px 12px", fontSize: "0.78rem" }}>
                                Reject Claim
                              </button>
                            </div>
                          )}
                        </div>
                      );
                    })()
                  )}
                </div>
              </div>
            </div>
          )}

          {/* === ANALYTICS === */}
          {activeSection === "analytics" && (
            <div className="space-y-6 animate-slide-up">
              <div className="flex justify-between items-center flex-wrap gap-3">
                <div>
                  <h2 style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "1.6rem", margin: 0, display: "flex", alignItems: "center", gap: 10 }}>
                    <i className="fas fa-chart-line" style={{ color: "#0f766e" }}></i>
                    Trends &amp; Analytics
                  </h2>
                  <p style={{ color: "var(--text-muted)", fontSize: "0.84rem", margin: "4px 0 0" }}>
                    Platform usage, recovery performance, and category insights.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => handleDownloadSystemReport("Trends_Analytics_Export")}
                  className="btn-secondary"
                  style={{ padding: "8px 16px", fontSize: "0.8rem" }}
                >
                  <i className="fas fa-download mr-2"></i>Export CSV
                </button>
              </div>

              <div className="grid grid-4">
                {[
                  { label: "Total Reports", value: stats.total, icon: "fa-box", color: "var(--primary-subtle)", iconColor: "#0f766e" },
                  { label: "Items Recovered", value: stats.claimed, icon: "fa-circle-check", color: "var(--success-subtle)", iconColor: "var(--success)" },
                  { label: "QR Registry Items", value: analyticsData?.summary?.registered_belongings ?? 0, icon: "fa-qrcode", color: "var(--info-subtle)", iconColor: "#0f766e" },
                  { label: "Active Users", value: stats.activeUsers, icon: "fa-users", color: "var(--warning-subtle)", iconColor: "var(--warning)" },
                ].map((s, i) => (
                  <div key={i} className="stat-card">
                    <div className="flex justify-between items-start">
                      <div>
                        <p className="stat-label">{s.label}</p>
                        <p className="stat-value">{s.value}</p>
                      </div>
                      <div className="stat-icon" style={{ background: s.color, color: s.iconColor }}>
                        <i className={`fas ${s.icon}`}></i>
                      </div>
                    </div>
                  </div>
                ))}
              </div>

              <div className="grid gap-5" style={{ gridTemplateColumns: "minmax(0, 1.6fr) minmax(0, 1fr)", alignItems: "start" }}>
                {/* Area Trend Chart */}
                <div className="card" style={{ padding: "var(--space-6)" }}>
                  <div className="flex justify-between items-center flex-wrap gap-2 mb-4">
                    <h3 style={{ margin: 0, fontSize: "1rem", fontWeight: 700 }}>
                      <i className="fas fa-chart-line mr-2" style={{ color: "#0f766e" }}></i>
                      Reports &amp; Recoveries Over Time
                    </h3>
                    <div className="flex items-center gap-3" style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
                      <span><span style={{ display: "inline-block", width: 8, height: 8, borderRadius: "50%", background: "#0f766e", marginRight: 5 }} />Reports</span>
                      <span><span style={{ display: "inline-block", width: 8, height: 8, borderRadius: "50%", background: "#2dd4bf", marginRight: 5 }} />Recovered</span>
                    </div>
                  </div>
                  {(() => {
                    const maxVal = Math.max(4, ...trendSeries.map((d) => Math.max(d.reported, d.recovered)));
                    const w = 520;
                    const h = 180;
                    const padX = 28;
                    const padY = 18;
                    const stepX = (w - padX * 2) / Math.max(1, trendSeries.length - 1);
                    const ptsRep = trendSeries.map((d, i) => `${padX + i * stepX},${h - padY - (d.reported / maxVal) * (h - padY * 2)}`).join(" ");
                    const ptsRec = trendSeries.map((d, i) => `${padX + i * stepX},${h - padY - (d.recovered / maxVal) * (h - padY * 2)}`).join(" ");
                    const areaRep = `${padX},${h - padY} ${ptsRep} ${padX + (trendSeries.length - 1) * stepX},${h - padY}`;
                    return (
                      <svg viewBox={`0 0 ${w} ${h + 22}`} style={{ width: "100%", height: "auto", display: "block" }}>
                        <defs>
                          <linearGradient id="trendsAreaTeal" x1="0" y1="0" x2="0" y2="1">
                            <stop offset="0%" stopColor="#0f766e" stopOpacity="0.22" />
                            <stop offset="100%" stopColor="#0f766e" stopOpacity="0.01" />
                          </linearGradient>
                        </defs>
                        {[0, 0.5, 1].map((t, idx) => {
                          const y = h - padY - t * (h - padY * 2);
                          return (
                            <g key={idx}>
                              <line x1={padX} y1={y} x2={w - padX} y2={y} stroke="#e2e8f0" strokeDasharray="3 3" />
                              <text x={4} y={y + 4} fontSize="10" fill="#94a3b8">{Math.round(t * maxVal)}</text>
                            </g>
                          );
                        })}
                        <polygon points={areaRep} fill="url(#trendsAreaTeal)" />
                        <polyline fill="none" stroke="#0f766e" strokeWidth="2.4" points={ptsRep} />
                        <polyline fill="none" stroke="#2dd4bf" strokeWidth="2.2" points={ptsRec} />
                        {trendSeries.map((d, i) => {
                          const cx = padX + i * stepX;
                          const cyRep = h - padY - (d.reported / maxVal) * (h - padY * 2);
                          const cyRec = h - padY - (d.recovered / maxVal) * (h - padY * 2);
                          return (
                            <g key={i}>
                              <circle cx={cx} cy={cyRep} r="3.5" fill="#ffffff" stroke="#0f766e" strokeWidth="2" />
                              <circle cx={cx} cy={cyRec} r="3.2" fill="#ffffff" stroke="#2dd4bf" strokeWidth="2" />
                              <text x={cx} y={h + 8} textAnchor="middle" fontSize="10" fill="#64748b">{d.label}</text>
                            </g>
                          );
                        })}
                      </svg>
                    );
                  })()}
                </div>

                {/* Dynamic Donut Chart */}
                <div className="card">
                  <div className="card-body" style={{ padding: "var(--space-6)" }}>
                    <div className="section-header mb-5">
                      <i className="fas fa-chart-pie"></i><h3 style={{ fontSize: "1rem" }}>Category Breakdown</h3>
                    </div>
                    <div className="flex items-center justify-around gap-6" style={{ flexWrap: "wrap" }}>
                      <div className="relative" style={{ width: 160, height: 160 }}>
                        <svg viewBox="0 0 36 36" style={{ width: "100%", height: "100%", transform: "rotate(-90deg)" }}>
                          <circle cx="18" cy="18" r="15.915" fill="none" stroke="var(--bg-elevated)" strokeWidth="3.4" />
                          {categoryBreakdown.map((seg, idx) => (
                            <circle
                              key={idx}
                              cx="18"
                              cy="18"
                              r="15.915"
                              fill="none"
                              stroke={seg.color}
                              strokeWidth="3.4"
                              strokeDasharray={seg.dash}
                              strokeDashoffset={seg.offset}
                            />
                          ))}
                        </svg>
                        <div className="absolute" style={{ top: "50%", left: "50%", transform: "translate(-50%, -50%)", textAlign: "center" }}>
                          <span style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "1.5rem", fontWeight: 800, color: "var(--text-primary)" }}>{items.length}</span>
                          <span className="stat-label" style={{ display: "block" }}>Reports</span>
                        </div>
                      </div>
                      <div className="space-y-2">
                        {categoryBreakdown.length === 0 ? (
                          <p style={{ color: "var(--text-muted)", fontSize: "0.82rem" }}>No category data yet.</p>
                        ) : categoryBreakdown.map((l, i) => (
                          <div key={i} className="flex items-center justify-between gap-4" style={{ minWidth: 160 }}>
                            <div className="flex items-center gap-2">
                              <span style={{ width: 10, height: 10, borderRadius: 3, background: l.color, display: "block" }}></span>
                              <span style={{ fontSize: "0.78rem", fontWeight: 700, color: "var(--text-primary)" }}>{l.label}</span>
                            </div>
                            <span style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>{l.count} ({l.pct}%)</span>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                </div>
              </div>

              <div className="grid grid-2" style={{ alignItems: "start" }}>
                {/* Location Insights */}
                <div className="card">
                  <div className="card-body" style={{ padding: "var(--space-6)" }}>
                    <div className="section-header mb-5">
                      <i className="fas fa-map-marked-alt text-primary"></i><h3 style={{ fontSize: "1rem" }}>Location Insights</h3>
                    </div>
                    {hotspots.length === 0 ? (
                      <p style={{ color: "var(--text-muted)", fontSize: "0.85rem" }}>No location data available.</p>
                    ) : (
                      <div className="space-y-4">
                        {hotspots.map((h, idx) => (
                          <div key={idx}>
                            <div className="flex justify-between items-center mb-1">
                              <span style={{ fontSize: "0.85rem", fontWeight: 700, color: "var(--text-primary)" }}>{h.location}</span>
                              <span style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>{h.count} ({h.percentage}%)</span>
                            </div>
                            <div style={{ width: "100%", height: 8, background: "var(--bg-elevated)", borderRadius: "var(--radius-full)", overflow: "hidden" }}>
                              <div style={{
                                width: `${h.percentage}%`,
                                height: "100%",
                                background: "linear-gradient(90deg, #0f766e, #2dd4bf)",
                                borderRadius: "var(--radius-full)"
                              }}></div>
                            </div>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </div>

              {analyticsData?.suggestions?.length > 0 && (
                <div className="card" style={{ padding: "var(--space-5)", borderLeft: "4px solid #0f766e" }}>
                  <h3 style={{ margin: "0 0 10px", fontSize: "0.95rem" }}>
                    <i className="fas fa-bolt" style={{ color: "#0f766e", marginRight: 8 }}></i>
                    Key Trends &amp; Recommendations
                  </h3>
                  <div className="space-y-2">
                    {analyticsData.suggestions.map((s, idx) => (
                      <div key={idx} style={{ padding: "10px 12px", borderRadius: 10, background: "var(--bg-surface)", border: "1px solid var(--border-subtle)", fontSize: "0.82rem", color: "var(--text-secondary)" }}>
                        {s}
                      </div>
                    ))}
                  </div>
                </div>
              )}
              </div>
            </div>
          )}

          {/* === REPORTS === */}
          {activeSection === "reports" && (
            <div className="space-y-6 animate-slide-up">
              <div>
                <h2 style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "1.6rem", margin: 0, display: "flex", alignItems: "center", gap: 10 }}>
                  <i className="fas fa-file-invoice" style={{ color: "#0f766e" }}></i>
                  Reports
                </h2>
                <p style={{ color: "var(--text-muted)", fontSize: "0.84rem", margin: "4px 0 0" }}>
                  Generate, manage, and download system reports for inventory, claims, users, and activity.
                </p>
              </div>

              <div className="grid grid-4">
                {[
                  { label: "Total Items", value: stats.total, icon: "fa-box", color: "var(--primary-subtle)", iconColor: "#0f766e" },
                  { label: "Recovered Items", value: stats.claimed, icon: "fa-circle-check", color: "var(--success-subtle)", iconColor: "var(--success)" },
                  { label: "Lost Reports", value: lostCount, icon: "fa-flag", color: "var(--info-subtle)", iconColor: "#0f766e" },
                  { label: "Active Users", value: stats.activeUsers, icon: "fa-users", color: "var(--warning-subtle)", iconColor: "var(--warning)" },
                ].map((s, i) => (
                  <div key={i} className="stat-card">
                    <div className="flex justify-between items-start">
                      <div>
                        <p className="stat-label">{s.label}</p>
                        <p className="stat-value">{s.value}</p>
                      </div>
                      <div className="stat-icon" style={{ background: s.color, color: s.iconColor }}>
                        <i className={`fas ${s.icon}`}></i>
                      </div>
                    </div>
                  </div>
                ))}
              </div>

              <div className="card" style={{ padding: "var(--space-5)" }}>
                <h3 style={{ margin: "0 0 4px", fontSize: "1rem", fontWeight: 700 }}>Generate Report</h3>
                <p style={{ margin: "0 0 14px", fontSize: "0.8rem", color: "var(--text-muted)" }}>
                  Create a custom CSV report by selecting the type and filters.
                </p>
                <div className="grid gap-3 items-end" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(170px, 1fr))" }}>
                  <div>
                    <label style={{ display: "block", fontSize: "0.75rem", fontWeight: 700, marginBottom: 6 }}>Report Type *</label>
                    <select value={reportType} onChange={(e) => setReportType(e.target.value)}>
                      <option>Inventory Report</option>
                      <option>Recovery Summary</option>
                      <option>Disputes &amp; Claims</option>
                      <option>Lost Reports Log</option>
                    </select>
                  </div>
                  <div>
                    <label style={{ display: "block", fontSize: "0.75rem", fontWeight: 700, marginBottom: 6 }}>Category</label>
                    <select value={reportCat} onChange={(e) => setReportCat(e.target.value)}>
                      <option value="All">All Categories</option>
                      {["Electronics", "Bottles", "ID Cards", "Bags", "Books", "Accessories", "Others"].map((c) => (
                        <option key={c} value={c}>{c}</option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label style={{ display: "block", fontSize: "0.75rem", fontWeight: 700, marginBottom: 6 }}>Location</label>
                    <select value={reportLoc} onChange={(e) => setReportLoc(e.target.value)}>
                      <option value="All">All Locations</option>
                      {uniqueLocations.map((loc) => <option key={loc} value={loc}>{loc}</option>)}
                    </select>
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      const newRep = {
                        id: Date.now(),
                        name: `${reportType} (${reportCat})`,
                        type: reportType.split(" ")[0],
                        range: "Current Snapshot",
                        by: "Admin",
                        status: "Ready",
                      };
                      setGeneratedReports((prev) => [newRep, ...prev]);
                      handleDownloadSystemReport(newRep.name);
                    }}
                    className="btn-primary"
                    style={{ height: 42, background: "#0f766e" }}
                  >
                    <i className="fas fa-play mr-2"></i>Generate Report
                  </button>
                </div>
              </div>

              <div className="grid gap-5" style={{ gridTemplateColumns: "minmax(0, 1.8fr) minmax(0, 1fr)", alignItems: "start" }}>
                <div className="card" style={{ padding: "var(--space-5)" }}>
                  <h3 style={{ margin: "0 0 14px", fontSize: "1rem", fontWeight: 700 }}>
                    Generated Reports ({generatedReports.length})
                  </h3>
                  <div className="space-y-2">
                    {generatedReports.map((rep) => (
                      <div key={rep.id} className="flex items-center justify-between gap-3 flex-wrap" style={{ padding: "12px 14px", borderRadius: 12, border: "1px solid var(--border)", background: "var(--bg-surface)" }}>
                        <div className="flex items-center gap-3">
                          <i className="far fa-file-lines" style={{ color: "#0f766e", fontSize: "1.1rem" }}></i>
                          <div>
                            <div style={{ fontWeight: 700, fontSize: "0.86rem" }}>{rep.name}</div>
                            <div style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>{rep.type} · {rep.range} · {rep.by}</div>
                          </div>
                        </div>
                        <div className="flex items-center gap-2">
                          <span className="badge badge-success">{rep.status}</span>
                          <button
                            type="button"
                            onClick={() => handleDownloadSystemReport(rep.name)}
                            className="btn-secondary"
                            style={{ padding: "6px 12px", fontSize: "0.75rem" }}
                          >
                            <i className="fas fa-download mr-1"></i>CSV
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="card" style={{ padding: "var(--space-5)" }}>
                  <h3 style={{ margin: "0 0 14px", fontSize: "1rem", fontWeight: 700 }}>
                    <i className="fas fa-download mr-2" style={{ color: "#0f766e" }}></i>Recent Exports
                  </h3>
                  <div className="space-y-3">
                    {generatedReports.slice(0, 4).map((rep) => (
                      <div key={`exp-${rep.id}`} className="flex items-center justify-between gap-2" style={{ padding: "8px 10px", borderRadius: 10, background: "var(--bg-surface)" }}>
                        <div style={{ minWidth: 0 }}>
                          <div className="truncate" style={{ fontWeight: 700, fontSize: "0.82rem" }}>{rep.name}.csv</div>
                          <div style={{ fontSize: "0.7rem", color: "var(--text-muted)" }}>{rep.range}</div>
                        </div>
                        <button
                          type="button"
                          onClick={() => handleDownloadSystemReport(rep.name)}
                          className="btn-secondary"
                          style={{ padding: "4px 10px", fontSize: "0.72rem", flexShrink: 0 }}
                        >
                          CSV
                        </button>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* === CHAT === */}
          {activeSection === "chat" && <CampusChat />}
        </div>
      </main>

      {/* Resolve Dispute Modal */}
      {selectedDispute && (
        <div className="modal-overlay">
          <div className="modal-card">
            <div className="modal-header">
              <div>
                <h3>Resolve Dispute Claim</h3>
                <p>Provide claim details to sign off dispute</p>
              </div>
              <button className="modal-close" onClick={() => setSelectedDispute(null)}>
                <i className="fas fa-times"></i>
              </button>
            </div>
            <div className="modal-body">
              <form onSubmit={handleResolveDispute} className="space-y-4">
                <div className="flex gap-4" style={{ padding: "var(--space-3)", background: "var(--bg-surface)", borderRadius: "var(--radius-xl)", border: "1px solid var(--border-subtle)" }}>
                  <div style={{ width: 56, height: 56, borderRadius: "var(--radius-md)", background: "var(--bg-elevated)", border: "1px solid var(--border)", overflow: "hidden", flexShrink: 0, display: "flex", alignItems: "center", justifyContent: "center" }}>
                    <img src={API.getImageUrl(selectedDispute.filename)} alt="" style={{ width: "100%", height: "100%", objectFit: "contain", padding: 2 }}
                      onError={(e) => { e.target.src = "/placeholder.svg"; }} />
                  </div>
                  <div>
                    <span className="badge badge-primary mb-1">{selectedDispute.category}</span>
                    <p style={{ fontWeight: 700, color: "var(--text-primary)", fontSize: "0.9rem" }} className="line-clamp-1">{selectedDispute.description}</p>
                    <p style={{ fontSize: "0.7rem", color: "var(--text-muted)" }}>Reporter: {selectedDispute.reported_by}</p>
                  </div>
                </div>

                <div>
                  <label style={{ display: "block", fontSize: "0.7rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.05em", color: "var(--text-muted)", marginBottom: 6 }}>
                    Resolution: Claimant Name
                  </label>
                  <input type="text" placeholder="Claimant Student Name" value={resolutionClaimant} onChange={(e) => setResolutionClaimant(e.target.value)} required />
                </div>

                <div>
                  <label style={{ display: "block", fontSize: "0.7rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.05em", color: "var(--text-muted)", marginBottom: 6 }}>
                    Resolution: Claimant Roll Number
                  </label>
                  <input type="text" placeholder="E.g., 2023504" value={resolutionRoll} onChange={(e) => setResolutionRoll(e.target.value)} required />
                </div>

                <button type="submit" disabled={actionLoading} className="btn-success btn-full btn-lg" style={{ marginTop: "var(--space-4)" }}>
                  {actionLoading ? (
                    <><i className="fas fa-circle-notch fa-spin"></i><span>Resolving...</span></>
                  ) : (
                    <><i className="fas fa-check-circle"></i><span>Approve Release & Claim</span></>
                  )}
                </button>
              </form>
            </div>
          </div>
        </div>
      )}
      {/* Full Item Details Modal */}
      {detailItem && createPortal(
        <div className="modal-overlay" onClick={() => setDetailItem(null)}>
          <div className="modal-card" style={{ maxWidth: 520, background: "#ffffff" }} onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <div>
                <h3>Full Item Details</h3>
                <p>{detailItem.category || "Others"} · {detailItem.location || "Campus"}</p>
              </div>
              <button className="modal-close" onClick={() => setDetailItem(null)}>
                <i className="fas fa-times"></i>
              </button>
            </div>
            <div className="modal-body space-y-4">
              <div style={{ width: "100%", height: 220, borderRadius: 12, overflow: "hidden", background: "#f1f5f9", border: "1px solid var(--border)" }}>
                <img
                  src={API.getImageUrl(detailItem.filename)}
                  alt={detailItem.description || "Item"}
                  style={{ width: "100%", height: "100%", objectFit: "contain" }}
                  onError={(e) => { e.target.src = "/placeholder.svg"; }}
                />
              </div>

              {Array.isArray(detailItem.extra_filenames) && detailItem.extra_filenames.length > 0 && (
                <div className="flex gap-2 flex-wrap">
                  {detailItem.extra_filenames.map((ef, idx) => (
                    <img
                      key={idx}
                      src={API.getImageUrl(ef)}
                      alt="Extra angle"
                      style={{ width: 64, height: 64, objectFit: "cover", borderRadius: 8, border: "1px solid var(--border)" }}
                      onError={(e) => { e.target.style.display = "none"; }}
                    />
                  ))}
                </div>
              )}

              <div className="flex items-center justify-between gap-2 flex-wrap">
                <span className="badge badge-info">{detailItem.category || "Others"}</span>
                <span className={`badge ${detailItem.status === "claimed" ? "badge-success" : detailItem.status === "disputed" ? "badge-danger" : "badge-primary"}`}>
                  {(detailItem.status || "held").toUpperCase()}
                </span>
              </div>

              <div>
                <div style={{ fontSize: "0.72rem", fontWeight: 700, color: "var(--text-muted)", textTransform: "uppercase" }}>Description</div>
                <p style={{ margin: "4px 0 0", fontWeight: 600, fontSize: "0.95rem" }}>{detailItem.description || "No description provided"}</p>
              </div>

              <div className="grid gap-3" style={{ gridTemplateColumns: "1fr 1fr", fontSize: "0.82rem" }}>
                <div>
                  <span style={{ color: "var(--text-muted)", display: "block", fontSize: "0.72rem" }}>Location</span>
                  <strong>{detailItem.location || "Not specified"}</strong>
                </div>
                <div>
                  <span style={{ color: "var(--text-muted)", display: "block", fontSize: "0.72rem" }}>Date Logged</span>
                  <strong>{detailItem.timestamp ? new Date(detailItem.timestamp * 1000).toLocaleString() : "Recently"}</strong>
                </div>
                <div>
                  <span style={{ color: "var(--text-muted)", display: "block", fontSize: "0.72rem" }}>Reported By</span>
                  <strong style={{ wordBreak: "break-all" }}>{detailItem.reported_by || "anonymous"}</strong>
                </div>
                <div>
                  <span style={{ color: "var(--text-muted)", display: "block", fontSize: "0.72rem" }}>Contact</span>
                  <strong style={{ wordBreak: "break-all" }}>{detailItem.contact || "Not provided"}</strong>
                </div>
              </div>

              {detailItem.time_window && (
                <div style={{ fontSize: "0.82rem" }}>
                  <span style={{ color: "var(--text-muted)", display: "block", fontSize: "0.72rem" }}>Approximate Time Window</span>
                  <strong>{detailItem.time_window}</strong>
                </div>
              )}

              {detailItem.hidden_detail && (
                <div style={{ padding: "10px 12px", borderRadius: 10, background: "#fefce8", border: "1px solid #fde68a", fontSize: "0.82rem" }}>
                  <strong style={{ display: "block", color: "#92400e", fontSize: "0.72rem", textTransform: "uppercase" }}>Private Verification Detail</strong>
                  <span style={{ color: "#78350f" }}>{detailItem.hidden_detail}</span>
                </div>
              )}

              {detailItem.claimed_by_name && (
                <div style={{ padding: "10px 12px", borderRadius: 10, background: "#ecfdf5", border: "1px solid #a7f3d0", fontSize: "0.82rem" }}>
                  <strong style={{ color: "#065f46" }}>Claimed By:</strong> {detailItem.claimed_by_name} ({detailItem.claimed_by || "N/A"})
                </div>
              )}

              <div className="flex gap-2 flex-wrap pt-2">
                {detailItem.status !== "claimed" && (
                  <button
                    onClick={() => { handleUpdateStatus(detailItem.filename, "claimed", "Verified Owner", "CLAIMED_BY_ADMIN"); setDetailItem(null); }}
                    className="btn-primary"
                    style={{ flex: 1, fontSize: "0.8rem", background: "#0f766e" }}
                  >
                    Mark Claimed
                  </button>
                )}
                {(detailItem.status === "held" || !detailItem.status) && (
                  <button
                    onClick={() => { handleUpdateStatus(detailItem.filename, "disputed"); setDetailItem(null); }}
                    className="btn-secondary"
                    style={{ flex: 1, fontSize: "0.8rem" }}
                  >
                    Flag Disputed
                  </button>
                )}
                <button
                  onClick={() => { handleDeleteItem(detailItem.filename); setDetailItem(null); }}
                  className="btn-danger"
                  style={{ fontSize: "0.8rem" }}
                >
                  Delete
                </button>
              </div>
            </div>
          </div>
        </div>,
        document.body
      )}
    </div>
  );
}
