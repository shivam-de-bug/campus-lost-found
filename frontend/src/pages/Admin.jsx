import { useState, useEffect, useMemo } from "react";
import { createPortal } from "react-dom";
import { Link, useNavigate } from "react-router-dom";
import API from "../api/apiClient";
import { useToast } from "../components/ToastContext";
import Sidebar from "../components/Sidebar";
import CampusChat from "../components/CampusChat";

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
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedDispute, setSelectedDispute] = useState(null);
  const [detailItem, setDetailItem] = useState(null);
  const [resolutionClaimant, setResolutionClaimant] = useState("");
  const [resolutionRoll, setResolutionRoll] = useState("");
  const [actionLoading, setActionLoading] = useState(false);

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

  const filteredItems = items.filter(item => {
    const matchesStatus = statusFilter === "all" || (item.status || "held") === statusFilter;
    const matchesSearch =
      (item.description || "").toLowerCase().includes(searchQuery.toLowerCase()) ||
      (item.location || "").toLowerCase().includes(searchQuery.toLowerCase()) ||
      (item.category || "").toLowerCase().includes(searchQuery.toLowerCase());
    return matchesStatus && matchesSearch;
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
              {/* Stats */}
              <div className="grid grid-4">
                {[
                  { label: "Total Items", value: stats.total, icon: "fa-box", color: "var(--primary-subtle)", iconColor: "var(--primary-light)", meta: `${stats.held} active held` },
                  { label: "Handed Over", value: stats.claimed, icon: "fa-circle-check", color: "var(--success-subtle)", iconColor: "var(--success)", meta: `${stats.total > 0 ? Math.round((stats.claimed / stats.total) * 100) : 0}% success rate` },
                  { label: "Active Disputes", value: stats.disputed, icon: "fa-gavel", color: "var(--danger-subtle)", iconColor: "var(--danger)", meta: "Requires review" },
                  { label: "Active Users", value: stats.activeUsers, icon: "fa-users", color: "var(--warning-subtle)", iconColor: "var(--warning)", meta: "Registered members" },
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

              {/* Recent Logs + Model Parameters */}
              <div className="grid-dashboard">
                <div className="card">
                  <div className="card-body" style={{ padding: "var(--space-6)" }}>
                    <div className="section-header" style={{ marginBottom: "var(--space-5)" }}>
                      <i className="fas fa-clock"></i><h3 style={{ fontSize: "1rem" }}>Recent Logs</h3>
                    </div>
                    {items.length === 0 ? (
                      <p style={{ color: "var(--text-muted)", textAlign: "center", padding: "var(--space-8) 0" }}>No recent logs available</p>
                    ) : (
                      <div className="space-y-3">
                        {items.slice(-5).reverse().map((item, idx) => (
                          <div
                            key={idx}
                            onClick={() => setDetailItem(item)}
                            className="flex items-center justify-between"
                            style={{ padding: "var(--space-3)", background: "var(--bg-surface)", borderRadius: "var(--radius-lg)", transition: "background var(--transition-fast)", cursor: "pointer" }}
                          >
                            <div className="flex items-center gap-3" style={{ minWidth: 0 }}>
                              <img src={API.getImageUrl(item.filename)} alt="" style={{ width: 44, height: 44, borderRadius: "var(--radius-md)", objectFit: "cover", border: "1px solid var(--border)", flexShrink: 0 }}
                                onError={(e) => { e.target.src = "/placeholder.svg"; }} />
                              <div style={{ minWidth: 0 }}>
                                <p style={{ fontWeight: 700, color: "var(--text-primary)", fontSize: "0.85rem" }} className="line-clamp-1">{item.description || "Found Item"}</p>
                                <p style={{ fontSize: "0.7rem", color: "var(--text-muted)", display: "flex", alignItems: "center", gap: 4, marginTop: 2 }}>
                                  <i className="fas fa-map-pin"></i>{item.location}
                                </p>
                              </div>
                            </div>
                            <span className={`badge ${item.status === "claimed" ? "badge-success" : item.status === "disputed" ? "badge-danger" : "badge-primary"}`}>
                              {item.status || "held"}
                            </span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </div>

              </div>
            </div>
          )}

          {/* === ITEMS === */}
          {activeSection === "items" && (
            <div className="card animate-slide-up">
              <div className="card-body" style={{ padding: "var(--space-6)" }}>
                <div className="flex justify-between items-center flex-wrap gap-4 mb-5">
                  <h3 style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "1.1rem", margin: 0 }}>Inventory Management</h3>
                  <div className="flex gap-3">
                    <div className="input-icon-wrapper">
                      <span className="input-icon"><i className="fas fa-search"></i></span>
                      <input type="text" placeholder="Search inventory..." value={searchQuery} onChange={(e) => setSearchQuery(e.target.value)} style={{ width: 200, paddingLeft: "2.5rem" }} />
                    </div>
                    <select value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)} style={{ width: 140 }}>
                      <option value="all">All Statuses</option>
                      <option value="held">Held</option>
                      <option value="claimed">Claimed</option>
                      <option value="disputed">Disputed</option>
                    </select>
                  </div>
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
                          <th>Preview</th>
                          <th>Item Details</th>
                          <th>Location</th>
                          <th>Reporter</th>
                          <th>Status</th>
                          <th style={{ textAlign: "center" }}>Actions</th>
                        </tr>
                      </thead>
                      <tbody>
                        {filteredItems.map((item, idx) => (
                          <tr key={idx} onClick={() => setDetailItem(item)} style={{ cursor: "pointer" }}>
                            <td>
                              <img src={API.getImageUrl(item.filename)} alt="" style={{ width: 44, height: 44, borderRadius: "var(--radius-md)", objectFit: "cover", border: "1px solid var(--border)" }}
                                onError={(e) => { e.target.src = "/placeholder.svg"; }} />
                            </td>
                            <td>
                              <div style={{ fontWeight: 700, color: "var(--text-primary)" }}>{item.description || "Unidentified"}</div>
                              <div style={{ fontSize: "0.7rem", color: "var(--accent)", fontWeight: 600 }}>{item.category || "General"}</div>
                            </td>
                            <td>{item.location}</td>
                            <td><span className="font-mono text-xs">{item.reported_by || "anonymous"}</span></td>
                            <td>
                              <span className={`badge ${item.status === "claimed" ? "badge-success" : item.status === "disputed" ? "badge-danger" : "badge-primary"}`}>
                                {item.status || "held"}
                              </span>
                            </td>
                            <td onClick={(e) => e.stopPropagation()}>
                              <div className="flex gap-2 justify-center">
                                {item.status !== "claimed" && (
                                  <button onClick={() => handleUpdateStatus(item.filename, "claimed", "Verified Owner", "CLAIMED_BY_ADMIN")} className="btn-icon" style={{ color: "var(--success)", background: "var(--success-subtle)", borderColor: "rgba(16,185,129,0.15)" }} title="Mark Claimed">
                                    <i className="fas fa-circle-check"></i>
                                  </button>
                                )}
                                {(item.status === "held" || !item.status) && (
                                  <button onClick={() => handleUpdateStatus(item.filename, "disputed")} className="btn-icon" style={{ color: "var(--danger)", background: "var(--danger-subtle)", borderColor: "rgba(239,68,68,0.15)" }} title="Flag Disputed">
                                    <i className="fas fa-gavel"></i>
                                  </button>
                                )}
                                {(item.status === "disputed" || item.status === "claimed") && (
                                  <button onClick={() => handleUpdateStatus(item.filename, "held")} className="btn-icon" title="Restore Held">
                                    <i className="fas fa-undo"></i>
                                  </button>
                                )}
                                <button onClick={() => handleDeleteItem(item.filename)} className="btn-icon" style={{ color: "var(--danger)", background: "var(--danger-subtle)", borderColor: "rgba(239,68,68,0.15)" }} title="Delete Item">
                                  <i className="fas fa-trash-can"></i>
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
          )}

          {/* === DISPUTES === */}
          {activeSection === "disputes" && (
            <div className="card animate-slide-up">
              <div className="card-body" style={{ padding: "var(--space-6)" }}>
                <div className="section-header mb-5">
                  <i className="fas fa-gavel text-danger"></i>
                  <h3>Active Disputes</h3>
                </div>
                {disputedItems.length === 0 ? (
                  <div className="empty-state">
                    <div style={{ width: 64, height: 64, borderRadius: "50%", background: "var(--success-subtle)", color: "var(--success)", display: "flex", alignItems: "center", justifyContent: "center", fontSize: "1.5rem", margin: "0 auto var(--space-4)", border: "1px solid rgba(16,185,129,0.15)" }}>
                      <i className="fas fa-circle-check"></i>
                    </div>
                    <h3>No Active Disputes</h3>
                    <p>All campus claims are verified. No disputes pending.</p>
                  </div>
                ) : (
                  <div className="grid grid-2">
                    {disputedItems.map((item, idx) => (
                      <div key={idx} style={{ background: "var(--bg-surface)", border: "1px solid var(--border)", borderRadius: "var(--radius-xl)", padding: "var(--space-5)", display: "flex", flexDirection: "column", justifyContent: "space-between" }}>
                        <div className="flex gap-4">
                          <div style={{ width: 72, height: 72, borderRadius: "var(--radius-lg)", background: "var(--bg-elevated)", border: "1px solid var(--border)", flexShrink: 0, overflow: "hidden", display: "flex", alignItems: "center", justifyContent: "center" }}>
                            <img src={API.getImageUrl(item.filename)} alt="" style={{ width: "100%", height: "100%", objectFit: "contain", padding: 4 }}
                              onError={(e) => { e.target.src = "/placeholder.svg"; }} />
                          </div>
                          <div>
                            <span className="badge badge-danger mb-2">Disputed Claim</span>
                            <h4 style={{ fontWeight: 700, color: "var(--text-primary)", fontSize: "0.95rem", margin: "var(--space-2) 0 var(--space-1)" }}>{item.description || "Item"}</h4>
                            <p style={{ fontSize: "0.7rem", color: "var(--text-muted)" }}><i className="fas fa-map-pin mr-1" style={{ width: 16 }}></i>Found at: {item.location}</p>
                            <p style={{ fontSize: "0.7rem", color: "var(--text-muted)", marginTop: 2 }}><i className="fas fa-envelope mr-1" style={{ width: 16 }}></i>Contact: {item.contact}</p>
                          </div>
                        </div>
                        <div className="flex gap-3" style={{ marginTop: "var(--space-4)", paddingTop: "var(--space-4)", borderTop: "1px solid var(--border-subtle)" }}>
                          <button onClick={() => setSelectedDispute(item)} className="btn-primary flex-1" style={{ fontSize: "0.75rem", padding: "8px" }}>
                            Resolve Dispute
                          </button>
                          <button onClick={() => handleUpdateStatus(item.filename, "held")} className="btn-secondary flex-1" style={{ fontSize: "0.75rem", padding: "8px" }}>
                            Reject Dispute
                          </button>
                        </div>
                      </div>
                    ))}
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
          )}

          {/* === ANALYTICS === */}
          {activeSection === "analytics" && (
            <div className="space-y-6 animate-slide-up">
              {analyticsData && (
                <>
                  <div className="grid grid-4">
                    <div className="card" style={{ padding: "var(--space-4)" }}>
                      <span className="stat-label">Recovery Rate</span>
                      <div style={{ fontSize: "1.6rem", fontWeight: 800, color: "var(--success)" }}>{analyticsData.summary.recovery_rate_pct}%</div>
                    </div>
                    <div className="card" style={{ padding: "var(--space-4)" }}>
                      <span className="stat-label">Avg Recovery Time</span>
                      <div style={{ fontSize: "1.6rem", fontWeight: 800 }}>
                        {analyticsData.summary.avg_recovery_hours != null ? `${analyticsData.summary.avg_recovery_hours}h` : "N/A"}
                      </div>
                    </div>
                    <div className="card" style={{ padding: "var(--space-4)" }}>
                      <span className="stat-label">QR Registry Items</span>
                      <div style={{ fontSize: "1.6rem", fontWeight: 800, color: "var(--primary-light)" }}>{analyticsData.summary.registered_belongings}</div>
                    </div>
                    <div className="card" style={{ padding: "var(--space-4)" }}>
                      <span className="stat-label">QR Scans / Claims</span>
                      <div style={{ fontSize: "1.6rem", fontWeight: 800 }}>{analyticsData.summary.qr_scans} / {analyticsData.summary.verification_sessions}</div>
                    </div>
                  </div>

                  {analyticsData.suggestions?.length > 0 && (
                    <div className="card" style={{ padding: "var(--space-5)", borderLeft: "4px solid var(--primary)" }}>
                      <h3 style={{ margin: "0 0 8px", fontSize: "0.95rem" }}>
                        <i className="fas fa-lightbulb" style={{ color: "var(--warning)", marginRight: 8 }}></i>
                        Recommended Institutional Actions
                      </h3>
                      <ul style={{ margin: 0, paddingLeft: 18, fontSize: "0.85rem", color: "var(--text-secondary)" }}>
                        {analyticsData.suggestions.map((s, idx) => <li key={idx} style={{ marginBottom: 4 }}>{s}</li>)}
                      </ul>
                    </div>
                  )}

                  {analyticsData.heatmap?.length > 0 && (
                    <div className="card" style={{ padding: "var(--space-5)", overflowX: "auto" }}>
                      <h3 style={{ margin: "0 0 12px", fontSize: "0.95rem" }}>Loss Heatmap (Location × Time of Day)</h3>
                      <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.78rem" }}>
                        <thead>
                          <tr style={{ textAlign: "left", borderBottom: "1px solid var(--border)" }}>
                            <th style={{ padding: 8 }}>Location</th>
                            <th style={{ padding: 8 }}>Total</th>
                            <th style={{ padding: 8 }}>Time Distribution</th>
                          </tr>
                        </thead>
                        <tbody>
                          {analyticsData.heatmap.map((row, i) => (
                            <tr key={i} style={{ borderBottom: "1px solid var(--border-subtle)" }}>
                              <td style={{ padding: 8, fontWeight: 700 }}>{row.location}</td>
                              <td style={{ padding: 8 }}>{row.total}</td>
                              <td style={{ padding: 8 }}>
                                {Object.entries(row.buckets).map(([b, c]) => (
                                  <span key={b} className="badge badge-info" style={{ marginRight: 6 }}>{b}: {c}</span>
                                ))}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </>
              )}

              <div className="grid grid-2">
              {/* Pie Chart */}
              <div className="card">
                <div className="card-body" style={{ padding: "var(--space-6)" }}>
                  <div className="section-header mb-5">
                    <i className="fas fa-chart-pie"></i><h3 style={{ fontSize: "1rem" }}>Category Distribution</h3>
                  </div>
                  <div className="flex items-center justify-around gap-6" style={{ flexWrap: "wrap" }}>
                    <div className="relative" style={{ width: 160, height: 160 }}>
                      <svg viewBox="0 0 36 36" style={{ width: "100%", height: "100%", transform: "rotate(-90deg)" }}>
                        <circle cx="18" cy="18" r="15.915" fill="none" stroke="var(--bg-elevated)" strokeWidth="3.2" />
                        <circle cx="18" cy="18" r="15.915" fill="none" stroke="var(--primary)" strokeWidth="3.2" strokeDasharray="45 100" strokeDashoffset="0" />
                        <circle cx="18" cy="18" r="15.915" fill="none" stroke="var(--success)" strokeWidth="3.2" strokeDasharray="30 100" strokeDashoffset="-45" />
                        <circle cx="18" cy="18" r="15.915" fill="none" stroke="var(--warning)" strokeWidth="3.2" strokeDasharray="25 100" strokeDashoffset="-75" />
                      </svg>
                      <div className="absolute" style={{ top: "50%", left: "50%", transform: "translate(-50%, -50%)", textAlign: "center" }}>
                        <span style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "1.5rem", fontWeight: 800, color: "var(--text-primary)" }}>{items.length}</span>
                        <span className="stat-label" style={{ display: "block" }}>Total</span>
                      </div>
                    </div>
                    <div className="space-y-3">
                      {[
                        { color: "var(--primary)", label: "Electronics", pct: "45%" },
                        { color: "var(--success)", label: "Accessories", pct: "30%" },
                        { color: "var(--warning)", label: "Documents", pct: "25%" },
                      ].map((l, i) => (
                        <div key={i} className="flex items-center gap-3">
                          <span style={{ width: 12, height: 12, borderRadius: 4, background: l.color, display: "block" }}></span>
                          <div>
                            <span style={{ fontSize: "0.75rem", fontWeight: 700, color: "var(--text-primary)", display: "block" }}>{l.label}</span>
                            <span style={{ fontSize: "0.6rem", color: "var(--text-muted)" }}>{l.pct} of reports</span>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </div>

              {/* Hotspots Chart */}
              <div className="card">
                <div className="card-body" style={{ padding: "var(--space-6)" }}>
                  <div className="section-header mb-5">
                    <i className="fas fa-map-marked-alt text-primary"></i><h3 style={{ fontSize: "1rem" }}>Campus Hotspots</h3>
                  </div>
                  {hotspots.length === 0 ? (
                    <p style={{ color: "var(--text-muted)", fontSize: "0.85rem" }}>No location data available.</p>
                  ) : (
                    <div className="space-y-4">
                      {hotspots.map((h, idx) => (
                        <div key={idx}>
                          <div className="flex justify-between items-center mb-1">
                            <span style={{ fontSize: "0.85rem", fontWeight: 700, color: "var(--text-primary)" }}>{h.location}</span>
                            <span style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>{h.count} items ({h.percentage}%)</span>
                          </div>
                          <div style={{ width: "100%", height: 8, background: "var(--bg-elevated)", borderRadius: "var(--radius-full)", overflow: "hidden" }}>
                            <div style={{ 
                              width: `${h.percentage}%`, 
                              height: "100%", 
                              background: "linear-gradient(90deg, var(--primary), var(--primary-light))",
                              borderRadius: "var(--radius-full)"
                            }}></div>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
              </div>
            </div>
          )}

          {/* === REPORTS === */}
          {activeSection === "reports" && (
            <div className="card animate-slide-up">
              <div className="card-body" style={{ padding: "var(--space-6)" }}>
                <div className="section-header mb-2">
                  <i className="fas fa-file-invoice"></i><h3>Generate System Summaries</h3>
                </div>
                <p style={{ color: "var(--text-muted)", fontSize: "0.85rem", marginBottom: "var(--space-6)", lineHeight: 1.6 }}>
                  Compile statistics, claimed item records, and user logs into download-ready summaries.
                </p>
                <div className="grid grid-3">
                  {[
                    { icon: "fa-calendar-day", color: "var(--primary-subtle)", iconColor: "var(--primary-light)", title: "Daily Summary", desc: "Generates claim summaries and gate handovers for 24 hours.", msg: `=== DAILY SUMMARY ===\nTotal: ${stats.total} | Claimed: ${stats.claimed} | Active: ${stats.held}` },
                    { icon: "fa-calendar-week", color: "var(--success-subtle)", iconColor: "var(--success)", title: "Weekly Summary", desc: "Detailed weekly reports with AI matching stats.", msg: `Success rate: ${stats.total > 0 ? Math.round((stats.claimed / stats.total) * 100) : 0}%` },
                    { icon: "fa-calendar-days", color: "var(--warning-subtle)", iconColor: "var(--warning)", title: "Monthly Summary", desc: "Complete historical data with category logs.", msg: "Monthly data exported successfully." },
                  ].map((r, i) => (
                    <div key={i} style={{ background: "var(--bg-surface)", border: "1px solid var(--border)", borderRadius: "var(--radius-xl)", padding: "var(--space-6)", display: "flex", flexDirection: "column", justifyContent: "space-between" }}>
                      <div>
                        <div className="stat-icon mb-4" style={{ background: r.color, color: r.iconColor }}>
                          <i className={`fas ${r.icon}`}></i>
                        </div>
                        <h4 style={{ fontWeight: 700, fontSize: "0.95rem", marginBottom: "var(--space-2)" }}>{r.title}</h4>
                        <p style={{ fontSize: "0.75rem", color: "var(--text-muted)", lineHeight: 1.5 }}>{r.desc}</p>
                      </div>
                      <button onClick={() => { toast.success("Report compiled! " + r.msg); }}
                        className="btn-primary btn-full mt-4" style={{ fontSize: "0.75rem", padding: "10px" }}>
                        Download Report
                      </button>
                    </div>
                  ))}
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
