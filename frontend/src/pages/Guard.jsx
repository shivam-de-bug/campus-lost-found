import { useState, useEffect } from "react";
import { createPortal } from "react-dom";
import { useNavigate } from "react-router-dom";
import API from "../api/apiClient";
import { useToast } from "../components/ToastContext";
import Header from "../components/Header";
import ReportForm from "../components/ReportForm";
import { SkeletonGrid } from "../components/Skeleton";
import ImageLightbox from "../components/ImageLightbox";
import CampusChat from "../components/CampusChat";
import { BoxIcon, PlusCircleIcon, ClipboardCheckIcon, ChatIcon } from "../components/Icons";

export default function Guard() {
  const navigate = useNavigate();
  const toast = useToast();
  const [items, setItems] = useState([]);
  const [loading, setLoading] = useState(false);
  const [activeTab, setActiveTab] = useState("inventory");
  const [selectedItem, setSelectedItem] = useState(null);
  const [detailItem, setDetailItem] = useState(null);
  const [lightboxImg, setLightboxImg] = useState(null);

  const [claimantName, setClaimantName] = useState("");
  const [claimantRoll, setClaimantRoll] = useState("");
  const [verifiedId, setVerifiedId] = useState(false);
  const [actionLoading, setActionLoading] = useState(false);

  const [stats, setStats] = useState({ held: 0, claimed: 0 });
  const [invQuery, setInvQuery] = useState("");
  const [invCategory, setInvCategory] = useState("All");
  const [invLocation, setInvLocation] = useState("All");
  const [logQuery, setLogQuery] = useState("");
  const [logCategory, setLogCategory] = useState("All");
  const [logLocation, setLogLocation] = useState("All");
  const [logDays, setLogDays] = useState("30");

  useEffect(() => { loadInventory(); }, []);

  const loadInventory = async () => {
    setLoading(true);
    try {
      const data = await API.getAllFound();
      const allItems = data.items || [];
      setItems(allItems);
      setStats({
        held: allItems.filter(i => i.status === "held" || !i.status).length,
        claimed: allItems.filter(i => i.status === "claimed").length,
      });
    } catch (error) {
      console.error("Error loading items:", error);
    } finally { setLoading(false); }
  };

  const handleReportIntake = async (formData, reportFile, reportType = "found") => {
    if (reportType === "found") {
      if (!reportFile || !formData.location || !formData.contact) {
        toast.warning("Please fill all required fields");
        return;
      }
      const form = new FormData();
      form.append("file", reportFile);
      form.append("location", formData.location);
      form.append("contact", formData.contact);
      form.append("description", formData.description);
      form.append("category", formData.category);
      if (formData.hidden_detail) form.append("hidden_detail", formData.hidden_detail);
      if (formData.vlm_tags) form.append("vlm_tags", formData.vlm_tags);
      (formData.extraFiles || []).forEach((ef) => form.append("extra_files", ef));
      setLoading(true);
      try {
        const res = await API.reportFound(form);
        toast.success(
          res.proactive_alerts > 0
            ? `Logged at gate & sent ${res.proactive_alerts} proactive alert(s)!`
            : "Item logged successfully at gate inventory!"
        );
        setActiveTab("inventory");
        loadInventory();
      } catch (error) {
        toast.error("Error reporting item: " + error.message);
      } finally { setLoading(false); }
    } else {
      if (!formData.description || !formData.location || !formData.contact) {
        toast.warning("Please fill description, location, and contact");
        return;
      }
      const form = new FormData();
      if (reportFile) form.append("file", reportFile);
      form.append("location", formData.location);
      form.append("contact", formData.contact);
      form.append("description", formData.description);
      form.append("category", formData.category || "Others");
      if (formData.time_window) form.append("time_window", formData.time_window);
      setLoading(true);
      try {
        await API.reportLost(form);
        toast.success("Lost report logged at gate!");
        setActiveTab("inventory");
        loadInventory();
      } catch (error) {
        toast.error("Error reporting lost item: " + error.message);
      } finally { setLoading(false); }
    }
  };

  const handleProcessClaim = async (e) => {
    e.preventDefault();
    if (!claimantName || !claimantRoll || !verifiedId) {
      toast.warning("Please complete the verification checks");
      return;
    }
    setActionLoading(true);
    try {
      await API.updateItemStatus(selectedItem.filename, "claimed", claimantRoll, claimantName);
      toast.success("Item released to claimant successfully!");
      setSelectedItem(null);
      setClaimantName("");
      setClaimantRoll("");
      setVerifiedId(false);
      loadInventory();
    } catch (error) {
      toast.error("Error processing claim: " + error.message);
    } finally { setActionLoading(false); }
  };

  const uniqueLocations = Array.from(new Set(items.map(i => (i.location || "").trim()).filter(Boolean)));
  const activeHeldItems = items.filter(item => {
    if (item.status !== "held" && item.status) return false;
    const q = invQuery.trim().toLowerCase();
    const okQ = !q || (item.description || "").toLowerCase().includes(q) || (item.location || "").toLowerCase().includes(q) || (item.category || "").toLowerCase().includes(q);
    const okCat = invCategory === "All" || (item.category || "Others") === invCategory;
    const okLoc = invLocation === "All" || (item.location || "").trim() === invLocation;
    return okQ && okCat && okLoc;
  });
  const claimedHistory = items.filter(item => {
    if (item.status !== "claimed") return false;
    if (logDays !== "all" && item.timestamp) {
      const cutoff = Math.floor(Date.now() / 1000) - Number(logDays) * 86400;
      if (item.timestamp < cutoff) return false;
    }
    const q = logQuery.trim().toLowerCase();
    const okQ = !q || (item.description || "").toLowerCase().includes(q) || (item.claimed_by_name || "").toLowerCase().includes(q) || (item.claimed_by || "").toLowerCase().includes(q);
    const okCat = logCategory === "All" || (item.category || "Others") === logCategory;
    const okLoc = logLocation === "All" || (item.location || "").trim() === logLocation;
    return okQ && okCat && okLoc;
  });

  return (
    <div className="page animate-fade-in">
      <Header />

      <main className="page-content">
        {/* Page Header + Stats (Inventory only) */}
        {activeTab === "inventory" && (
          <div className="flex justify-between items-start flex-wrap gap-4 mb-6 animate-slide-up">
            <div>
              <h2 style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "clamp(1.3rem, 4vw, 1.8rem)", margin: 0 }}>
                <i className="fas fa-user-shield mr-2 text-violet"></i>Security Staff Panel
              </h2>
              <p style={{ color: "var(--text-muted)", fontSize: "0.85rem", marginTop: "var(--space-1)" }}>
                Campus Gate Inventory &amp; Verified Handover
              </p>
            </div>
            <div className="flex gap-3">
              <div className="stat-card" style={{ padding: "var(--space-3) var(--space-5)", textAlign: "center", minWidth: 100 }}>
                <span className="stat-label">Held</span>
                <span className="stat-value" style={{ fontSize: "1.5rem" }}>{stats.held}</span>
              </div>
              <div className="stat-card" style={{ padding: "var(--space-3) var(--space-5)", textAlign: "center", minWidth: 100 }}>
                <span className="stat-label">Claimed</span>
                <span className="stat-value text-success" style={{ fontSize: "1.5rem" }}>{stats.claimed}</span>
              </div>
            </div>
          </div>
        )}

        {/* Inventory Tab */}
        {activeTab === "inventory" && (
          <div className="space-y-4 animate-slide-up">
            <div className="card" style={{ padding: "var(--space-5)" }}>
              <div className="flex justify-between items-center flex-wrap gap-3 mb-4">
                <div className="section-header" style={{ margin: 0 }}>
                  <i className="fas fa-cube" style={{ color: "#0f766e" }}></i>
                  <h3 style={{ margin: 0 }}>Current Inventory ({activeHeldItems.length})</h3>
                </div>
              </div>
              <div className="flex flex-wrap gap-3">
                <div className="input-icon-wrapper" style={{ flex: "1 1 220px" }}>
                  <span className="input-icon"><i className="fas fa-search"></i></span>
                  <input type="text" placeholder="Search by item, description, or location..." value={invQuery} onChange={(e) => setInvQuery(e.target.value)} style={{ paddingLeft: "2.5rem" }} />
                </div>
                <select value={invCategory} onChange={(e) => setInvCategory(e.target.value)} style={{ width: 150 }}>
                  <option value="All">All Categories</option>
                  {["Electronics", "Bottles", "ID Cards", "Bags", "Books", "Accessories", "Others"].map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
                <select value={invLocation} onChange={(e) => setInvLocation(e.target.value)} style={{ width: 150 }}>
                  <option value="All">All Locations</option>
                  {uniqueLocations.map((loc) => <option key={loc} value={loc}>{loc}</option>)}
                </select>
              </div>
            </div>

            {loading ? (
              <SkeletonGrid count={4} />
            ) : activeHeldItems.length === 0 ? (
              <div className="empty-state">
                <div className="empty-state-icon"><i className="fas fa-box-open"></i></div>
                <h3>Empty Gate Inventory</h3>
                <p>No items held at any campus gates currently. Newly reported items will appear here.</p>
              </div>
            ) : (
              <div className="card" style={{ overflow: "hidden" }}>
                <div className="overflow-x-auto">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Item &amp; Description</th>
                        <th>Category</th>
                        <th>Location</th>
                        <th>Date Added</th>
                        <th>Status</th>
                        <th style={{ textAlign: "right" }}>Action</th>
                      </tr>
                    </thead>
                    <tbody>
                      {activeHeldItems.map((item, idx) => (
                        <tr key={idx} onClick={() => setDetailItem(item)} style={{ cursor: "pointer" }}>
                          <td>
                            <div className="flex items-center gap-3">
                              <img
                                src={API.getImageUrl(item.filename || "")}
                                alt=""
                                style={{ width: 42, height: 42, borderRadius: 9, objectFit: "cover", border: "1px solid var(--border)", flexShrink: 0 }}
                                onError={(e) => { e.target.src = "/placeholder.svg"; }}
                              />
                              <div style={{ minWidth: 0 }}>
                                <div style={{ fontWeight: 700, fontSize: "0.86rem", color: "var(--text-primary)" }} className="line-clamp-1">{item.description || "Unidentified Item"}</div>
                                <div style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>{item.contact || "—"}</div>
                              </div>
                            </div>
                          </td>
                          <td><span className="badge badge-info">{item.category || "Others"}</span></td>
                          <td style={{ fontSize: "0.82rem", color: "var(--text-secondary)" }}>
                            <i className="fas fa-location-dot mr-1" style={{ color: "var(--text-muted)" }}></i>{item.location}
                          </td>
                          <td style={{ fontSize: "0.78rem", color: "var(--text-muted)", whiteSpace: "nowrap" }}>
                            {item.timestamp ? new Date(item.timestamp * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : "Just now"}
                          </td>
                          <td><span className="badge badge-success">Held</span></td>
                          <td style={{ textAlign: "right" }} onClick={(e) => e.stopPropagation()}>
                            <button onClick={() => setSelectedItem(item)} className="btn-primary" style={{ padding: "6px 12px", fontSize: "0.75rem", background: "#0f766e" }}>
                              Process Claim
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}

        {/* Intake Tab */}
        {activeTab === "intake" && (
          <div className="space-y-4 animate-slide-up">
            <div>
              <h3 style={{ margin: 0, fontSize: "1.25rem", fontWeight: 700, display: "flex", alignItems: "center", gap: 8 }}>
                <i className="fas fa-plus-circle" style={{ color: "#0f766e" }}></i>
                Report Item Intake
              </h3>
              <p style={{ margin: "4px 0 0", fontSize: "0.84rem", color: "var(--text-muted)" }}>
                Register a newly found or lost item at the gate.
              </p>
            </div>
            <ReportForm
              hideHeader
              onSubmit={handleReportIntake}
              loading={loading}
              onCancel={() => setActiveTab("inventory")}
            />
          </div>
        )}

        {/* Handover Logs Tab */}
        {activeTab === "logs" && (
          <div className="space-y-4 animate-slide-up">
            <div className="card" style={{ padding: "var(--space-5)" }}>
              <div className="flex justify-between items-center flex-wrap gap-3 mb-4">
                <div>
                  <div className="section-header" style={{ margin: 0 }}>
                    <i className="fas fa-history" style={{ color: "#0f766e" }}></i>
                    <h3 style={{ margin: 0 }}>Verified Claim Logs</h3>
                  </div>
                  <p style={{ margin: "4px 0 0", fontSize: "0.82rem", color: "var(--text-muted)" }}>
                    Record of items that were successfully handed over to their owners.
                  </p>
                </div>
                <select
                  value={logDays}
                  onChange={(e) => setLogDays(e.target.value)}
                  style={{ width: "auto", padding: "7px 30px 7px 12px", fontSize: "0.8rem", fontWeight: 600 }}
                >
                  <option value="7">Last 7 Days</option>
                  <option value="30">Last 30 Days</option>
                  <option value="90">Last 90 Days</option>
                  <option value="all">All Time</option>
                </select>
              </div>
              <div className="flex flex-wrap gap-3">
                <div className="input-icon-wrapper" style={{ flex: "1 1 220px" }}>
                  <span className="input-icon"><i className="fas fa-search"></i></span>
                  <input type="text" placeholder="Search by item, description, or owner..." value={logQuery} onChange={(e) => setLogQuery(e.target.value)} style={{ paddingLeft: "2.5rem" }} />
                </div>
                <select value={logCategory} onChange={(e) => setLogCategory(e.target.value)} style={{ width: 150 }}>
                  <option value="All">All Categories</option>
                  {["Electronics", "Bottles", "ID Cards", "Bags", "Books", "Accessories", "Others"].map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
                <select value={logLocation} onChange={(e) => setLogLocation(e.target.value)} style={{ width: 150 }}>
                  <option value="All">All Locations</option>
                  {uniqueLocations.map((loc) => <option key={loc} value={loc}>{loc}</option>)}
                </select>
              </div>
            </div>

            <div className="card">
              <div className="card-body" style={{ padding: "var(--space-5)" }}>
              {claimedHistory.length === 0 ? (
                <div className="empty-state">
                  <div className="empty-state-icon"><i className="fas fa-folder-open"></i></div>
                  <p style={{ fontWeight: 600 }}>No claimed items logged yet.</p>
                </div>
              ) : (
                <div className="overflow-x-auto">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Item</th>
                        <th>Category</th>
                        <th>Handover To</th>
                        <th>Date &amp; Time</th>
                        <th>Verified By</th>
                      </tr>
                    </thead>
                    <tbody>
                      {claimedHistory.map((item, idx) => (
                        <tr key={idx} onClick={() => setDetailItem(item)} style={{ cursor: "pointer" }}>
                          <td>
                            <div className="flex items-center gap-3">
                              <img
                                src={API.getImageUrl(item.filename)}
                                alt=""
                                style={{ width: 42, height: 42, borderRadius: 9, objectFit: "cover", border: "1px solid var(--border)", flexShrink: 0 }}
                                onError={(e) => { e.target.src = "/placeholder.svg"; }}
                              />
                              <div>
                                <div style={{ fontWeight: 700, fontSize: "0.86rem", color: "var(--text-primary)" }}>{item.description || "N/A"}</div>
                                <div style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>Found at: {item.location}</div>
                              </div>
                            </div>
                          </td>
                          <td><span className="badge badge-info">{item.category || "Others"}</span></td>
                          <td>
                            <div style={{ fontWeight: 600, fontSize: "0.82rem" }}>{item.claimed_by_name || "N/A"}</div>
                            <div style={{ fontSize: "0.7rem", color: "var(--accent)", fontWeight: 700 }}>{item.claimed_by || "N/A"}</div>
                          </td>
                          <td style={{ fontSize: "0.78rem", color: "var(--text-muted)", whiteSpace: "nowrap" }}>
                            {item.timestamp ? new Date(item.timestamp * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : "Recently"}
                          </td>
                          <td><span className="badge badge-success">{item.handed_over_by || "Gate Desk"}</span></td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
            </div>
          </div>
        )}

        {/* Chat */}
        {activeTab === "chat" && <CampusChat />}
      </main>

      {/* Claim Modal */}
      {selectedItem && (
        <div className="modal-overlay">
          <div className="modal-card">
            <div className="modal-header">
              <div>
                <h3>Verified Claim Handover</h3>
                <p>Please inspect claimant ID before releasing</p>
              </div>
              <button className="modal-close" onClick={() => setSelectedItem(null)}>
                <i className="fas fa-times"></i>
              </button>
            </div>
            <div className="modal-body">
              <form onSubmit={handleProcessClaim} className="space-y-4">
                {/* Item preview */}
                <div className="flex gap-4" style={{ padding: "var(--space-3)", background: "var(--bg-surface)", borderRadius: "var(--radius-xl)", border: "1px solid var(--border-subtle)" }}>
                  <div style={{ width: 56, height: 56, borderRadius: "var(--radius-md)", background: "var(--bg-elevated)", border: "1px solid var(--border)", overflow: "hidden", flexShrink: 0, display: "flex", alignItems: "center", justifyContent: "center" }}>
                    <img src={API.getImageUrl(selectedItem.filename)} alt="" style={{ width: "100%", height: "100%", objectFit: "contain", padding: 2 }}
                      onError={(e) => { e.target.src = "/placeholder.svg"; }} />
                  </div>
                  <div>
                    <span className="badge badge-primary mb-1">{selectedItem.category}</span>
                    <p style={{ fontWeight: 700, color: "var(--text-primary)", fontSize: "0.9rem" }} className="line-clamp-1">{selectedItem.description}</p>
                    <p style={{ fontSize: "0.7rem", color: "var(--text-muted)" }}><i className="fas fa-map-pin mr-1"></i>Held at: {selectedItem.location}</p>
                  </div>
                </div>

                <div>
                  <label style={{ display: "block", fontSize: "0.7rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.05em", color: "var(--text-muted)", marginBottom: 6 }}>
                    Claimant Full Name
                  </label>
                  <input type="text" placeholder="Enter student name" value={claimantName} onChange={(e) => setClaimantName(e.target.value)} required />
                </div>

                <div>
                  <label style={{ display: "block", fontSize: "0.7rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.05em", color: "var(--text-muted)", marginBottom: 6 }}>
                    Claimant Roll Number
                  </label>
                  <input type="text" placeholder="E.g., 2023504" value={claimantRoll} onChange={(e) => setClaimantRoll(e.target.value)} required />
                </div>

                <div className="flex gap-3 items-start" style={{ padding: "var(--space-3)", background: "var(--bg-surface)", borderRadius: "var(--radius-lg)", border: "1px solid var(--border-subtle)" }}>
                  <input type="checkbox" id="verify_id" checked={verifiedId} onChange={(e) => setVerifiedId(e.target.checked)} required style={{ marginTop: 2 }} />
                  <label htmlFor="verify_id" style={{ fontSize: "0.75rem", color: "var(--text-secondary)", lineHeight: 1.5, cursor: "pointer" }}>
                    I confirm that I have verified the claimant's student identity card and details are correct.
                  </label>
                </div>

                <button type="submit" disabled={actionLoading || !verifiedId} className="btn-success btn-full btn-lg" style={{ marginTop: "var(--space-4)" }}>
                  {actionLoading ? (
                    <><i className="fas fa-circle-notch fa-spin"></i><span>Processing Handover...</span></>
                  ) : (
                    <><i className="fas fa-check-circle"></i><span>Release Item</span></>
                  )}
                </button>
              </form>
            </div>
          </div>
        </div>
      )}

      {/* Lightbox */}
      {lightboxImg && <ImageLightbox src={lightboxImg} onClose={() => setLightboxImg(null)} />}

      {/* Bottom Navigation */}
      <nav className="bottom-nav">
        {/* Brand Logo - Desktop Only */}
        <div className="sidebar-brand">
          <div style={{
            background: "linear-gradient(135deg, var(--primary), #0f766e)",
            color: "white",
            width: 32,
            height: 32,
            borderRadius: "var(--radius-md)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            fontSize: "0.85rem",
            boxShadow: "0 4px 12px var(--primary-glow)",
          }}>
            <i className="fas fa-search-plus"></i>
          </div>
          <h1 style={{
            fontFamily: "'Plus Jakarta Sans', sans-serif",
            fontSize: "1.1rem",
            fontWeight: 800,
            margin: 0,
            background: "linear-gradient(135deg, var(--text-primary), var(--primary-light))",
            WebkitBackgroundClip: "text",
            WebkitTextFillColor: "transparent",
          }}>
            404 Found
          </h1>
        </div>

        {/* Navigation Links */}
        <div className="sidebar-nav-links">
          <button onClick={() => setActiveTab("inventory")} className={`nav-item ${activeTab === "inventory" ? "active" : ""}`}>
            <BoxIcon />
            <span>Inventory</span>
          </button>
          <button onClick={() => setActiveTab("intake")} className={`nav-item ${activeTab === "intake" ? "active" : ""}`}>
            <PlusCircleIcon />
            <span>Intake</span>
          </button>
          <button onClick={() => setActiveTab("logs")} className={`nav-item ${activeTab === "logs" ? "active" : ""}`}>
            <ClipboardCheckIcon />
            <span>Logs</span>
          </button>
          <button onClick={() => setActiveTab("chat")} className={`nav-item ${activeTab === "chat" ? "active" : ""}`}>
            <ChatIcon />
            <span>Chat</span>
          </button>
        </div>

        {/* User Profile & Logout - Desktop Only */}
        <div className="sidebar-user">
          <div className="flex items-center gap-3" style={{ padding: "4px 0" }}>
            <div style={{
              width: 32,
              height: 32,
              borderRadius: "var(--radius-md)",
              background: "linear-gradient(135deg, var(--primary), #0f766e)",
              color: "white",
              fontWeight: 700,
              fontSize: "0.85rem",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              flexShrink: 0,
            }}>
              G
            </div>
            <div style={{ minWidth: 0 }}>
              <span style={{ fontWeight: 700, color: "var(--text-primary)", fontSize: "0.8rem", display: "block", lineHeight: 1.2 }}>
                Security Staff
              </span>
              <span style={{ fontSize: "0.6rem", color: "var(--text-muted)", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.05em", display: "block", marginTop: 2 }}>
                Guard Panel
              </span>
            </div>
          </div>
          <button
            onClick={() => { API.logout(); navigate("/login"); }}
            className="btn-danger btn-full"
            style={{ padding: "8px", fontSize: "0.75rem", marginTop: "var(--space-2)" }}
          >
            <i className="fas fa-sign-out-alt"></i>
            <span>Sign Out</span>
          </button>
        </div>
      </nav>
      {/* Full Item Details Modal */}
      {detailItem && createPortal(
        <div className="modal-overlay" onClick={() => setDetailItem(null)}>
          <div className="modal-card" style={{ maxWidth: 500, background: "#ffffff" }} onClick={(e) => e.stopPropagation()}>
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
              <div className="flex items-center justify-between gap-2">
                <span className="badge badge-info">{detailItem.category || "Others"}</span>
                <span className={`badge ${detailItem.status === "claimed" ? "badge-success" : "badge-primary"}`}>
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
              {detailItem.hidden_detail && (
                <div style={{ padding: "10px 12px", borderRadius: 10, background: "#fefce8", border: "1px solid #fde68a", fontSize: "0.82rem" }}>
                  <strong style={{ display: "block", color: "#92400e", fontSize: "0.72rem", textTransform: "uppercase" }}>Private Verification Detail</strong>
                  <span style={{ color: "#78350f" }}>{detailItem.hidden_detail}</span>
                </div>
              )}
              {(detailItem.status === "held" || !detailItem.status) && (
                <button
                  onClick={() => { setSelectedItem(detailItem); setDetailItem(null); }}
                  className="btn-success btn-full"
                  style={{ padding: "10px 16px" }}
                >
                  <i className="fas fa-hand-holding-hand"></i> Process Claim Handover
                </button>
              )}
            </div>
          </div>
        </div>,
        document.body
      )}
    </div>
  );
}
