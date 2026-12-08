import { useState, useEffect, useMemo } from "react";
import API from "../api/apiClient";
import { useToast } from "../components/ToastContext";
import Header from "../components/Header";
import SearchBar from "../components/SearchBar";
import ReportForm from "../components/ReportForm";
import ItemCard from "../components/ItemCard";
import { SkeletonGrid } from "../components/Skeleton";
import RegistryPanel from "../components/RegistryPanel";
import ClaimVerifyModal from "../components/ClaimVerifyModal";
import CampusChat from "../components/CampusChat";

export default function Home() {
  const toast = useToast();
  const [activeTab, setActiveTab] = useState("home"); // home | lost (AI Search) | report | found (Browse) | registry | alerts | my-reports | chat
  const [reportMode, setReportMode] = useState("lost");
  const [foundItems, setFoundItems] = useState([]);
  const [searchResults, setSearchResults] = useState([]);
  const [loading, setLoading] = useState(false);
  const [verifyItem, setVerifyItem] = useState(null);
  const [notifications, setNotifications] = useState([]);
  const [alertFilter, setAlertFilter] = useState("all");
  const [heroQuery, setHeroQuery] = useState("");
  const [feedFilter, setFeedFilter] = useState("");
  const [feedCategory, setFeedCategory] = useState("All");
  const [wasReranked, setWasReranked] = useState(false);
  const [hasSearched, setHasSearched] = useState(false);

  const currentUser = API.getCurrentUser() || { email: "anonymous", name: "Demo Student", roll_number: "2023504" };

  const topHotspots = useMemo(() => {
    const locCounts = {};
    foundItems.forEach((item) => {
      if (item.location) {
        const loc = item.location.trim().toLowerCase();
        locCounts[loc] = (locCounts[loc] || 0) + 1;
      }
    });
    return Object.entries(locCounts)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 3)
      .map(([loc]) => loc.charAt(0).toUpperCase() + loc.slice(1));
  }, [foundItems]);

  useEffect(() => {
    loadFoundItems();
    API.getNotifications().then((d) => setNotifications(d.notifications || [])).catch(() => {});
  }, []);

  const loadFoundItems = async () => {
    setLoading(true);
    try {
      const data = await API.getAllFound();
      setFoundItems(data.items || []);
    } catch (error) {
      console.error("Error loading items:", error);
    } finally {
      setLoading(false);
    }
  };

  const handleHybridSearch = async (searchPayload) => {
    if (!searchPayload.file && !(searchPayload.text_query || "").trim()) {
      toast.warning("Please provide a photo or description");
      return;
    }
    setLoading(true);
    setHasSearched(false);
    try {
      const results = await API.searchLost(searchPayload);
      setSearchResults(results.matches || []);
      setWasReranked(Boolean(results.reranked));
      if ((results.matches || []).length > 0) {
        toast.success(`Found ${results.matches.length} matching items!`);
      } else {
        toast.info("No matches found. Try adjusting your description or filters.");
      }
    } catch (error) {
      toast.error("Error searching: " + error.message);
    } finally {
      setLoading(false);
      setHasSearched(true);
    }
  };

  const handleHeroSearch = (e) => {
    e.preventDefault();
    if (!heroQuery.trim()) {
      setActiveTab("lost");
      return;
    }
    setActiveTab("lost");
    handleHybridSearch({ text_query: heroQuery.trim() });
  };

  const handleReport = async (formData, reportFile, reportType) => {
    if ((reportType === "found" && !reportFile) || !formData.location || !formData.contact) {
      toast.warning("Please fill all required fields");
      return;
    }
    const form = new FormData();
    if (reportFile) form.append("file", reportFile);
    form.append("location", formData.location);
    form.append("contact", formData.contact);
    form.append("description", formData.description);
    form.append("category", formData.category);
    if (reportType === "found") {
      if (formData.hidden_detail) form.append("hidden_detail", formData.hidden_detail);
      if (formData.vlm_tags) form.append("vlm_tags", formData.vlm_tags);
      (formData.extraFiles || []).forEach((ef) => form.append("extra_files", ef));
    } else if (formData.time_window) {
      form.append("time_window", formData.time_window);
    }
    setLoading(true);
    try {
      if (reportType === "found") {
        const res = await API.reportFound(form);
        toast.success(
          res.proactive_alerts > 0
            ? `Found item reported! Sent ${res.proactive_alerts} proactive match alert(s).`
            : "Found item reported successfully!"
        );
      } else {
        const res = await API.reportLost(form);
        if (res.immediate_matches && res.immediate_matches.length > 0) {
          toast.success(`Lost report filed & found ${res.immediate_matches.length} immediate match(es)!`);
        } else {
          toast.success("Lost item reported! We'll alert you when a match is found.");
        }
      }
      setActiveTab("my-reports");
      loadFoundItems();
    } catch (error) {
      toast.error("Error reporting item: " + error.message);
    } finally {
      setLoading(false);
    }
  };

  const handleFlagDispute = async (filename) => {
    if (!confirm("Are you sure you want to flag this claim as disputed?")) return;
    setLoading(true);
    try {
      await API.updateItemStatus(filename, "disputed");
      toast.success("Dispute flagged successfully! Administrators notified.");
      loadFoundItems();
    } catch (error) {
      toast.error("Error flagging dispute: " + error.message);
    } finally {
      setLoading(false);
    }
  };

  const myReportedItems = foundItems.filter((item) => item.reported_by === currentUser.email);

  const visibleFoundItems = foundItems.filter((item) => {
    const matchesCat =
      feedCategory === "All" ||
      (item.category || "Others").toLowerCase() === feedCategory.toLowerCase();
    const q = feedFilter.trim().toLowerCase();
    const matchesQ =
      !q ||
      (item.description || "").toLowerCase().includes(q) ||
      (item.location || "").toLowerCase().includes(q) ||
      (item.category || "").toLowerCase().includes(q);
    return matchesCat && matchesQ;
  });

  const matchNotifs = notifications.filter((n) => (n.title || "").toLowerCase().includes("match"));
  const updateNotifs = notifications.filter((n) => !(n.title || "").toLowerCase().includes("match"));
  const visibleNotifs =
    alertFilter === "matches" ? matchNotifs : alertFilter === "updates" ? updateNotifs : notifications;

  return (
    <div className="page animate-fade-in">
      <Header />

      <main className="page-content">
        {/* === HOME TAB (Panel 1 Mockup) === */}
        {activeTab === "home" && (
          <div className="animate-slide-up space-y-8">
            <div style={{ textAlign: "center", paddingTop: "var(--space-4)", maxWidth: 680, margin: "0 auto" }}>
              <h1 style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "clamp(1.8rem, 4vw, 2.5rem)", fontWeight: 800, margin: 0, color: "#0f172a" }}>
                Find Your Belongings
              </h1>
              <p style={{ color: "var(--text-muted)", fontSize: "0.95rem", marginTop: 8, marginBottom: 24 }}>
                Search, report, and recover lost items across the IIITD campus.
              </p>

              {/* Inline AI Search Bar */}
              <form
                onSubmit={handleHeroSearch}
                className="card"
                style={{ display: "flex", alignItems: "center", padding: 6, borderRadius: 14, gap: 8, marginBottom: 16 }}
              >
                <span style={{ paddingLeft: 12, fontSize: "0.82rem", fontWeight: 700, color: "#1e3a8a", whiteSpace: "nowrap" }}>
                  <i className="fas fa-wand-magic-sparkles mr-1"></i> AI Search
                </span>
                <input
                  type="text"
                  placeholder="Describe your item, upload a photo, or both..."
                  value={heroQuery}
                  onChange={(e) => setHeroQuery(e.target.value)}
                  style={{ border: "none", boxShadow: "none", flex: 1, background: "transparent" }}
                />
                <button type="submit" className="btn-primary" style={{ padding: "10px 20px", borderRadius: 10 }}>
                  <i className="fas fa-search"></i> Search
                </button>
              </form>

              {/* Dual Report CTA Buttons */}
              <div className="grid gap-3" style={{ gridTemplateColumns: "1fr 1fr" }}>
                <button
                  onClick={() => { setReportMode("lost"); setActiveTab("report"); }}
                  className="btn-secondary"
                  style={{ height: 46, fontWeight: 700, borderRadius: 12 }}
                >
                  <i className="fas fa-flag mr-2"></i> Report Lost Item
                </button>
                <button
                  onClick={() => { setReportMode("found"); setActiveTab("report"); }}
                  className="btn-primary"
                  style={{ height: 46, fontWeight: 700, borderRadius: 12 }}
                >
                  <i className="fas fa-box-open mr-2"></i> Report Found Item
                </button>
              </div>
            </div>

            {topHotspots.length > 0 && (
              <div className="card" style={{ padding: "var(--space-4)", borderLeft: "4px solid var(--warning)", display: "flex", gap: "1rem", alignItems: "center" }}>
                <div style={{ width: 38, height: 38, borderRadius: "50%", background: "var(--warning-subtle)", color: "var(--warning)", display: "flex", alignItems: "center", justifyContent: "center", flexShrink: 0 }}>
                  <i className="fas fa-exclamation-triangle"></i>
                </div>
                <div>
                  <h4 style={{ fontSize: "0.88rem", margin: "0 0 2px" }}>Campus Hotspots</h4>
                  <p style={{ fontSize: "0.78rem", color: "var(--text-muted)", margin: 0 }}>
                    Frequent reports near: <strong>{topHotspots.join(", ")}</strong>. Register valuables in QR Registry!
                  </p>
                </div>
              </div>
            )}

            {/* Recently Found Items */}
            <div>
              <div className="flex justify-between items-center mb-4">
                <h3 style={{ margin: 0, fontSize: "1.15rem", fontWeight: 700 }}>Recently Found Items</h3>
                <button
                  onClick={() => setActiveTab("found")}
                  style={{ background: "none", border: "none", color: "var(--primary)", fontWeight: 700, fontSize: "0.85rem", cursor: "pointer" }}
                >
                  View All <i className="fas fa-arrow-right ml-1"></i>
                </button>
              </div>

              {loading ? (
                <SkeletonGrid count={4} />
              ) : foundItems.length === 0 ? (
                <div className="card" style={{ padding: "var(--space-8)", textAlign: "center", color: "var(--text-muted)" }}>
                  No found items logged yet. Be the first to report a found item!
                </div>
              ) : (
                <div className="grid grid-4">
                  {foundItems.slice(0, 4).map((item, idx) => (
                    <div key={idx} className="flex flex-col gap-2">
                      <ItemCard item={item} />
                      {item.status !== "lost" && item.status !== "claimed" && (
                        <button onClick={() => setVerifyItem(item)} className="btn-secondary" style={{ fontSize: "0.75rem", padding: "6px 10px" }}>
                          <i className="fas fa-shield-check"></i> Claim &amp; Verify
                        </button>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}

        {/* === BROWSE ITEMS TAB === */}
        {activeTab === "found" && (
          <div className="animate-slide-up">
            <div className="flex justify-between items-center flex-wrap gap-3 mb-4">
              <div>
                <h2 style={{ margin: 0, fontSize: "1.5rem" }}>Browse Found Items</h2>
                <p style={{ color: "var(--text-muted)", fontSize: "0.82rem", margin: "2px 0 0" }}>
                  {visibleFoundItems.length} item(s) matching filter
                </p>
              </div>
              <input
                type="text"
                placeholder="Filter by item or location..."
                value={feedFilter}
                onChange={(e) => setFeedFilter(e.target.value)}
                style={{ maxWidth: 260 }}
              />
            </div>

            <div className="flex gap-2 flex-wrap mb-6">
              {["All", "Electronics", "Bottles", "ID Cards", "Bags", "Books", "Accessories", "Others"].map((cat) => (
                <button
                  key={cat}
                  onClick={() => setFeedCategory(cat)}
                  className={feedCategory === cat ? "btn-primary" : "btn-secondary"}
                  style={{ padding: "6px 14px", fontSize: "0.75rem", borderRadius: "var(--radius-full)" }}
                >
                  {cat}
                </button>
              ))}
            </div>

            {loading ? (
              <SkeletonGrid count={4} />
            ) : visibleFoundItems.length === 0 ? (
              <div className="empty-state">
                <div className="empty-state-icon"><i className="fas fa-box-open"></i></div>
                <h3>No Matching Items</h3>
                <p>No active items match this filter. Try clearing filters or running an AI Search.</p>
              </div>
            ) : (
              <div className="grid grid-4">
                {visibleFoundItems.map((item, idx) => (
                  <div key={idx} className="flex flex-col gap-2">
                    <ItemCard item={item} />
                    {item.status !== "lost" && item.status !== "claimed" && (
                      <button onClick={() => setVerifyItem(item)} className="btn-secondary" style={{ fontSize: "0.75rem", padding: "6px 10px" }}>
                        <i className="fas fa-shield-check"></i> Claim &amp; Verify
                      </button>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {/* === AI SEARCH TAB (Panel 2) === */}
        {activeTab === "lost" && (
          <div className="animate-slide-up">
            <SearchBar
              onImageSearch={(file) => handleHybridSearch({ file })}
              onTextSearch={(text_query) => handleHybridSearch({ text_query })}
              onHybridSearch={handleHybridSearch}
              loading={loading}
            />

            {searchResults.length > 0 && (
              <div className="mt-6">
                <div className="section-header">
                  <i className="fas fa-circle-nodes text-success"></i>
                  <h3>AI Matching Results</h3>
                  <div className="flex gap-2" style={{ marginLeft: "auto" }}>
                    {wasReranked && <span className="badge badge-info">VLM Re-Ranked</span>}
                    <span className="badge badge-success">{searchResults.length} matches</span>
                  </div>
                </div>
                <div className="grid grid-4">
                  {searchResults.map((item, idx) => (
                    <div key={idx} className="relative flex flex-col gap-2">
                      <ItemCard item={item} />
                      <div className="match-badge">
                        <span className={`badge ${
                          item.confidence === "High" ? "badge-success"
                            : item.confidence === "Medium" ? "badge-warning"
                            : "badge-primary"
                        }`} style={{ fontSize: "0.6rem" }}>
                          {item.confidence} ({Math.round(item.similarity * 100)}%)
                        </span>
                      </div>
                      <button onClick={() => setVerifyItem(item)} className="btn-primary" style={{ fontSize: "0.75rem", padding: "6px 10px" }}>
                        <i className="fas fa-shield-check"></i> Claim &amp; Verify
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {hasSearched && !loading && (
              <div className="card mt-6" style={{ padding: "var(--space-4)", display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 12 }}>
                <div>
                  <p style={{ margin: 0, fontWeight: 700, fontSize: "0.9rem" }}>Didn't find your item yet?</p>
                  <p style={{ margin: "2px 0 0", fontSize: "0.78rem", color: "var(--text-muted)" }}>
                    Save a Lost Report so we automatically alert you via Email, Telegram, or In-App when a match is found.
                  </p>
                </div>
                <button
                  onClick={() => { setReportMode("lost"); setActiveTab("report"); }}
                  className="btn-primary"
                  style={{ padding: "8px 16px", fontSize: "0.8rem" }}
                >
                  <i className="fas fa-flag mr-1"></i> Save as Lost Report
                </button>
              </div>
            )}
          </div>
        )}

        {/* === REPORT ITEM TAB (Panel 3) === */}
        {activeTab === "report" && (
          <ReportForm
            initialType={reportMode}
            onSubmit={handleReport}
            loading={loading}
            onCancel={() => setActiveTab("home")}
          />
        )}

        {/* === QR REGISTRY TAB (Panel 5) === */}
        {activeTab === "registry" && <RegistryPanel />}

        {/* === ALERTS TAB (Panel 6) === */}
        {activeTab === "alerts" && (
          <div className="animate-slide-up space-y-5">
            <div>
              <h2 style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "1.6rem", margin: 0, display: "flex", alignItems: "center", gap: 10 }}>
                <i className="fas fa-bell" style={{ color: "var(--primary)" }}></i>
                Alerts
              </h2>
              <p style={{ color: "var(--text-muted)", fontSize: "0.85rem", marginTop: 4 }}>
                Notifications about potential matches, updates to your reports, and item handovers.
              </p>
            </div>

            <div className="tab-switcher" style={{ width: "100%", maxWidth: "100%" }}>
              <button type="button" onClick={() => setAlertFilter("all")} className={alertFilter === "all" ? "active" : ""}>
                All ({notifications.length})
              </button>
              <button type="button" onClick={() => setAlertFilter("matches")} className={alertFilter === "matches" ? "active" : ""}>
                Matches ({matchNotifs.length})
              </button>
              <button type="button" onClick={() => setAlertFilter("updates")} className={alertFilter === "updates" ? "active" : ""}>
                Updates ({updateNotifs.length})
              </button>
            </div>

            <div className="card" style={{ borderRadius: "var(--radius-xl)" }}>
              <div className="card-body" style={{ padding: "var(--space-4)" }}>
                {visibleNotifs.length === 0 ? (
                  <p style={{ textAlign: "center", color: "var(--text-muted)", padding: "var(--space-6)" }}>
                    No alerts in this category yet. File a lost report or register belongings with QR tags!
                  </p>
                ) : (
                  <div className="space-y-3">
                    {visibleNotifs.map((n) => (
                      <div key={n.id} style={{
                        display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12,
                        padding: 14, borderRadius: 12, border: "1px solid var(--border)",
                        background: n.is_read ? "#ffffff" : "#eff6ff"
                      }}>
                        <div className="flex items-center gap-3">
                          <div style={{
                            width: 36, height: 36, borderRadius: 10, background: "#eff6ff", color: "#2563eb",
                            display: "flex", alignItems: "center", justifyContent: "center", flexShrink: 0
                          }}>
                            <i className={(n.title || "").toLowerCase().includes("match") ? "fas fa-wand-magic-sparkles" : "fas fa-circle-check"}></i>
                          </div>
                          <div>
                            <p style={{ margin: 0, fontWeight: 700, fontSize: "0.88rem" }}>{n.title}</p>
                            <p style={{ margin: "2px 0 0", fontSize: "0.78rem", color: "var(--text-secondary)" }}>{n.message}</p>
                          </div>
                        </div>
                        <span className="badge badge-info">{n.channel}</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {/* === MY REPORTS TAB === */}
        {activeTab === "my-reports" && (
          <div className="animate-slide-up">
            <div className="card">
              <div className="card-body" style={{ padding: "var(--space-6)" }}>
                <div className="section-header" style={{ marginBottom: "var(--space-5)" }}>
                  <i className="fas fa-clipboard-list"></i>
                  <h3>My Reports Registry</h3>
                </div>
                {myReportedItems.length === 0 ? (
                  <div className="empty-state">
                    <div className="empty-state-icon"><i className="fas fa-file-circle-exclamation"></i></div>
                    <p style={{ fontWeight: 600 }}>You have not reported any items yet.</p>
                  </div>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Photo</th>
                          <th>Description</th>
                          <th>Location</th>
                          <th>Date Logged</th>
                          <th>Status</th>
                          <th style={{ textAlign: "center" }}>Actions</th>
                        </tr>
                      </thead>
                      <tbody>
                        {myReportedItems.map((item, idx) => (
                          <tr key={idx}>
                            <td>
                              <img
                                src={API.getImageUrl(item.filename)}
                                alt=""
                                style={{ width: 44, height: 44, borderRadius: "var(--radius-md)", objectFit: "cover", border: "1px solid var(--border)" }}
                                onError={(e) => { e.target.src = "/placeholder.svg"; }}
                              />
                            </td>
                            <td style={{ fontWeight: 600 }}>{item.description || "Found Item"}</td>
                            <td>{item.location}</td>
                            <td>{item.timestamp ? new Date(item.timestamp * 1000).toLocaleDateString() : "Recently"}</td>
                            <td>
                              <span className={`badge ${
                                item.status === "claimed" ? "badge-success"
                                  : item.status === "disputed" ? "badge-danger"
                                  : "badge-primary"
                              }`}>
                                {item.status || "held"}
                              </span>
                            </td>
                            <td style={{ textAlign: "center" }}>
                              {item.status === "claimed" && (
                                <button onClick={() => handleFlagDispute(item.filename)} className="btn-danger" style={{ fontSize: "0.7rem", padding: "4px 10px" }}>
                                  <i className="fas fa-triangle-exclamation"></i> Dispute
                                </button>
                              )}
                              {(item.status === "held" || !item.status) && (
                                <span style={{ color: "var(--text-muted)", fontSize: "0.75rem" }}>Held at Gates</span>
                              )}
                            </td>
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

        {/* === CHAT & SUPPORT TAB (Panel 4) === */}
        {activeTab === "chat" && <CampusChat />}
      </main>

      {/* Left Sidebar (Desktop) / Bottom Nav (Mobile) */}
      <nav className="bottom-nav">
        <div className="sidebar-brand" style={{ alignItems: "center", gap: 10 }}>
          <img src="/logo.png" alt="404 Found" style={{ width: 34, height: 34, borderRadius: 8, objectFit: "contain" }} />
          <div>
            <h1 style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "1.05rem", fontWeight: 800, margin: 0, color: "#0f172a" }}>
              404 Found
            </h1>
            <span style={{ fontSize: "0.68rem", color: "var(--text-muted)", display: "block" }}>IIITD Lost &amp; Found</span>
          </div>
        </div>

        <div className="sidebar-nav-links">
          <button onClick={() => setActiveTab("home")} className={`nav-item ${activeTab === "home" ? "active" : ""}`}>
            <i className="fas fa-home"></i><span>Home</span>
          </button>
          <button onClick={() => setActiveTab("lost")} className={`nav-item ${activeTab === "lost" ? "active" : ""}`}>
            <i className="fas fa-wand-magic-sparkles"></i><span>AI Search</span>
          </button>
          <button onClick={() => setActiveTab("report")} className={`nav-item ${activeTab === "report" ? "active" : ""}`}>
            <i className="fas fa-plus-circle"></i><span>Report</span>
          </button>
          <button onClick={() => setActiveTab("found")} className={`nav-item ${activeTab === "found" ? "active" : ""}`}>
            <i className="fas fa-boxes-stacked"></i><span>Browse</span>
          </button>
          <button onClick={() => setActiveTab("registry")} className={`nav-item ${activeTab === "registry" ? "active" : ""}`}>
            <i className="fas fa-qrcode"></i><span>QR Registry</span>
          </button>
          <button onClick={() => setActiveTab("alerts")} className={`nav-item ${activeTab === "alerts" ? "active" : ""}`}>
            <i className="fas fa-bell"></i><span>Alerts</span>
          </button>
          <button onClick={() => setActiveTab("my-reports")} className={`nav-item ${activeTab === "my-reports" ? "active" : ""}`}>
            <i className="fas fa-clipboard-list"></i><span>My Reports</span>
          </button>
          <button onClick={() => setActiveTab("chat")} className={`nav-item ${activeTab === "chat" ? "active" : ""}`}>
            <i className="fas fa-comments"></i><span>Chat</span>
          </button>
        </div>

        <div className="sidebar-user">
          <div className="flex items-center justify-between" style={{ padding: "6px 8px", fontSize: "0.78rem", color: "var(--text-secondary)", fontWeight: 600 }}>
            <span><i className="fas fa-location-dot mr-2" style={{ color: "var(--primary)" }}></i>IIITD Campus</span>
            <span style={{ width: 8, height: 8, borderRadius: "50%", background: "#22c55e", display: "inline-block" }}></span>
          </div>
        </div>
      </nav>

      {verifyItem && (
        <ClaimVerifyModal
          item={verifyItem}
          onClose={() => setVerifyItem(null)}
          onSubmitted={loadFoundItems}
        />
      )}
    </div>
  );
}
