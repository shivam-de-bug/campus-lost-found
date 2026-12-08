import { useState, useEffect, useMemo, useRef } from "react";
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
import {
  HomeIcon,
  SparklesIcon,
  PlusCircleIcon,
  ChatIcon,
  QrIcon,
  BellIcon,
  FileTextIcon,
  CollapseLeftIcon,
  ExpandRightIcon,
  SlidersIcon,
} from "../components/Icons";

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
  const [listMode, setListMode] = useState("found"); // found | lost
  const [sortOrder, setSortOrder] = useState("newest");
  const [locationFilter, setLocationFilter] = useState("");
  const [detailItem, setDetailItem] = useState(null);
  const [feedFilter, setFeedFilter] = useState("");
  const [feedCategory, setFeedCategory] = useState("All");
  const [wasReranked, setWasReranked] = useState(false);
  const [hasSearched, setHasSearched] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [showFilterSheet, setShowFilterSheet] = useState(false);
  const [reportFilter, setReportFilter] = useState("all");
  const [mobileBarsHidden, setMobileBarsHidden] = useState(false);
  const lastScrollY = useRef(0);

  useEffect(() => {
    setMobileBarsHidden(false);
  }, [activeTab]);

  useEffect(() => {
    const onScroll = () => {
      if (window.innerWidth >= 768) {
        setMobileBarsHidden(false);
        return;
      }
      const y = window.scrollY || 0;
      const diff = y - lastScrollY.current;
      if (y <= 20) {
        setMobileBarsHidden(false);
      } else if (diff > 8 && y > 48) {
        setMobileBarsHidden(true);
      } else if (diff < -8) {
        setMobileBarsHidden(false);
      }
      lastScrollY.current = y;
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  const activeFilterCount = (locationFilter ? 1 : 0) + (feedCategory !== "All" ? 1 : 0) + (sortOrder !== "newest" ? 1 : 0);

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
  const myLostCount = myReportedItems.filter((i) => i.status === "lost").length;
  const myClosedCount = myReportedItems.filter((i) => i.status === "claimed" || i.status === "resolved").length;
  const myFoundCount = myReportedItems.filter((i) => i.status !== "lost" && i.status !== "claimed" && i.status !== "resolved").length;
  const visibleMyReports = myReportedItems.filter((i) => {
    if (reportFilter === "lost") return i.status === "lost";
    if (reportFilter === "closed") return i.status === "claimed" || i.status === "resolved";
    if (reportFilter === "found") return i.status !== "lost" && i.status !== "claimed" && i.status !== "resolved";
    return true;
  });

  const foundOnlyItems = foundItems.filter((i) => i.status !== "lost");
  const lostOnlyItems = foundItems.filter((i) => i.status === "lost");
  const activeListSource = listMode === "found" ? foundOnlyItems : lostOnlyItems;

  const uniqueLocations = useMemo(() => {
    const set = new Set();
    foundItems.forEach((i) => i.location && set.add(i.location.trim()));
    return Array.from(set);
  }, [foundItems]);

  const visibleFoundItems = activeListSource
    .filter((item) => {
      const matchesCat =
        feedCategory === "All" ||
        (item.category || "Others").toLowerCase() === feedCategory.toLowerCase();
      const matchesLoc =
        !locationFilter || (item.location || "").toLowerCase() === locationFilter.toLowerCase();
      const q = feedFilter.trim().toLowerCase();
      const matchesQ =
        !q ||
        (item.description || "").toLowerCase().includes(q) ||
        (item.location || "").toLowerCase().includes(q) ||
        (item.category || "").toLowerCase().includes(q);
      return matchesCat && matchesLoc && matchesQ;
    })
    .sort((a, b) =>
      sortOrder === "newest"
        ? (b.timestamp || 0) - (a.timestamp || 0)
        : (a.timestamp || 0) - (b.timestamp || 0)
    );

  const matchNotifs = notifications.filter((n) => (n.title || "").toLowerCase().includes("match"));
  const updateNotifs = notifications.filter((n) => !(n.title || "").toLowerCase().includes("match"));
  const visibleNotifs =
    alertFilter === "matches" ? matchNotifs : alertFilter === "updates" ? updateNotifs : notifications;

  return (
    <div className={`page animate-fade-in ${sidebarCollapsed ? "sidebar-collapsed" : ""} ${mobileBarsHidden ? "mobile-bars-hidden" : ""}`}>
      <Header />

      <main className="page-content">
        {/* === HOME / BROWSE ITEMS (Matches 3-Column Reference) === */}
        {(activeTab === "home" || activeTab === "found") && (
          <div className="workspace-with-rail animate-slide-up">
            {/* Main Column */}
            <div className="space-y-5">
              {/* Mobile-Only Campus Hero Banner */}
              <div className="mobile-hero-banner">
                <h1 style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "1.65rem", fontWeight: 800, margin: 0, color: "#1f2937", lineHeight: 1.15 }}>
                  Find and Recover Your Belongings
                </h1>
                <p style={{ color: "#4b5563", fontSize: "0.82rem", marginTop: 6, marginBottom: 14 }}>
                  Report lost or found items, search for matches using AI, and coordinate with the Security Desk.
                </p>
                <div className="grid gap-2" style={{ gridTemplateColumns: "1fr 1fr" }}>
                  <button
                    onClick={() => { setReportMode("lost"); setActiveTab("report"); }}
                    className="btn-primary"
                    style={{ padding: "10px 8px", fontSize: "0.78rem" }}
                  >
                    <i className="fas fa-flag mr-1"></i> Report Lost Item
                  </button>
                  <button
                    onClick={() => { setReportMode("found"); setActiveTab("report"); }}
                    className="btn-secondary"
                    style={{ padding: "10px 8px", fontSize: "0.78rem" }}
                  >
                    <i className="fas fa-box-open mr-1"></i> Report Found Item
                  </button>
                </div>
              </div>

              {/* Desktop-Only Header */}
              <div className="desktop-hero-only space-y-4">
                <div>
                  <h1 style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "clamp(1.5rem, 3vw, 1.9rem)", fontWeight: 800, margin: 0 }}>
                    Find and Recover Your Belongings
                  </h1>
                  <p style={{ color: "var(--text-muted)", fontSize: "0.88rem", marginTop: 4 }}>
                    Report lost or found items, search for matches using AI, and coordinate with the Security Desk.
                  </p>
                </div>

                <div className="flex gap-3 flex-wrap">
                  <button
                    onClick={() => { setReportMode("lost"); setActiveTab("report"); }}
                    className="btn-primary"
                    style={{ padding: "10px 20px", fontSize: "0.85rem", background: "#0f766e" }}
                  >
                    <i className="fas fa-flag mr-2"></i> Report Lost Item
                  </button>
                  <button
                    onClick={() => { setReportMode("found"); setActiveTab("report"); }}
                    className="btn-secondary"
                    style={{ padding: "10px 20px", fontSize: "0.85rem" }}
                  >
                    <i className="fas fa-box-open mr-2"></i> Report Found Item
                  </button>
                </div>
              </div>

              <div className="mobile-sheet-body space-y-4">
              {/* Underline Tabs: Found Items | Lost Reports */}
              <div className="underline-tabs">
                <button
                  type="button"
                  onClick={() => setListMode("found")}
                  className={`underline-tab ${listMode === "found" ? "active" : ""}`}
                >
                  <i className="fas fa-cube"></i> Found Items ({foundOnlyItems.length})
                </button>
                <button
                  type="button"
                  onClick={() => setListMode("lost")}
                  className={`underline-tab ${listMode === "lost" ? "active" : ""}`}
                >
                  <i className="fas fa-flag"></i> Lost Reports ({lostOnlyItems.length})
                </button>
              </div>

              {/* Filter Toolbar */}
              <div className="flex flex-wrap items-center gap-2">
                <input
                  type="text"
                  placeholder="Search by keywords..."
                  value={feedFilter}
                  onChange={(e) => setFeedFilter(e.target.value)}
                  style={{ flex: "1 1 180px", minWidth: 0, padding: "7px 12px", fontSize: "0.8rem" }}
                />
                <button
                  type="button"
                  onClick={() => setShowFilterSheet(true)}
                  className={`mobile-filter-btn ${activeFilterCount > 0 ? "active" : ""}`}
                  aria-label="Open filters"
                >
                  <SlidersIcon size={17} />
                  {activeFilterCount > 0 && (
                    <span className="mobile-filter-badge">{activeFilterCount}</span>
                  )}
                </button>
                <div className="desktop-filters-only flex flex-wrap items-center gap-2">
                  <select value={locationFilter} onChange={(e) => setLocationFilter(e.target.value)} style={{ width: "auto", padding: "7px 30px 7px 10px", fontSize: "0.8rem" }}>
                    <option value="">All Locations</option>
                    {uniqueLocations.map((loc) => <option key={loc} value={loc}>{loc}</option>)}
                  </select>
                  <select value={feedCategory} onChange={(e) => setFeedCategory(e.target.value)} style={{ width: "auto", padding: "7px 30px 7px 10px", fontSize: "0.8rem" }}>
                    {["All", "Electronics", "Bottles", "ID Cards", "Bags", "Books", "Accessories", "Others"].map((c) => (
                      <option key={c} value={c}>{c === "All" ? "All Categories" : c}</option>
                    ))}
                  </select>
                  <select value={sortOrder} onChange={(e) => setSortOrder(e.target.value)} style={{ width: "auto", padding: "7px 30px 7px 10px", fontSize: "0.8rem" }}>
                    <option value="newest">Newest First</option>
                    <option value="oldest">Oldest First</option>
                  </select>
                </div>
              </div>

              {/* Clean Table Card */}
              <div className="card" style={{ overflow: "hidden" }}>
                {loading ? (
                  <div style={{ padding: 20 }}><SkeletonGrid count={3} /></div>
                ) : visibleFoundItems.length === 0 ? (
                  <div style={{ padding: "var(--space-8)", textAlign: "center", color: "var(--text-muted)" }}>
                    No {listMode === "found" ? "found items" : "lost reports"} match your current filters.
                  </div>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Item Category</th>
                          <th>Approx. Location</th>
                          <th>Reported On</th>
                          <th>Status</th>
                          <th style={{ textAlign: "right" }}></th>
                        </tr>
                      </thead>
                      <tbody>
                        {visibleFoundItems.map((item, idx) => (
                          <tr key={idx}>
                            <td>
                              <div className="flex items-center gap-3">
                                <img
                                  src={API.getImageUrl(item.filename)}
                                  alt=""
                                  style={{ width: 38, height: 38, borderRadius: 8, objectFit: "cover", border: "1px solid var(--border)", background: "#f8fafc" }}
                                  onError={(e) => { e.target.src = "/placeholder.svg"; }}
                                />
                                <div>
                                  <div style={{ fontWeight: 700, color: "var(--text-primary)", fontSize: "0.85rem" }} className="line-clamp-1">
                                    {item.description || "Reported Item"}
                                  </div>
                                  <div style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
                                    {item.category || "Others"}
                                  </div>
                                </div>
                              </div>
                            </td>
                            <td style={{ fontSize: "0.82rem", color: "var(--text-secondary)" }}>
                              <i className="fas fa-location-dot mr-1" style={{ color: "var(--text-muted)" }}></i>
                              {item.location}
                            </td>
                            <td style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
                              {item.timestamp ? new Date(item.timestamp * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : "Recently"}
                            </td>
                            <td>
                              <span className={`badge ${
                                item.status === "claimed" ? "badge-glass"
                                  : item.status === "lost" ? "badge-warning"
                                  : "badge-success"
                              }`}>
                                {item.status === "claimed" ? "Claimed" : item.status === "lost" ? "Lost" : "Available"}
                              </span>
                            </td>
                            <td style={{ textAlign: "right" }}>
                              <button
                                onClick={() => setDetailItem(item)}
                                className="btn-secondary"
                                style={{ padding: "5px 12px", fontSize: "0.75rem", borderRadius: 8 }}
                              >
                                View Details <i className="fas fa-chevron-right ml-1" style={{ fontSize: "0.65rem" }}></i>
                              </button>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
                <div style={{ padding: "10px 16px", borderTop: "1px solid var(--border)", fontSize: "0.75rem", color: "var(--text-muted)", display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span>Showing {visibleFoundItems.length} of {activeListSource.length} items</span>
                  <button onClick={() => setActiveTab("lost")} style={{ background: "none", border: "none", color: "var(--primary)", fontWeight: 600, cursor: "pointer", fontSize: "0.75rem" }}>
                    Try AI Visual Search →
                  </button>
                </div>
              </div>
              </div>
            </div>

            {/* Right Rail (hidden on mobile) */}
            <div className="space-y-4 mobile-hide-rail">
              {/* Top-Right Campus Photo */}
              <div className="card desktop-only-block" style={{ overflow: "hidden", padding: 0, borderRadius: 16 }}>
                <img
                  src="/campus-bg.jpg"
                  alt="IIIT Delhi Campus"
                  style={{ width: "100%", height: 175, objectFit: "cover", objectPosition: "center", display: "block" }}
                />
              </div>

              {/* My Alerts */}
              <div className="card" style={{ padding: "var(--space-4)" }}>
                <div className="flex justify-between items-center mb-3">
                  <h3 style={{ margin: 0, fontSize: "0.95rem", fontWeight: 700 }}>
                    <i className="fas fa-bell mr-2" style={{ color: "var(--primary)" }}></i>My Alerts
                  </h3>
                  <button onClick={() => setActiveTab("alerts")} style={{ background: "none", border: "none", color: "var(--primary)", fontSize: "0.75rem", fontWeight: 600, cursor: "pointer" }}>
                    View All &gt;
                  </button>
                </div>
                {notifications.length === 0 ? (
                  <p style={{ fontSize: "0.78rem", color: "var(--text-muted)", margin: 0 }}>No alerts yet. File a lost report or register a QR tag!</p>
                ) : (
                  <div className="space-y-2">
                    {notifications.slice(0, 3).map((n) => (
                      <div key={n.id} style={{ padding: 10, borderRadius: 10, background: n.is_read ? "#f8fafc" : "#f0fdfa", border: "1px solid var(--border)" }}>
                        <p style={{ margin: 0, fontSize: "0.78rem", fontWeight: 700 }}>{n.title}</p>
                        <p style={{ margin: "2px 0 0", fontSize: "0.72rem", color: "var(--text-muted)" }} className="line-clamp-2">{n.message}</p>
                        {n.found_filename && (
                          <button
                            onClick={() => {
                              const matched = foundItems.find((i) => i.filename === n.found_filename) || { filename: n.found_filename, description: n.title };
                              setVerifyItem(matched);
                            }}
                            className="btn-primary"
                            style={{ marginTop: 6, padding: "4px 10px", fontSize: "0.7rem" }}
                          >
                            <i className="fas fa-hand-pointer mr-1"></i> This is mine
                          </button>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* Quick Actions */}
              <div className="card" style={{ padding: "var(--space-4)" }}>
                <h3 style={{ margin: "0 0 12px", fontSize: "0.95rem", fontWeight: 700 }}>
                  <i className="fas fa-bolt mr-2" style={{ color: "var(--primary)" }}></i>Quick Actions
                </h3>
                <div className="grid gap-2" style={{ gridTemplateColumns: "minmax(0, 1fr) minmax(0, 1fr)" }}>
                  <button
                    onClick={() => setActiveTab("registry")}
                    className="quick-action-btn"
                  >
                    <i className="fas fa-qrcode"></i>
                    <span className="qa-title">Register Belonging</span>
                    <span className="qa-sub">Get a QR sticker</span>
                  </button>
                  <button
                    onClick={() => setActiveTab("chat")}
                    className="quick-action-btn"
                  >
                    <i className="fas fa-users"></i>
                    <span className="qa-title">Contact Security</span>
                    <span className="qa-sub">Chat with Desk</span>
                  </button>
                </div>
              </div>

              {/* Campus Guidelines */}
              <div className="card" style={{ padding: "var(--space-4)" }}>
                <h3 style={{ margin: "0 0 10px", fontSize: "0.95rem", fontWeight: 700 }}>
                  <i className="fas fa-book-open mr-2" style={{ color: "var(--primary)" }}></i>Campus Guidelines
                </h3>
                <ul style={{ margin: 0, paddingLeft: 18, fontSize: "0.76rem", color: "var(--text-secondary)", lineHeight: 1.6 }}>
                  <li>Do not upload items that are not found on campus.</li>
                  <li>Provide accurate and honest descriptions.</li>
                  <li>Claim items only if you can verify ownership.</li>
                </ul>
              </div>
            </div>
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
              <div className="card-body mobile-compact-card-body" style={{ padding: "var(--space-4)" }}>
                {visibleNotifs.length === 0 ? (
                  <p style={{ textAlign: "center", color: "var(--text-muted)", padding: "var(--space-6)" }}>
                    No alerts in this category yet. File a lost report or register belongings with QR tags!
                  </p>
                ) : (
                  <div className="space-y-3">
                    {visibleNotifs.map((n) => {
                      const isMatch = (n.title || "").toLowerCase().includes("match");
                      const isHandover = (n.title || "").toLowerCase().includes("handover");
                      const pillLabel = isMatch ? "Match" : isHandover ? "Handover" : "Update";
                      const pillBg = isMatch ? "#ecfdf5" : isHandover ? "#f0fdf4" : "#eff6ff";
                      const pillColor = isMatch ? "#0f766e" : isHandover ? "#15803d" : "#1d4ed8";
                      return (
                        <div
                          key={n.id}
                          className="alert-item-card"
                          style={{
                            display: "flex", alignItems: "flex-start", gap: 12,
                            padding: 14, borderRadius: 12, border: "1px solid var(--border)",
                            background: n.is_read ? "#ffffff" : "#f0fdfa"
                          }}
                        >
                          <div style={{
                            width: 40, height: 40, borderRadius: 11, background: "#ecfdf5", color: "#0f766e",
                            display: "flex", alignItems: "center", justifyContent: "center", flexShrink: 0
                          }}>
                            <i className={isMatch ? "fas fa-wand-magic-sparkles" : isHandover ? "fas fa-box" : "fas fa-file-lines"}></i>
                          </div>
                          <div style={{ flex: 1, minWidth: 0 }}>
                            <div className="flex items-center justify-between gap-2">
                              <div className="flex items-center gap-2" style={{ minWidth: 0 }}>
                                <p className="truncate" style={{ margin: 0, fontWeight: 700, fontSize: "0.88rem" }}>{n.title}</p>
                                {!n.is_read && (
                                  <span style={{ width: 7, height: 7, borderRadius: "50%", background: "#0f766e", flexShrink: 0 }} />
                                )}
                              </div>
                              <span style={{ fontSize: "0.7rem", color: "var(--text-muted)", whiteSpace: "nowrap", flexShrink: 0 }}>
                                {n.created_at ? new Date(n.created_at * 1000).toLocaleDateString() : "Recent"}
                              </span>
                            </div>
                            <p style={{ margin: "3px 0 8px", fontSize: "0.78rem", color: "var(--text-secondary)", lineHeight: 1.4 }}>{n.message}</p>
                            <div className="flex items-center justify-between gap-2 flex-wrap">
                              <span style={{
                                display: "inline-block", padding: "3px 10px", borderRadius: 999,
                                background: pillBg, color: pillColor, fontSize: "0.7rem", fontWeight: 700
                              }}>
                                {pillLabel}
                              </span>
                              {n.found_filename && (
                                <button
                                  onClick={() => {
                                    const matched = foundItems.find((i) => i.filename === n.found_filename) || { filename: n.found_filename, description: n.title };
                                    setVerifyItem(matched);
                                  }}
                                  className="btn-primary"
                                  style={{ padding: "5px 12px", fontSize: "0.74rem" }}
                                >
                                  <i className="fas fa-hand-pointer mr-1"></i> This is mine
                                </button>
                              )}
                            </div>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {/* === MY REPORTS TAB === */}
        {activeTab === "my-reports" && (
          <div className="animate-slide-up space-y-4">
            {/* Mobile Header + Pill Filters */}
            <div className="mobile-only-block space-y-3">
              <div>
                <h2 style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "1.55rem", margin: 0, display: "flex", alignItems: "center", gap: 10 }}>
                  <i className="fas fa-clipboard-list" style={{ color: "var(--primary)" }}></i>
                  My Reports
                </h2>
                <p style={{ color: "var(--text-muted)", fontSize: "0.85rem", marginTop: 4 }}>
                  Track and manage your lost and found reports.
                </p>
              </div>
              <div className="mobile-pill-row">
                {[
                  { id: "all", label: `All (${myReportedItems.length})`, icon: null },
                  { id: "lost", label: `Lost (${myLostCount})`, icon: "fas fa-search" },
                  { id: "found", label: `Found (${myFoundCount})`, icon: "fas fa-cube" },
                  { id: "closed", label: `Closed (${myClosedCount})`, icon: "fas fa-circle-check" },
                ].map((tab) => (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setReportFilter(tab.id)}
                    className={`mobile-pill ${reportFilter === tab.id ? "active" : ""}`}
                  >
                    {tab.icon && <i className={tab.icon} style={{ fontSize: "0.72rem" }}></i>}
                    <span>{tab.label}</span>
                  </button>
                ))}
              </div>
            </div>

            {/* Mobile Card List */}
            <div className="mobile-only-block space-y-3">
              {visibleMyReports.length === 0 ? (
                <div className="card" style={{ borderRadius: 16, padding: "28px 16px", textAlign: "center", color: "var(--text-muted)", fontSize: "0.86rem" }}>
                  No reports in this category yet.
                </div>
              ) : (
                visibleMyReports.map((item, idx) => {
                  const isClosed = item.status === "claimed" || item.status === "resolved";
                  const statusLabel = isClosed ? "Closed" : item.status === "disputed" ? "Disputed" : item.status === "lost" ? "Under Review" : "Held at Gates";
                  const statusBg = isClosed ? "#f1f5f9" : item.status === "disputed" ? "#fef2f2" : "#fef3c7";
                  const statusColor = isClosed ? "#475569" : item.status === "disputed" ? "#b91c1c" : "#b45309";
                  return (
                    <div
                      key={idx}
                      className="card"
                      onClick={() => setDetailItem(item)}
                      style={{ borderRadius: 16, padding: 14, cursor: "pointer" }}
                    >
                      <div className="flex items-start gap-3">
                        <div className="mobile-icon-box">
                          <i className={
                            item.category === "Electronics" ? "fas fa-laptop"
                              : item.category === "Bottles" ? "fas fa-bottle-water"
                              : "fas fa-box-open"
                          }></i>
                        </div>
                        <div style={{ flex: 1, minWidth: 0 }}>
                          <div className="flex items-center justify-between gap-2">
                            <h4 className="truncate" style={{ margin: 0, fontSize: "0.95rem", fontWeight: 700 }}>
                              {item.description || item.category || "Reported Item"}
                            </h4>
                            <span style={{
                              padding: "3px 9px", borderRadius: 999,
                              background: statusBg, color: statusColor,
                              fontSize: "0.68rem", fontWeight: 700, whiteSpace: "nowrap", flexShrink: 0
                            }}>
                              {statusLabel}
                            </span>
                          </div>
                          <div style={{ fontSize: "0.74rem", color: "var(--text-muted)", marginTop: 4 }} className="space-y-1">
                            <div>
                              <i className="far fa-calendar mr-1"></i>
                              Submitted {item.timestamp ? new Date(item.timestamp * 1000).toLocaleDateString() : "Recently"}
                            </div>
                            <div className="truncate">
                              <i className="fas fa-location-dot mr-1"></i>
                              {item.location || "Campus"}
                            </div>
                          </div>
                        </div>
                      </div>

                      {!isClosed ? (
                        <div className="report-progress-track">
                          <div style={{ textAlign: "left" }}>
                            <span style={{ display: "inline-flex", width: 16, height: 16, borderRadius: "50%", background: "#0f766e", color: "#fff", fontSize: "0.58rem", alignItems: "center", justifyContent: "center" }}>
                              <i className="fas fa-check"></i>
                            </span>
                            <div style={{ fontSize: "0.68rem", color: "var(--text-secondary)", marginTop: 2 }}>Submitted</div>
                          </div>
                          <div style={{ textAlign: "center" }}>
                            <span style={{ display: "inline-block", width: 14, height: 14, borderRadius: "50%", border: "2px solid #0f766e", background: "#fff" }} />
                            <div style={{ fontSize: "0.68rem", color: "#0f766e", fontWeight: 700, marginTop: 2 }}>Under Review</div>
                          </div>
                          <div style={{ textAlign: "right" }}>
                            <span style={{ display: "inline-block", width: 14, height: 14, borderRadius: "50%", border: "2px solid #cbd5e1", background: "#fff" }} />
                            <div style={{ fontSize: "0.68rem", color: "var(--text-muted)", marginTop: 2 }}>Resolved</div>
                          </div>
                        </div>
                      ) : (
                        <div style={{ marginTop: 10, padding: "7px 10px", borderRadius: 10, background: "#f8fafc", fontSize: "0.74rem", color: "var(--text-secondary)", fontWeight: 600 }}>
                          <i className="far fa-circle-check mr-1"></i> Resolved
                        </div>
                      )}
                    </div>
                  );
                })
              )}
            </div>

            {/* Desktop Table */}
            <div className="card desktop-only-block">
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
      <nav className={`bottom-nav ${sidebarCollapsed ? "collapsed" : ""}`}>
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
            onClick={() => setSidebarCollapsed((c) => !c)}
            title={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
            style={{
              width: 28, height: 28, borderRadius: 8, border: "1px solid var(--border)",
              background: "#f8fafc", color: "var(--text-secondary)", cursor: "pointer",
              display: "flex", alignItems: "center", justifyContent: "center", flexShrink: 0
            }}
          >
            {sidebarCollapsed ? <ExpandRightIcon /> : <CollapseLeftIcon />}
          </button>
        </div>

        <div className="sidebar-nav-links">
          <button onClick={() => setActiveTab("home")} title="Browse Items" className={`nav-item ${activeTab === "home" || activeTab === "found" ? "active" : ""}`}>
            <HomeIcon /><span>Browse Items</span>
          </button>
          <button onClick={() => setActiveTab("lost")} title="AI Search" className={`nav-item ${activeTab === "lost" ? "active" : ""}`}>
            <SparklesIcon /><span>AI Search</span>
          </button>
          <button onClick={() => setActiveTab("report")} title="Report Item" className={`nav-item ${activeTab === "report" ? "active" : ""}`}>
            <PlusCircleIcon /><span>Report Item</span>
          </button>
          <button onClick={() => setActiveTab("chat")} title="Chat & Support" className={`nav-item ${activeTab === "chat" ? "active" : ""}`}>
            <ChatIcon /><span>Chat &amp; Support</span>
          </button>
          <button onClick={() => setActiveTab("registry")} title="QR Registry" className={`nav-item ${activeTab === "registry" ? "active" : ""}`}>
            <QrIcon /><span>QR Registry</span>
          </button>
          <button onClick={() => setActiveTab("alerts")} title="Alerts" className={`nav-item ${activeTab === "alerts" ? "active" : ""}`} style={{ position: "relative" }}>
            <BellIcon /><span>Alerts</span>
            {notifications.some((n) => !n.is_read) && (
              <span style={{
                marginLeft: "auto",
                fontSize: "0.65rem",
                fontWeight: 700,
                padding: "1px 6px",
                borderRadius: 999,
                background: activeTab === "alerts" ? "rgba(255,255,255,0.22)" : "#f0fdfa",
                color: activeTab === "alerts" ? "#ffffff" : "#0f766e",
              }}>
                {notifications.filter((n) => !n.is_read).length}
              </span>
            )}
          </button>
          <button onClick={() => setActiveTab("my-reports")} title="My Reports" className={`nav-item ${activeTab === "my-reports" ? "active" : ""}`}>
            <FileTextIcon /><span>My Reports</span>
          </button>
        </div>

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
            <div className="flex items-center gap-2" style={{ minWidth: 0 }}>
              <div style={{
                width: 28, height: 28, borderRadius: 8,
                background: "linear-gradient(135deg, var(--primary), var(--accent))",
                color: "#ffffff", fontWeight: 700, fontSize: "0.78rem",
                display: "flex", alignItems: "center", justifyContent: "center", flexShrink: 0
              }}>
                {(currentUser.name || "U").charAt(0).toUpperCase()}
              </div>
              <div style={{ minWidth: 0 }}>
                <div style={{ fontSize: "0.76rem", fontWeight: 700, color: "var(--text-primary)" }} className="truncate">
                  {currentUser.name || "Student"}
                </div>
                <div style={{ fontSize: "0.64rem", color: "var(--text-muted)" }}>
                  {currentUser.roll_number || "IIITD"}
                </div>
              </div>
            </div>
            <button
              type="button"
              onClick={() => { API.logout(); window.location.href = "/login"; }}
              title="Sign Out"
              style={{
                width: 28, height: 28, borderRadius: 8,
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

      {/* Mobile Filter Sheet */}
      {showFilterSheet && (
        <div className="mobile-filter-sheet-backdrop" onClick={() => setShowFilterSheet(false)}>
          <div className="mobile-filter-sheet" onClick={(e) => e.stopPropagation()}>
            <div style={{ width: 38, height: 4, borderRadius: 999, background: "#cbd5e1", margin: "0 auto 14px" }} />
            <div className="flex items-center justify-between" style={{ marginBottom: 16 }}>
              <h3 style={{ margin: 0, fontSize: "1.02rem", fontWeight: 700, fontFamily: "'Plus Jakarta Sans', sans-serif" }}>
                Filter Items
              </h3>
              <div className="flex items-center gap-3">
                {activeFilterCount > 0 && (
                  <button
                    type="button"
                    onClick={() => {
                      setLocationFilter("");
                      setFeedCategory("All");
                      setSortOrder("newest");
                    }}
                    style={{ background: "none", border: "none", color: "#0f766e", fontSize: "0.8rem", fontWeight: 600, cursor: "pointer" }}
                  >
                    Reset
                  </button>
                )}
                <button
                  type="button"
                  className="modal-close"
                  onClick={() => setShowFilterSheet(false)}
                  aria-label="Close filters"
                >
                  <i className="fas fa-times"></i>
                </button>
              </div>
            </div>

            <div className="space-y-4">
              <div>
                <div style={{ fontSize: "0.78rem", fontWeight: 700, color: "var(--text-secondary)", marginBottom: 8 }}>
                  Category
                </div>
                <div className="flex flex-wrap gap-2">
                  {["All", "Electronics", "Bottles", "ID Cards", "Bags", "Books", "Accessories", "Others"].map((c) => (
                    <button
                      key={c}
                      type="button"
                      onClick={() => setFeedCategory(c)}
                      className={`filter-chip ${feedCategory === c ? "active" : ""}`}
                    >
                      {c === "All" ? "All Categories" : c}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <div style={{ fontSize: "0.78rem", fontWeight: 700, color: "var(--text-secondary)", marginBottom: 8 }}>
                  Location
                </div>
                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    onClick={() => setLocationFilter("")}
                    className={`filter-chip ${locationFilter === "" ? "active" : ""}`}
                  >
                    All Locations
                  </button>
                  {uniqueLocations.map((loc) => (
                    <button
                      key={loc}
                      type="button"
                      onClick={() => setLocationFilter(loc)}
                      className={`filter-chip ${locationFilter === loc ? "active" : ""}`}
                    >
                      {loc}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <div style={{ fontSize: "0.78rem", fontWeight: 700, color: "var(--text-secondary)", marginBottom: 8 }}>
                  Sort By
                </div>
                <div className="flex flex-wrap gap-2">
                  {[
                    { value: "newest", label: "Newest First" },
                    { value: "oldest", label: "Oldest First" },
                  ].map((opt) => (
                    <button
                      key={opt.value}
                      type="button"
                      onClick={() => setSortOrder(opt.value)}
                      className={`filter-chip ${sortOrder === opt.value ? "active" : ""}`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>

              <button
                type="button"
                onClick={() => setShowFilterSheet(false)}
                className="btn-primary btn-full"
                style={{ marginTop: 8, padding: "11px 16px", background: "#0f766e" }}
              >
                Show {visibleFoundItems.length} {visibleFoundItems.length === 1 ? "Item" : "Items"}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Item Details Modal */}
      {detailItem && (
        <div className="modal-overlay" onClick={() => setDetailItem(null)}>
          <div className="modal-card" style={{ maxWidth: 460 }} onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <div>
                <h3>Item Details</h3>
                <p>{detailItem.category || "Others"} · {detailItem.location}</p>
              </div>
              <button className="modal-close" onClick={() => setDetailItem(null)}>
                <i className="fas fa-times"></i>
              </button>
            </div>
            <div className="modal-body space-y-4">
              <ItemCard item={detailItem} />
              {detailItem.status !== "lost" && detailItem.status !== "claimed" && (
                <button
                  onClick={() => { setVerifyItem(detailItem); setDetailItem(null); }}
                  className="btn-primary btn-full"
                >
                  <i className="fas fa-shield-check mr-1"></i> Claim &amp; Verify Ownership
                </button>
              )}
            </div>
          </div>
        </div>
      )}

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
