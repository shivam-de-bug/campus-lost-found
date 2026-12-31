import { useState, useEffect, useMemo, useRef } from "react";
import { createPortal } from "react-dom";
import { useLocation, useNavigate } from "react-router-dom";
import API from "../api/apiClient";
import { formatLocation } from "../utils/formatLocation";
import { useToast } from "../components/ToastContext";
import Form, { FieldNote } from "../components/Form";
import Header from "../components/Header";
import SearchBar from "../components/SearchBar";
import ReportForm from "../components/ReportForm";
import ItemCard from "../components/ItemCard";
import PickupCode from "../components/PickupCode";
import ReportCard from "../components/ReportCard";
import ReportStart from "../components/ReportStart";
import EditReportModal from "../components/EditReportModal";
import AlertsPanel from "../components/AlertsPanel";
import CampusArt from "../components/CampusArt";
import { SkeletonItemGrid } from "../components/Skeleton";
import RegistryPanel from "../components/RegistryPanel";
import ClaimVerifyModal from "../components/ClaimVerifyModal";
import ItemOverviewModal from "../components/ItemOverviewModal";
import CampusChat from "../components/CampusChat";
import CustomSelect from "../components/CustomSelect";
import ConfirmModal from "../components/ConfirmModal";
import ThankFinderModal from "../components/ThankFinderModal";
import {
  HomeIcon,
  AiIcon,
  PlusCircleIcon,
  ChatIcon,
  QrIcon,
  BellIcon,
  FileTextIcon,
  CollapseLeftIcon,
  ExpandRightIcon,
  SlidersIcon,
  MoreHorizontalIcon,
  ArrowRightIcon,
  BackpackIcon,
  BookIcon,
  BottleIcon,
  BoxIcon,
  CheckCircleIcon,
  DownloadIcon,
  GridIcon,
  IdCardIcon,
  LaptopIcon,
  SearchIcon,
  WatchIcon,
} from "../components/Icons";
import PageBanner from "../components/PageBanner";
import { closeSmoothly } from "../utils/motion";
import useInstall from "../utils/useInstall";
import useReportFound from "../utils/useReportFound";
import useStillMissing from "../utils/useStillMissing";

// Shown in the phone's top bar once the page title has scrolled away
const PAGE_TITLES = { lost: "AI Search", report: "Report", registry: "QR Registry", alerts: "Alerts", "my-reports": "My Reports", chat: "Chat & Support" };

const CATEGORY_TILES = [
  ["All", GridIcon], ["Electronics", LaptopIcon], ["Accessories", WatchIcon], ["Books", BookIcon],
  ["Bags", BackpackIcon], ["Bottles", BottleIcon], ["ID Cards", IdCardIcon], ["Others", MoreHorizontalIcon],
];
const LIST_MODES = [
  { value: "all", label: "Lost and Found" },
  { value: "found", label: "Found" },
  { value: "lost", label: "Lost" },
  { value: "saved", label: "Saved" },
];
const RECENT_COUNT = 8; // how many items Browse shows before "View All"

const isClosed = (item) => item.status === "claimed" || item.status === "resolved";

// Bookmarks are kept in this browser, separately for each account
const savedKey = (email) => `saved-items:${email}`;
const readSaved = (email) => {
  try { return JSON.parse(localStorage.getItem(savedKey(email))) || []; } catch { return []; }
};

export default function Home() {
  const navigate = useNavigate();
  const location = useLocation();
  const toast = useToast();
  const [activeTab, setActiveTab] = useState(location.state?.tab || "home"); // home | lost (AI Search) | report | found (Browse) | registry | alerts | my-reports | chat
  const [reportMode, setReportMode] = useState(null); // null = choose | lost | found
  const [foundItems, setFoundItems] = useState([]);
  const [searchResults, setSearchResults] = useState([]);
  const [loading, setLoading] = useState(false);
  const [verifyItem, setVerifyItem] = useState(null);
  const [foundTipTarget, setFoundTipTarget] = useState(null);
  const [tipHandoffType, setTipHandoffType] = useState("guard_desk");
  const [tipNote, setTipNote] = useState("");
  const [tipFile, setTipFile] = useState(null);
  const [submittingTip, setSubmittingTip] = useState(false);
  const [notifications, setNotifications] = useState([]);
  const [listMode, setListMode] = useState("all"); // all | found | lost | saved
  const [showAllItems, setShowAllItems] = useState(false);
  const [editItem, setEditItem] = useState(null);
  const [sortOrder, setSortOrder] = useState("newest");
  const [locationFilter, setLocationFilter] = useState("");
  const [detailItem, setDetailItem] = useState(null);
  const [feedFilter, setFeedFilter] = useState("");
  const [feedCategory, setFeedCategory] = useState("All");
  const [hasSearched, setHasSearched] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [showFilterSheet, setShowFilterSheet] = useState(false);
  const [reportFilter, setReportFilter] = useState("all");
  const [mobileBarsHidden, setMobileBarsHidden] = useState(false);
  const [showMoreMenu, setShowMoreMenu] = useState(false);
  const [confirmState, setConfirmState] = useState(null);
  const lastScrollY = useRef(0);
  const opened = useRef(false);

  useEffect(() => {
    setMobileBarsHidden(false);
    setShowMoreMenu(false);
    window.scrollTo(0, 0);
  }, [activeTab, reportMode]);

  useEffect(() => {
    const onScroll = () => {
      if (window.innerWidth >= 768) {
        setMobileBarsHidden(false);
        return;
      }
      const y = window.scrollY || 0;
      const diff = y - lastScrollY.current;
      const atEnd = y + window.innerHeight >= document.documentElement.scrollHeight - 8;
      if (y <= 20 || atEnd) {
        setMobileBarsHidden(false);
      } else if (diff > 8 && y > 48) {
        setMobileBarsHidden(true);
        setShowMoreMenu(false);
      } else if (diff < -8) {
        setMobileBarsHidden(false);
      }
      lastScrollY.current = y;
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  useEffect(() => {
    // The tab asked for is open now; a reload should start on Browse again
    if (location.state) navigate("/", { replace: true, state: null });
  }, [location.state, navigate]);

  const activeFilterCount = (locationFilter ? 1 : 0) + (feedCategory !== "All" ? 1 : 0) + (sortOrder !== "newest" ? 1 : 0) + (listMode !== "all" ? 1 : 0);

  const currentUser = API.getCurrentUser() || { email: "anonymous", name: "Demo Student", roll_number: "2023504" };

  const loadNotifications = () => {
    API.getNotifications().then((d) => setNotifications(d.notifications || [])).catch(() => {});
  };

  useEffect(() => {
    loadNotifications();

    let es = null;
    if (localStorage.getItem("token")) {
      try {
        es = new EventSource(API.getNotificationStreamUrl());
        es.onmessage = (evt) => {
          try {
            const notif = JSON.parse(evt.data);
            setNotifications((prev) => (prev.some((n) => n.id === notif.id) ? prev : [notif, ...prev]));
            if (notif?.title) toast.info(notif.title);
            if (notif?.title === "Ready to collect") loadFoundItems(true); // brings the code
          } catch {}
        };
      } catch {}
    }

    const timer = setInterval(loadNotifications, 30000);
    return () => {
      clearInterval(timer);
      if (es) es.close();
    };
  }, []);

  useEffect(() => {
    if (activeTab === "alerts" || activeTab === "home") {
      loadNotifications();
    }
    // Again on these pages: others report and collect items meanwhile
    if (!opened.current || ["home", "alerts", "my-reports"].includes(activeTab)) loadFoundItems(opened.current);
    opened.current = true;
  }, [activeTab]);

  const handleSubmitLostTip = async (e) => {
    e.preventDefault();
    if (!foundTipTarget) return;
    setSubmittingTip(true);
    try {
      const form = new FormData();
      form.append("lost_filename", foundTipTarget.filename);
      form.append("handoff_type", tipHandoffType);
      form.append("note", tipNote.trim());
      if (tipFile) form.append("file", tipFile);
      await API.submitLostTip(form);
      toast.success(
        tipHandoffType === "guard_desk"
          ? "Owner notified. Please drop the item at the Gate 1 Security Desk."
          : "Request sent. The owner can now accept and chat with you."
      );
      setFoundTipTarget(null);
      setTipNote("");
      setTipFile(null);
    } catch (err) {
      toast.failed("Could not notify the owner", err);
    } finally {
      setSubmittingTip(false);
    }
  };

  // Quietly: without the loading placeholders or a message, for a list that is already on the screen
  const loadFoundItems = async (quietly = false) => {
    if (!quietly) setLoading(true);
    try {
      const data = await API.getAllFound();
      setFoundItems(data.items || []);
    } catch (error) {
      console.error("Error loading items:", error);
      if (!quietly) toast.failed("Could not load the items", error, () => loadFoundItems());
    } finally {
      if (!quietly) setLoading(false);
    }
  };

  const handleHybridSearch = async (searchPayload) => {
    toast.clear();
    setLoading(true);
    setHasSearched(false);
    try {
      const results = await API.searchLost(searchPayload);
      setSearchResults(results.matches || []);
      setHasSearched(true);
    } catch (error) {
      toast.failed("Could not search", error);
    } finally {
      setLoading(false);
    }
  };

  const [sendFound, sameItemModal] = useReportFound(setLoading);
  const answerStillMissing = useStillMissing(() => loadFoundItems(true));
  const [thankFor, setThankFor] = useState(null); // the collected item whose finder is being thanked
  const [install] = useInstall();

  // Returns whether it was sent, so the form keeps what was typed if not
  const handleReport = async (formData, reportFile, reportType) => {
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
        const res = await sendFound(form);
        if (res.status === "cancelled") return false;
        if (res.status === "same_item") {
          toast.info("It is already on the list. If you have it, please hand it in at the Security Desk.");
          setActiveTab("home");
          return true;
        }
        toast.success(
          res.proactive_alerts > 0
            ? "Item reported. We told someone who may have lost it."
            : "Item reported"
        );
      } else {
        const res = await API.reportLost(form);
        if (res.immediate_matches && res.immediate_matches.length > 0) {
          toast.success("Report sent. We already found a possible match, see Alerts.");
        } else {
          toast.success("Report sent. We'll alert you when something similar turns up.");
        }
      }
      setActiveTab("my-reports");
      loadFoundItems();
      loadNotifications();
      return true;
    } catch (error) {
      toast.failed("Could not send your report", error);
      return false;
    } finally {
      setLoading(false);
    }
  };

  const handleFlagDispute = (filename) => {
    setConfirmState({
      title: "Raise a dispute?",
      message: "Administrators will review this item's claim.",
      confirmLabel: "Raise Dispute",
      danger: true,
      onConfirm: () => performFlagDispute(filename),
    });
  };

  const performFlagDispute = async (filename) => {
    setLoading(true);
    try {
      await API.raiseDispute(filename);
      toast.success("Dispute raised. An admin will look into it.");
      loadFoundItems();
    } catch (error) {
      toast.failed("Could not raise the dispute", error, () => performFlagDispute(filename));
    } finally {
      setLoading(false);
    }
  };

  const handleRemoveReport = (filename) => {
    setConfirmState({
      title: "Remove this report?",
      message: "This permanently deletes the report. It cannot be undone.",
      confirmLabel: "Remove Report",
      danger: true,
      onConfirm: () => performRemoveReport(filename),
    });
  };

  const performRemoveReport = async (filename) => {
    setLoading(true);
    try {
      await API.deleteItem(filename);
      toast.success("Report removed");
      if (detailItem?.filename === filename) setDetailItem(null);
      loadFoundItems();
    } catch (error) {
      toast.failed("Could not remove the report", error, () => performRemoveReport(filename));
    } finally {
      setLoading(false);
    }
  };

  const currentEmail = (currentUser.email || "").trim().toLowerCase();
  const myReportedItems = foundItems
    .filter((item) => currentEmail && (item.reported_by || "").trim().toLowerCase() === currentEmail)
    .sort((a, b) => (b.timestamp || 0) - (a.timestamp || 0));
  const reportGroups = {
    all: myReportedItems,
    lost: myReportedItems.filter((i) => i.status === "lost"),
    found: myReportedItems.filter((i) => i.status !== "lost" && !isClosed(i)),
    closed: myReportedItems.filter(isClosed),
  };
  const visibleMyReports = reportGroups[reportFilter];
  const reportActions = { onOpen: setDetailItem, onEdit: setEditItem, onRemove: (f) => handleRemoveReport(f), onDispute: (f) => handleFlagDispute(f), onStillMissing: answerStillMissing };

  const [savedItems, setSavedItems] = useState(() => readSaved(currentEmail));
  const toggleSaved = (filename) => {
    const next = savedItems.includes(filename) ? savedItems.filter((f) => f !== filename) : [...savedItems, filename];
    setSavedItems(next);
    try { localStorage.setItem(savedKey(currentEmail), JSON.stringify(next)); } catch { toast.error("Could not save the item in this browser"); }
  };

  // The user's own closed reports are only in My Reports
  const activeListSource = foundItems.filter((i) =>
    i.status !== "resolved" &&
    (listMode === "all" || (listMode === "saved" ? savedItems.includes(i.filename) : (i.status === "lost") === (listMode === "lost")))
  );

  const uniqueLocations = useMemo(() => {
    // Keyed case-insensitively so "Hotel" and "hotel" are one option (the filter ignores case too).
    const byKey = new Map();
    foundItems.forEach((i) => {
      const loc = (i.location || "").trim();
      if (loc && !byKey.has(loc.toLowerCase())) byKey.set(loc.toLowerCase(), loc);
    });
    return Array.from(byKey.values());
  }, [foundItems]);

  const isOwnReport = (item) => currentEmail && (item.reported_by || "").trim().toLowerCase() === currentEmail;

  const openFoundTip = (item) => {
    setFoundTipTarget(item);
    setTipHandoffType("guard_desk");
    setTipNote("");
    setTipFile(null);
  };

  // The buttons on a Browse or AI Search card; your own open reports say so instead
  const cardActions = (item) => {
    const own = isOwnReport(item);
    if (item.pickup) return <PickupCode compact pickup={item.pickup} />;
    if (own && item.status !== "claimed") return <p className="item-own">You reported this</p>;
    if (item.status === "lost") return <button type="button" className="btn-primary" onClick={() => openFoundTip(item)}>I found this</button>;
    if (item.status === "ready") return (
      <>
        <p className="item-own">Being collected</p>
        <button type="button" className="btn-secondary" onClick={() => handleFlagDispute(item.filename)}>Raise dispute</button>
      </>
    );
    const handedOver = item.status === "claimed";
    return (
      <>
        {item.can_thank && <button type="button" className="btn-primary" onClick={() => setThankFor(item)}>Thank finder</button>}
        {!own && !(handedOver && item.claimed_by_me) && (
          <button type="button" className="btn-primary" onClick={() => setVerifyItem(item)}>{handedOver ? "Claim again" : "Claim item"}</button>
        )}
        {handedOver && <button type="button" className="btn-secondary" onClick={() => handleFlagDispute(item.filename)}>Raise dispute</button>}
      </>
    );
  };

  const listRank = (item) => (item.pickup ? -1 : isOwnReport(item) ? 2 : ["claimed", "ready"].includes(item.status) ? 1 : 0);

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
    )
    // Handed-over items go after open ones, and the signed-in user's own reports last;
    // the sort order is kept within each group. An item that waits for this user comes first.
    .sort((a, b) => listRank(a) - listRank(b));

  const browseFiltered = Boolean(feedFilter.trim()) || activeFilterCount > 0;
  const recentOnly = !browseFiltered && !showAllItems;
  const shownItems = recentOnly ? visibleFoundItems.slice(0, RECENT_COUNT) : visibleFoundItems;
  const clearFilters = () => { setFeedFilter(""); setFeedCategory("All"); setLocationFilter(""); setListMode("all"); setSortOrder("newest"); };

  const closeFilters = () => closeSmoothly(".mobile-filter-sheet-backdrop", () => setShowFilterSheet(false));
  const closeMore = () => closeSmoothly(".mobile-more-popover", () => setShowMoreMenu(false));

  const listedItem = (n) => foundItems.find((i) => i.filename === n.found_filename);

  return (
    <div className={`page animate-fade-in ${sidebarCollapsed ? "sidebar-collapsed" : ""} ${mobileBarsHidden ? "mobile-bars-hidden" : ""}`}>
      <Header title={PAGE_TITLES[activeTab]} alerts={notifications} setAlerts={setNotifications} onOpenAlerts={() => setActiveTab("alerts")} alertsOpen={activeTab === "alerts"} />

      <main className="page-content">
        {/* === HOME / BROWSE ITEMS (Matches 3-Column Reference) === */}
        {(activeTab === "home" || activeTab === "found") && (
          <div className="animate-slide-up">
          <PageBanner scene="browse" as="h1" title="Browse" />
          <div className="workspace-with-rail">
            {/* Main Column */}
            <div>
              <div className="browse-toolbar">
                <div className="search-field">
                  <SearchIcon />
                  <input
                    type="search"
                    aria-label="Search items"
                    placeholder="Search items, categories or location..."
                    value={feedFilter}
                    onChange={(e) => setFeedFilter(e.target.value)}
                  />
                </div>
                <button
                  type="button"
                  onClick={() => setShowFilterSheet(true)}
                  className={`mobile-filter-btn ${activeFilterCount > 0 ? "active" : ""}`}
                  aria-label="Open filters"
                >
                  <SlidersIcon size={19} />
                  {activeFilterCount > 0 && <span className="mobile-filter-badge">{activeFilterCount}</span>}
                </button>
                <div className="desktop-filters-only flex items-center gap-2">
                  <CustomSelect value={listMode} onChange={setListMode} minWidth={140} options={LIST_MODES} />
                  <CustomSelect
                    value={locationFilter}
                    onChange={setLocationFilter}
                    minWidth={136}
                    options={[
                      { value: "", label: "All Locations" },
                      ...uniqueLocations.map((loc) => ({ value: loc, label: formatLocation(loc) })),
                    ]}
                  />
                  <CustomSelect
                    value={sortOrder}
                    onChange={setSortOrder}
                    minWidth={126}
                    options={[
                      { value: "newest", label: "Newest First" },
                      { value: "oldest", label: "Oldest First" },
                    ]}
                  />
                </div>
              </div>

              <div className="category-tiles" role="group" aria-label="Category">
                {CATEGORY_TILES.map(([name, Icon]) => (
                  <button key={name} type="button" aria-pressed={feedCategory === name} onClick={() => setFeedCategory(name)}>
                    <Icon size={22} />{name}
                  </button>
                ))}
              </div>

              <div className="section-line">
                <h3>{browseFiltered ? `${visibleFoundItems.length} ${visibleFoundItems.length === 1 ? "item" : "items"}` : showAllItems ? "All Items" : "Recently Reported"}</h3>
                {browseFiltered
                  ? <button type="button" onClick={clearFilters}>Clear filters</button>
                  : (showAllItems || visibleFoundItems.length > RECENT_COUNT) && (
                    <button type="button" onClick={() => setShowAllItems((all) => !all)}>
                      {showAllItems ? "Show recent" : <>View All <ArrowRightIcon size={15} /></>}
                    </button>
                  )}
              </div>

              {loading && foundItems.length === 0 ? (
                <SkeletonItemGrid count={6} />
              ) : shownItems.length === 0 ? (
                <div className="alerts-empty">
                  <SearchIcon size={28} />
                  <p>{listMode === "saved" && savedItems.length === 0 ? "Nothing saved yet. Tap the bookmark on an item to keep it here." : browseFiltered ? "Nothing matches your search" : "Nothing reported yet"}</p>
                  <button type="button" className="btn-primary" onClick={() => { setReportMode(null); setActiveTab("report"); }}>
                    Report an item
                  </button>
                </div>
              ) : (
                <div className="item-grid">
                  {shownItems.map((item) => (
                    <ItemCard
                      key={item.filename}
                      item={item}
                      blurPreview={item.status !== "lost" && !isOwnReport(item)}
                      onOpen={setDetailItem}
                      saved={savedItems.includes(item.filename)}
                      onToggleSaved={toggleSaved}
                    >
                      {cardActions(item)}
                    </ItemCard>
                  ))}
                </div>
              )}
            </div>

            {/* Right Rail (hidden on mobile) */}
            <div className="space-y-4 mobile-hide-rail">
              {/* Compact Report Actions above My Alerts */}
              <div className="rail-actions">
                <button
                  onClick={() => { setReportMode("lost"); setActiveTab("report"); }}
                  className="btn-primary"
                >
                  <i className="fas fa-flag mr-1"></i> Report Lost
                </button>
                <button
                  onClick={() => { setReportMode("found"); setActiveTab("report"); }}
                  className="btn-secondary"
                >
                  <i className="fas fa-box-open mr-1"></i> Report Found
                </button>
              </div>

              {/* My Alerts */}
              <div className="card" style={{ padding: "var(--space-4)" }}>
                <div className="flex justify-between items-center mb-3">
                  <h3 style={{ margin: 0, fontSize: "0.95rem", fontWeight: 700 }}>
                    <i className="fas fa-bell mr-2" style={{ color: "var(--primary)" }}></i>My Alerts
                  </h3>
                  <button type="button" onClick={() => setActiveTab("alerts")} style={{ minHeight: 36, background: "none", color: "var(--primary)", fontSize: "0.8rem" }}>
                    View All <ArrowRightIcon size={15} />
                  </button>
                </div>
                {notifications.length === 0 ? (
                  <div>
                    <p style={{ fontSize: "0.78rem", color: "var(--text-muted)", margin: "0 0 8px" }}>No alerts yet. Alerts appear when a matching item is found.</p>
                    <button
                      type="button"
                      onClick={() => { setReportMode("lost"); setActiveTab("report"); }}
                      className="btn-secondary"
                    >
                      Report a lost item
                    </button>
                  </div>
                ) : (
                  <div className="space-y-2">
                    {notifications.slice(0, 3).map((n) => (
                      <div key={n.id} style={{ padding: 10, borderRadius: 10, background: n.is_read ? "#f8fafc" : "#f0fdfa", border: "1px solid var(--border)" }}>
                        <p style={{ margin: 0, fontSize: "0.78rem", fontWeight: 700 }}>{n.title}</p>
                        {n.title === "Ready to collect" && listedItem(n)?.pickup
                          ? <div style={{ marginTop: 6 }}><PickupCode compact pickup={listedItem(n).pickup} /></div>
                          : <p style={{ margin: "2px 0 0", fontSize: "0.72rem", color: "var(--text-muted)" }} className="line-clamp-2">{n.message}</p>}
                        {listedItem(n) && (
                          <button type="button" className="soft-btn" style={{ width: "100%", marginTop: 8 }} onClick={() => setDetailItem(listedItem(n))}>
                            View item <ArrowRightIcon size={15} />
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
          </div>
        )}

        {/* === AI SEARCH TAB (Panel 2) === */}
        {activeTab === "lost" && (
          <div className="animate-slide-up">
            <SearchBar onSearch={handleHybridSearch} loading={loading}>
            {searchResults.length > 0 && (
              <>
                <div className="section-line">
                  <h3>Possible matches ({searchResults.length})</h3>
                </div>
                <div className="item-grid">
                  {searchResults.map((item) => {
                    const sure = String(item.confidence || "").toLowerCase();
                    return (
                      <ItemCard key={item.filename} item={item} blurPreview={item.status !== "lost" && !isOwnReport(item)} onOpen={setDetailItem}>
                        <span className={`badge ${sure === "high" ? "badge-success" : sure === "medium" ? "badge-warning" : "badge-danger"}`}>
                          {item.confidence} ({Math.round(item.similarity * 100)}%)
                        </span>
                        {cardActions(item)}
                      </ItemCard>
                    );
                  })}
                </div>
              </>
            )}

            {hasSearched && !loading && (
              <div className="card" style={{ marginTop: 16, padding: "var(--space-4)", display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 12 }}>
                <div>
                  <p style={{ margin: 0, fontWeight: 700, fontSize: "0.9rem" }}>{searchResults.length ? "Didn't find your item yet?" : "No matches found"}</p>
                  <p style={{ margin: "2px 0 0", fontSize: "0.78rem", color: "var(--text-muted)" }}>
                    Save a Lost Report so we automatically alert you via Email, Telegram, or In-App when a match is found.
                  </p>
                </div>
                <button
                  onClick={() => { setReportMode("lost"); setActiveTab("report"); }}
                  className="btn-primary"
                >
                  <i className="fas fa-flag mr-1"></i> Save as Lost Report
                </button>
              </div>
            )}
            </SearchBar>
          </div>
        )}

        {/* === REPORT ITEM TAB (Panel 3) === */}
        {activeTab === "report" && (reportMode ? (
          <ReportForm
            initialType={reportMode}
            onSubmit={handleReport}
            loading={loading}
            onCancel={() => setReportMode(null)}
          />
        ) : (
          <ReportStart
            reports={myReportedItems.slice(0, 3)}
            onChoose={setReportMode}
            onViewAll={() => { setReportFilter("all"); setActiveTab("my-reports"); }}
            {...reportActions}
          />
        ))}

        {/* === QR REGISTRY TAB (Panel 5) === */}
        {activeTab === "registry" && <RegistryPanel />}

        {/* === ALERTS TAB (Panel 6) === */}
        {activeTab === "alerts" && (
          <div className="animate-slide-up">
            <PageBanner scene="alerts" title="Alerts" />
            <AlertsPanel
              notifications={notifications}
              setNotifications={setNotifications}
              items={foundItems}
              canOpen={(n) => Boolean(listedItem(n))}
              onOpenItem={(n) => setDetailItem(listedItem(n))}
              onOpenChat={() => setActiveTab("chat")}
              onStillMissing={answerStillMissing}
              onThank={setThankFor}
            >
              <div className="flex gap-2 justify-center flex-wrap">
                <button type="button" className="btn-primary" onClick={() => { setReportMode("lost"); setActiveTab("report"); }}>
                  Report a lost item
                </button>
                <button type="button" className="btn-secondary" onClick={() => setActiveTab("registry")}>
                  Register belongings
                </button>
              </div>
            </AlertsPanel>
          </div>
        )}

        {/* === MY REPORTS TAB === */}
        {activeTab === "my-reports" && (
          <div className="animate-slide-up">
            <PageBanner scene="reports" title="My Reports" />

            <div className="pill-row">
              {[["all", "All"], ["lost", "Lost", SearchIcon], ["found", "Found", BoxIcon], ["closed", "Closed", CheckCircleIcon]].map(([id, label, Icon]) => (
                <button key={id} type="button" className="pill" aria-pressed={reportFilter === id} onClick={() => setReportFilter(id)}>
                  {Icon && <Icon size={15} />}{label} ({reportGroups[id].length})
                </button>
              ))}
            </div>

            {visibleMyReports.length === 0 ? (
              <div className="alerts-empty">
                <FileTextIcon size={28} />
                <p>{myReportedItems.length === 0 ? "You haven't reported anything yet" : "No reports in this category yet"}</p>
                <button type="button" className="btn-primary" onClick={() => { setReportMode(null); setActiveTab("report"); }}>
                  Report an item
                </button>
              </div>
            ) : (
              <div className="report-grid">
                {visibleMyReports.map((item) => <ReportCard key={item.filename} item={item} {...reportActions} />)}
              </div>
            )}
          </div>
        )}

        {/* === CHAT & SUPPORT TAB (Panel 4) === */}
        {activeTab === "chat" && <CampusChat portalRole="student" />}

        <CampusArt />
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
              width: 36, height: 36, borderRadius: 10, border: "1px solid var(--border)",
              background: "#f8fafc", color: "var(--text-secondary)", cursor: "pointer",
              display: "flex", alignItems: "center", justifyContent: "center", flexShrink: 0
            }}
          >
            {sidebarCollapsed ? <ExpandRightIcon /> : <CollapseLeftIcon />}
          </button>
        </div>

        <div className="sidebar-nav-links">
          <button onClick={() => setActiveTab("home")} data-tooltip="Browse Items" className={`nav-item ${activeTab === "home" || activeTab === "found" ? "active" : ""}`}>
            <HomeIcon />
            <span className="nav-label-desktop">Browse Items</span>
            <span className="nav-label-mobile">Browse</span>
          </button>
          <button onClick={() => setActiveTab("lost")} data-tooltip="AI Search" className={`nav-item ${activeTab === "lost" ? "active" : ""}`}>
            <AiIcon />
            <span>AI Search</span>
          </button>
          <button onClick={() => { setReportMode(null); setActiveTab("report"); }} data-tooltip="Report Item" className={`nav-item ${activeTab === "report" ? "active" : ""}`}>
            <PlusCircleIcon />
            <span className="nav-label-desktop">Report Item</span>
            <span className="nav-label-mobile">Report</span>
          </button>
          <button onClick={() => setActiveTab("chat")} data-tooltip="Chat & Support" className={`nav-item ${activeTab === "chat" ? "active" : ""}`}>
            <ChatIcon />
            <span className="nav-label-desktop">Chat &amp; Support</span>
            <span className="nav-label-mobile">Chat</span>
          </button>
          <button onClick={() => setActiveTab("registry")} data-tooltip="QR Registry" className={`nav-item nav-desktop-only ${activeTab === "registry" ? "active" : ""}`}>
            <QrIcon /><span>QR Registry</span>
          </button>
          <button onClick={() => setActiveTab("alerts")} data-tooltip="Alerts" className={`nav-item nav-desktop-only ${activeTab === "alerts" ? "active" : ""}`} style={{ position: "relative" }}>
            <BellIcon /><span>Alerts</span>
            {notifications.some((n) => !n.is_read) && (
              <span style={{
                marginLeft: "auto",
                fontSize: "0.65rem",
                fontWeight: 700,
                padding: "1px 6px",
                borderRadius: 999,
                background: "#f0fdfa",
                color: "#047857",
              }}>
                {notifications.filter((n) => !n.is_read).length}
              </span>
            )}
          </button>
          <button onClick={() => setActiveTab("my-reports")} data-tooltip="My Reports" className={`nav-item nav-desktop-only ${activeTab === "my-reports" ? "active" : ""}`}>
            <FileTextIcon /><span>My Reports</span>
          </button>

          {/* Mobile "More" button */}
          <button
            type="button"
            onClick={() => (showMoreMenu ? closeMore() : setShowMoreMenu(true))}
            aria-label="More options"
            className={`nav-item nav-mobile-only ${showMoreMenu || ["registry", "my-reports"].includes(activeTab) ? "active" : ""}`}
            style={{ position: "relative" }}
          >
            <MoreHorizontalIcon />
            <span>More</span>
          </button>
        </div>

        {/* Mobile "More" Popover Menu */}
        {showMoreMenu && (
          <>
            <div className="mobile-more-backdrop" onClick={closeMore} />
            <div className="mobile-more-popover" role="menu">
              <button
                type="button"
                onClick={() => { setActiveTab("registry"); setShowMoreMenu(false); }}
                className={`mobile-more-item ${activeTab === "registry" ? "active" : ""}`}
              >
                <QrIcon />
                <span>QR Registry</span>
              </button>
              <button
                type="button"
                onClick={() => { setActiveTab("my-reports"); setShowMoreMenu(false); }}
                className={`mobile-more-item ${activeTab === "my-reports" ? "active" : ""}`}
              >
                <FileTextIcon />
                <span>My Reports</span>
              </button>
              {install && (
                <button type="button" className="mobile-more-item" onClick={() => { setShowMoreMenu(false); install(); }}>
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
                {currentUser.picture ? (
                  <img
                    src={currentUser.picture}
                    alt={currentUser.name || "User"}
                    referrerPolicy="no-referrer"
                    style={{ width: "100%", height: "100%", objectFit: "cover" }}
                    onError={(e) => {
                      e.target.style.display = "none";
                    }}
                  />
                ) : (
                  (currentUser.name || "U").charAt(0).toUpperCase()
                )}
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

      {/* Mobile Filter Sheet */}
      {showFilterSheet && (
        <div className="mobile-filter-sheet-backdrop" onClick={closeFilters}>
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
                      setListMode("all");
                    }}
                    style={{ background: "none", border: "none", color: "#047857", fontSize: "0.8rem", fontWeight: 600, cursor: "pointer" }}
                  >
                    Reset
                  </button>
                )}
                <button
                  type="button"
                  className="modal-close"
                  onClick={closeFilters}
                  aria-label="Close filters"
                >
                  <i className="fas fa-times"></i>
                </button>
              </div>
            </div>

            <div className="space-y-4">
              <div>
                <div style={{ fontSize: "0.78rem", fontWeight: 700, color: "var(--text-secondary)", marginBottom: 8 }}>
                  Show
                </div>
                <div className="flex flex-wrap gap-2">
                  {LIST_MODES.map((mode) => (
                    <button key={mode.value} type="button" onClick={() => setListMode(mode.value)} className={`filter-chip ${listMode === mode.value ? "active" : ""}`}>
                      {mode.label}
                    </button>
                  ))}
                </div>
              </div>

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
                      {formatLocation(loc)}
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
                onClick={closeFilters}
                className="btn-primary btn-full"
                style={{ marginTop: 8, padding: "11px 16px", background: "#047857" }}
              >
                Show {visibleFoundItems.length} {visibleFoundItems.length === 1 ? "Item" : "Items"}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Item Overview Modal */}
      {detailItem && (
        <ItemOverviewModal
          item={detailItem}
          onClose={() => closeSmoothly(".details-overlay", () => setDetailItem(null))}
          role="student"
          currentUserEmail={currentUser.email}
          onClaimClick={(it) => setVerifyItem(it)}
          onFoundThisClick={openFoundTip}
          onRemoveReport={(fname) => handleRemoveReport(fname)}
          onRaiseDispute={(it) => handleFlagDispute(it.filename)}
          onChat={() => { setDetailItem(null); setActiveTab("chat"); }}
          onThank={setThankFor}
        />
      )}

      {/* I Found This Modal */}
      {foundTipTarget && createPortal(
        <div className="modal-overlay" onClick={() => setFoundTipTarget(null)}>
          <div className="modal-card" style={{ maxWidth: 460, padding: 20 }} onClick={(e) => e.stopPropagation()}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
              <h3 style={{ margin: 0, fontSize: "1.05rem", fontWeight: 700 }}>
                <i className="fas fa-hand-holding-heart mr-2" style={{ color: "#047857" }}></i>
                I Found This Item
              </h3>
              <button
                type="button"
                aria-label="Close"
                onClick={() => setFoundTipTarget(null)}
                style={{ margin: "-10px -10px -10px 0", width: 40, height: 40, background: "none", border: "none", fontSize: "1rem", color: "#5f6b7a", cursor: "pointer" }}
              >
                <i className="fas fa-times"></i>
              </button>
            </div>
            <p style={{ fontSize: "0.8rem", color: "var(--text-muted)", marginBottom: 14 }}>
              Help return <b>{foundTipTarget.description || "this item"}</b> safely. The owner&apos;s contact stays private until they accept.
            </p>
            <Form onSubmit={handleSubmitLostTip} className="space-y-3">
              <div className="grid gap-2" style={{ gridTemplateColumns: "1fr 1fr" }}>
                <button
                  type="button"
                  onClick={() => setTipHandoffType("guard_desk")}
                  style={{
                    padding: "10px 8px",
                    borderRadius: 10,
                    border: tipHandoffType === "guard_desk" ? "2px solid #047857" : "1px solid var(--border)",
                    background: tipHandoffType === "guard_desk" ? "#e6f4f1" : "#ffffff",
                    color: tipHandoffType === "guard_desk" ? "#047857" : "#334155",
                    fontSize: "0.78rem",
                    fontWeight: 700,
                    cursor: "pointer",
                  }}
                >
                  <i className="fas fa-shield-halved mr-1"></i> Dropped at Guard Desk
                </button>
                <button
                  type="button"
                  onClick={() => setTipHandoffType("direct_connect")}
                  style={{
                    padding: "10px 8px",
                    borderRadius: 10,
                    border: tipHandoffType === "direct_connect" ? "2px solid #047857" : "1px solid var(--border)",
                    background: tipHandoffType === "direct_connect" ? "#e6f4f1" : "#ffffff",
                    color: tipHandoffType === "direct_connect" ? "#047857" : "#334155",
                    fontSize: "0.78rem",
                    fontWeight: 700,
                    cursor: "pointer",
                  }}
                >
                  <i className="fas fa-comments mr-1"></i> Connect with Owner
                </button>
              </div>

              <div>
                <label style={{ display: "block", fontSize: "0.78rem", fontWeight: 700, marginBottom: 6 }}>
                  Where did you find it / handover note *
                </label>
                <textarea
                  name="tip_note"
                  required
                  minLength={3}
                  placeholder={
                    tipHandoffType === "guard_desk"
                      ? "E.g., Found in C101 and handed to Gate 1 Security Guard."
                      : "E.g., Found near Library 2nd floor, let's meet at Student Center."
                  }
                  value={tipNote}
                  onChange={(e) => setTipNote(e.target.value)}
                  style={{ minHeight: 86, resize: "vertical" }}
                />
                <FieldNote name="tip_note">Write a short note, at least 3 letters</FieldNote>
              </div>

              <div>
                <label style={{ display: "block", fontSize: "0.78rem", fontWeight: 700, marginBottom: 6 }}>
                  Photo proof (optional)
                </label>
                <input
                  type="file"
                  accept="image/*"
                  onChange={(e) => setTipFile(e.target.files?.[0] || null)}
                />
              </div>

              <div className="flex gap-2 pt-2">
                <button
                  type="button"
                  onClick={() => setFoundTipTarget(null)}
                  className="btn-secondary"
                  style={{ flex: 1 }}
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={submittingTip}
                  className="btn-primary"
                  style={{ flex: 2, background: "#047857" }}
                >
                  {submittingTip ? "Sending..." : "Notify Owner"}
                </button>
              </div>
            </Form>
          </div>
        </div>,
        document.body
      )}

      {editItem && (
        <EditReportModal
          item={editItem}
          onClose={() => closeSmoothly(".modal-overlay", () => setEditItem(null))}
          onSaved={() => { setEditItem(null); loadFoundItems(); }}
        />
      )}

      {verifyItem && (
        <ClaimVerifyModal
          item={verifyItem}
          onClose={() => closeSmoothly(".claim-overlay", () => setVerifyItem(null))}
          onSubmitted={() => loadFoundItems()}
          onChat={() => { setVerifyItem(null); setActiveTab("chat"); }}
          onBrowse={() => { setVerifyItem(null); setActiveTab("home"); }}
          onReportLost={() => { setVerifyItem(null); setReportMode("lost"); setActiveTab("report"); }}
        />
      )}

      {sameItemModal}
      {thankFor && (
        <ThankFinderModal item={thankFor} onClose={() => closeSmoothly(".modal-overlay", () => setThankFor(null))} onSent={() => { setThankFor(null); loadFoundItems(true); }} />
      )}

      {confirmState && (
        <ConfirmModal
          title={confirmState.title}
          message={confirmState.message}
          confirmLabel={confirmState.confirmLabel}
          danger={confirmState.danger}
          onCancel={() => closeSmoothly(".modal-overlay", () => setConfirmState(null))}
          onConfirm={() => {
            const run = confirmState.onConfirm;
            setConfirmState(null);
            run();
          }}
        />
      )}
    </div>
  );
}
