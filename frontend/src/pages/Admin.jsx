import { useState, useEffect, useMemo, useRef } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import API from "../api/apiClient";
import { useToast } from "../components/ToastContext";
import { EnglishOnly } from "../components/LanguageContext";
import Header from "../components/Header";
import Sidebar from "../components/Sidebar";
import CampusChat from "../components/CampusChat";
import StaffAlerts from "../components/StaffAlerts";
import StaffPanel from "../components/StaffPanel";
import ItemOverviewModal from "../components/ItemOverviewModal";
import ConfirmModal from "../components/ConfirmModal";
import Claims from "../components/guard/Claims";
import Dashboard from "../components/admin/Dashboard";
import Items from "../components/admin/Items";
import Trends from "../components/admin/Trends";
import Reports from "../components/admin/Reports";
import ResetData from "../components/admin/ResetData";
import { BellIcon, BoxIcon, ChatIcon, DashboardIcon, FileTextIcon, ShieldCheckIcon, TrendingUpIcon, UsersIcon } from "../components/Icons";
import { isAnswered, isPending } from "../utils/claimStatus";
import { downloadCsv, reportRows } from "../utils/csvReports";
import { closeSmoothly } from "../utils/motion";
import useFreshClaims from "../utils/useFreshClaims";
import useAlerts from "../utils/useAlerts";

const EVERYTHING = { category: "All", location: "All", days: "all" };
const READY_REPORTS = [
  { id: 1, name: "Campus inventory", type: "inventory", ...EVERYTHING },
  { id: 2, name: "Items handed over", type: "recovery", ...EVERYTHING },
  { id: 3, name: "Claims and disputes", type: "claims", ...EVERYTHING },
];

export default function Admin() {
  const toast = useToast();
  const navigate = useNavigate();
  const { state: asked } = useLocation();
  const [section, setSection] = useState(asked?.tab || "dashboard");
  const [alerts, setAlerts, unreadAlerts] = useAlerts();
  const [items, setItems] = useState([]);
  const [erased, setErased] = useState([]); // only their text is left
  const [users, setUsers] = useState([]);
  const [claims, setClaims] = useState([]);
  const [qrTags, setQrTags] = useState(0);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState("");
  const [period, setPeriod] = useState("30");
  const [itemsTab, setItemsTab] = useState("all");
  const [claimsTab, setClaimsTab] = useState("waiting");
  const [chatWith, setChatWith] = useState(null);
  const [reports, setReports] = useState(READY_REPORTS);
  const [detailItem, setDetailItem] = useState(null);
  const [keptPlaces, setKeptPlaces] = useState(null); // places used before; null if the server can't save them yet
  const [deleting, setDeleting] = useState(null);
  const [puttingBack, setPuttingBack] = useState(null);

  useEffect(() => { window.scrollTo(0, 0); }, [section]);
  useFreshClaims(setClaims);

  // Quietly: without the loading placeholders or a message, for a page that is already filled
  const load = async (quietly = false) => {
    if (!quietly) setLoading(true);
    const part = (request, use) => request.then(use).catch((err) => {
      console.error("Could not load part of the admin page:", err);
      if (!quietly) toast.failed("Could not load everything on this page", err, () => load());
    });
    await Promise.all([
      part(API.getAllFound(), (d) => { setItems(d.items || []); setKeptPlaces(d.kept_places || null); }),
      part(API.getItemArchive(), (d) => setErased(d.items || [])),
      part(API.getUsers(), (d) => setUsers(d.users || [])),
      part(API.getClaims(), (d) => setClaims(d.claims || [])),
      part(API.getAnalytics(), (d) => setQrTags(d.summary?.registered_belongings ?? 0)),
    ]);
    setLoading(false);
  };

  const opened = useRef(false);
  useEffect(() => {
    load(opened.current); // again on every change of page: others report and collect items meanwhile
    opened.current = true;
  }, [section]);

  // Every item ever reported, including those erased since
  const records = useMemo(() => {
    const known = new Set(items.map((i) => i.filename));
    return [...items, ...erased.filter((i) => !known.has(i.filename)).map((i) => ({ ...i, status: i.status === "unclaimed" ? "unclaimed (removed)" : "claimed" }))];
  }, [items, erased]);
  const locations = useMemo(() => Array.from(new Set(items.map((i) => (i.location || "").trim()).filter(Boolean))), [items]);
  const waiting = claims.filter((c) => isPending(c) && isAnswered(c)).length + items.filter((i) => i.status === "disputed").length;

  const go = (id) => { setSection(id); setItemsTab("all"); setClaimsTab("waiting"); setChatWith(null); };

  useEffect(() => {
    // The page asked for is open now; a reload should start on the dashboard again
    if (asked) navigate("/admin", { replace: true, state: null });
  }, [asked, navigate]);

  const download = (report) => {
    const rows = reportRows(report.type, report, records, claims);
    downloadCsv(report.name, rows);
    toast.success(`${report.name} downloaded`);
  };
  const createReport = (report) => {
    const made = { ...report, id: Date.now() };
    setReports((all) => [made, ...all]);
    download(made);
  };

  const deleteItem = async ({ filename }) => {
    setDeleting(null);
    setBusy("Deleting the item…");
    try {
      await API.deleteItem(filename);
      toast.success("Item deleted");
      load();
    } catch (err) {
      toast.failed("Could not delete the item", err, () => deleteItem({ filename }));
    } finally { setBusy(""); }
  };

  const putBack = async (item) => {
    setPuttingBack(null);
    try {
      await API.updateItemStatus(item.filename, "held");
      toast.success("Back at the desk. We told the student.");
      load(true);
    } catch (err) {
      toast.failed("Could not put the item back", err, () => putBack(item));
    }
  };

  const saveKeptAt = async (item, keptAt) => {
    try {
      await API.setKeptAt(item.filename, keptAt);
      setDetailItem((open) => open && { ...open, kept_at: keptAt });
      load(true);
      return true;
    } catch (err) {
      toast.failed("Could not save the place", err);
      return false;
    }
  };

  const resetData = async () => {
    setBusy("Deleting all data…");
    try {
      await API.resetSiteData();
      toast.success("All data deleted");
      load();
      return true;
    } catch (err) {
      toast.failed("Could not delete the data", err);
      return false;
    } finally { setBusy(""); }
  };

  const links = [
    { id: "dashboard", label: "Dashboard", Icon: DashboardIcon },
    { id: "items", label: "Items", Icon: BoxIcon },
    { id: "claims", label: "Claims", Icon: ShieldCheckIcon, count: waiting },
    { id: "trends", label: "Trends", Icon: TrendingUpIcon, inMore: true },
    { id: "reports", label: "Reports", Icon: FileTextIcon, inMore: true },
    { id: "chat", label: "Chat", Icon: ChatIcon },
    { id: "staff", label: "Staff", Icon: UsersIcon, inMore: true },
    { id: "alerts", label: "Alerts", Icon: BellIcon, count: unreadAlerts, inHeader: true },
  ];

  return (
    <div className="page staff-page admin-page animate-fade-in">
      <Header title={links.find((l) => l.id === section).label} alerts={alerts} setAlerts={setAlerts} onOpenAlerts={() => go("alerts")} alertsOpen={section === "alerts"} />
      {/* Only the chat follows the language switch, which is inside it */}
      <EnglishOnly>
        {section !== "chat" && <main className="page-content">
          {section === "dashboard" && (
            <Dashboard items={items} records={records} claims={claims} users={users.length} qrTags={qrTags} loading={loading} period={period} onPeriod={setPeriod}
              onClaims={(tab) => { go("claims"); setClaimsTab(tab); }} onItems={(tab) => { go("items"); setItemsTab(tab); }} onOpen={setDetailItem} />
          )}
          {section === "items" && <Items items={items} loading={loading} tab={itemsTab} onTab={setItemsTab} onOpen={setDetailItem} onDelete={setDeleting} />}
          {section === "claims" && (
            <Claims viewOnly items={items} claims={claims} initialTab={claimsTab} onOpenItem={setDetailItem} onMessage={(person) => { go("chat"); setChatWith(person); }} />
          )}
          {section === "trends" && <Trends items={items} records={records} period={period} onPeriod={setPeriod} onOpen={setDetailItem} onExport={() => download({ ...READY_REPORTS[0], name: "Trends export" })} />}
          {section === "reports" && <Reports reports={reports} locations={locations} onCreate={createReport} onDownload={download} />}
          {section === "alerts" && <StaffAlerts items={items} notifications={alerts} setNotifications={setAlerts} onOpenItem={setDetailItem} onOpenChat={() => go("chat")} onChanged={() => load(true)} />}
          {section === "staff" && <><StaffPanel /><ResetData busy={Boolean(busy)} onReset={resetData} /></>}
        </main>}
        <Sidebar links={links} active={section} onGo={go} />
      </EnglishOnly>
      {section === "chat" && <main className="page-content"><CampusChat portalRole="admin" openWith={chatWith} /></main>}

      {busy && (
        <div className="modal-overlay" style={{ zIndex: 100 }}>
          <p className="card busy-note" role="status"><i className="fas fa-circle-notch fa-spin"></i>{busy}</p>
        </div>
      )}
      {detailItem && (
        <ItemOverviewModal item={detailItem} role="admin" onClose={() => closeSmoothly(".details-overlay", () => setDetailItem(null))} onAdminDelete={setDeleting} onAdminPutBack={setPuttingBack} keptPlaces={keptPlaces} onKeptAt={saveKeptAt} />
      )}
      {puttingBack && (
        <ConfirmModal title="Put it back at the desk?" message="The code stops working and others can claim the item again. We tell the student."
          confirmLabel="Put back at the desk" onCancel={() => closeSmoothly(".modal-overlay", () => setPuttingBack(null))} onConfirm={() => putBack(puttingBack)} />
      )}
      {deleting && (
        <ConfirmModal danger title="Delete this item?" message={`"${deleting.description || deleting.category || "This item"}" is deleted for good, with its photos. This cannot be undone.`}
          confirmLabel="Delete item" onCancel={() => closeSmoothly(".modal-overlay", () => setDeleting(null))} onConfirm={() => deleteItem(deleting)} />
      )}
    </div>
  );
}
