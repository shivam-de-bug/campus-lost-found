import { useState, useEffect } from "react";
import { useNavigate } from "react-router-dom";
import API from "../api/apiClient";
import { useToast } from "../components/ToastContext";
import Header from "../components/Header";
import PageBanner from "../components/PageBanner";
import ReportForm from "../components/ReportForm";
import CampusChat from "../components/CampusChat";
import Desk from "../components/guard/Desk";
import Claims from "../components/guard/Claims";
import HandOver from "../components/guard/HandOver";
import HandedOver from "../components/guard/HandedOver";
import { isAnswered, isPending } from "../utils/claimStatus";
import useFreshClaims from "../utils/useFreshClaims";
import { closeSmoothly } from "../utils/motion";
import { NO_FILTERS } from "../utils/deskFilters";
import ItemOverviewModal from "../components/ItemOverviewModal";
import { useLanguage } from "../components/LanguageContext";
import { ArrowLeftIcon, BellIcon, BoxIcon, PlusCircleIcon, ClipboardCheckIcon, ChatIcon, ShieldCheckIcon } from "../components/Icons";

export default function Guard() {
  const navigate = useNavigate();
  const toast = useToast();
  const { lang, t, translateBatch } = useLanguage();
  const currentUser = API.getCurrentUser() || {};
  const [items, setItems] = useState([]);
  const [claims, setClaims] = useState([]);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [activeTab, setActiveTab] = useState("desk");
  const [handOverItem, setHandOverItem] = useState(null); // its form covers the open tab
  const [claimsFor, setClaimsFor] = useState(null); // show only this item's claims
  const [detailItem, setDetailItem] = useState(null);
  const [unreadAlerts, setUnreadAlerts] = useState(0);
  const [deskFilters, setDeskFilters] = useState(NO_FILTERS);

  useEffect(() => { window.scrollTo(0, 0); }, [activeTab, handOverItem]);

  useEffect(() => {
    loadInventory();
    API.getNotifications().then((d) => setUnreadAlerts((d.notifications || []).filter((n) => !n.is_read).length)).catch(() => {});
  }, []);

  useEffect(() => {
    if (lang !== "hinglish") return;
    const toTranslate = [
      ...items.map((i) => i.description),
      ...claims.flatMap((c) => {
        try {
          const qs = JSON.parse(c.questions_json || "[]");
          const ans = JSON.parse(c.answers_json || "[]");
          return [...qs, ...ans];
        } catch {
          return [];
        }
      }),
    ].filter(Boolean);
    if (toTranslate.length > 0) translateBatch(toTranslate);
  }, [lang, items, claims, translateBatch]);

  useFreshClaims(setClaims);

  const loadInventory = async () => {
    setLoading(true);
    try {
      const [data, claimsData] = await Promise.all([
        API.getAllFound(),
        API.getClaims().catch(() => ({ claims: [] })),
      ]);
      setItems(data.items || []);
      setClaims(claimsData.claims || []);
    } catch (error) {
      console.error("Error loading items:", error);
    } finally { setLoading(false); }
  };

  const handleDecideClaim = async (claimId, decision) => {
    setBusy(true);
    try {
      await API.decideClaim(claimId, decision);
      toast.success(`Claim ${decision} successfully!`);
      loadInventory();
    } catch (err) {
      toast.error(err.message);
    } finally {
      setBusy(false);
    }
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
        setActiveTab("desk");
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
        setActiveTab("desk");
        loadInventory();
      } catch (error) {
        toast.error("Error reporting lost item: " + error.message);
      } finally { setLoading(false); }
    }
  };

  const confirmHandOver = async (item, name, roll) => {
    setBusy(true);
    try {
      await API.updateItemStatus(item.filename, "claimed", roll, name);
      toast.success("Item handed over!");
      setHandOverItem(null);
      loadInventory();
    } catch (error) {
      toast.error("Error handing over the item: " + error.message);
    } finally { setBusy(false); }
  };

  const go = (tab) => { setActiveTab(tab); setHandOverItem(null); setClaimsFor(null); };
  const locations = Array.from(new Set(items.map((i) => (i.location || "").trim()).filter(Boolean)));
  const toDecide = claims.filter((c) => isPending(c) && isAnswered(c));
  const waiting = toDecide.length + items.filter((i) => i.status === "disputed").length;
  const showing = handOverItem ? "handover" : activeTab;
  const titles = { desk: t("desk"), add: t("addItem"), claims: t("claims"), given: t("handedOver"), chat: t("chat"), handover: t("handOver") };

  const NAV = [
    ["desk", BoxIcon], ["add", PlusCircleIcon, "nav-desktop-only"], ["claims", ShieldCheckIcon, "", waiting], ["given", ClipboardCheckIcon], ["chat", ChatIcon],
  ];

  return (
    <div className={`page guard-page animate-fade-in ${handOverItem ? "is-handover" : ""}`}>
      <Header title={titles[showing]} />

      <main className="page-content">
        {showing === "handover" && (
          <HandOver key={handOverItem.filename} item={handOverItem} busy={busy} onBack={() => setHandOverItem(null)} onConfirm={confirmHandOver} />
        )}
        {showing === "desk" && (
          <Desk
            items={items}
            waitingFor={(filename) => toDecide.filter((c) => c.item_filename === filename).length}
            loading={loading}
            filters={deskFilters}
            onFilters={setDeskFilters}
            locations={locations}
            onAdd={() => go("add")}
            onOpen={setDetailItem}
            onHandOver={setHandOverItem}
            onReview={(item) => { go("claims"); setClaimsFor(item.filename); }}
          />
        )}
        {showing === "add" && (
          <div className="add-item">
            <PageBanner scene="guard-add" title={t("addItem")} line={t("addItemLine")} />
            <button type="button" className="back-link phone-only" onClick={() => go("desk")}><ArrowLeftIcon size={17} />{t("desk")}</button>
            <ReportForm hideHeader onSubmit={handleReportIntake} loading={loading} onCancel={() => go("desk")} />
          </div>
        )}
        {showing === "claims" && (
          <Claims
            items={items}
            claims={claims}
            busy={busy}
            only={claimsFor}
            onShowAll={() => setClaimsFor(null)}
            onDecide={handleDecideClaim}
            onResolve={setHandOverItem}
            onOpenItem={setDetailItem}
          />
        )}
        {showing === "given" && <HandedOver items={items} locations={locations} onOpen={setDetailItem} />}
        {showing === "chat" && <CampusChat portalRole="guard" />}
      </main>

      {/* Side menu on laptops, bottom menu on phones */}
      <nav className="bottom-nav">
        <div className="sidebar-brand" style={{ alignItems: "center", gap: 10 }}>
          <img src="/logo.png" alt="404 Found" style={{ width: 32, height: 32, borderRadius: 8, objectFit: "contain", flexShrink: 0 }} />
          <div>
            <h1 style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "1.02rem", fontWeight: 800, margin: 0, color: "#0f172a" }}>404 Found</h1>
            <span style={{ fontSize: "0.66rem", color: "var(--text-muted)", display: "block" }}>IIITD Lost &amp; Found</span>
          </div>
        </div>

        <div className="sidebar-nav-links">
          {NAV.map(([id, Icon, only = "", count = 0]) => (
            <button key={id} type="button" onClick={() => go(id)} className={`nav-item ${only} ${activeTab === id ? "active" : ""}`}>
              <Icon />
              <span>{titles[id]}</span>
              {count > 0 && <span className="nav-count">{count}</span>}
            </button>
          ))}
          <button type="button" onClick={() => navigate("/notifications")} className="nav-item nav-desktop-only">
            <BellIcon />
            <span>{t("alerts")}</span>
            {unreadAlerts > 0 && <span className="nav-count">{unreadAlerts}</span>}
          </button>
        </div>

        <div className="sidebar-user guard-user">
          <button type="button" onClick={() => navigate("/profile")}>
            <span className="chat-avatar">{(currentUser.name || "G").charAt(0).toUpperCase()}</span>
            <span><strong>{currentUser.name || t("securityStaff")}</strong><span>{t("viewProfile")}</span></span>
          </button>
          <button type="button" className="line-btn is-danger" onClick={() => { API.logout(); navigate("/login"); }}>{t("signOut")}</button>
        </div>
      </nav>

      {detailItem && (
        <ItemOverviewModal
          item={detailItem}
          onClose={() => closeSmoothly(".details-overlay", () => setDetailItem(null))}
          role="guard"
          onGuardHandover={setHandOverItem}
        />
      )}
    </div>
  );
}
