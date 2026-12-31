import { useState, useEffect, useRef } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import API from "../api/apiClient";
import { useToast } from "../components/ToastContext";
import Header from "../components/Header";
import Sidebar from "../components/Sidebar";
import StaffAlerts from "../components/StaffAlerts";
import useReportFound from "../utils/useReportFound";
import PageBanner from "../components/PageBanner";
import ReportForm from "../components/ReportForm";
import CampusChat from "../components/CampusChat";
import Desk from "../components/guard/Desk";
import Claims from "../components/guard/Claims";
import HandOver from "../components/guard/HandOver";
import HandedOver from "../components/guard/HandedOver";
import { isAnswered, isPending } from "../utils/claimStatus";
import useFreshClaims from "../utils/useFreshClaims";
import useAlerts from "../utils/useAlerts";
import { closeSmoothly } from "../utils/motion";
import { NO_FILTERS } from "../utils/deskFilters";
import ItemOverviewModal from "../components/ItemOverviewModal";
import { useLanguage } from "../components/LanguageContext";
import { ArrowLeftIcon, BellIcon, BoxIcon, PlusCircleIcon, ClipboardCheckIcon, ChatIcon, ShieldCheckIcon } from "../components/Icons";

export default function Guard() {
  const toast = useToast();
  const { lang, t, translateBatch } = useLanguage();
  const navigate = useNavigate();
  const { state: asked } = useLocation();
  const [alerts, setAlerts, unreadAlerts] = useAlerts();
  const [items, setItems] = useState([]);
  const [claims, setClaims] = useState([]);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [activeTab, setActiveTab] = useState(asked?.tab || "desk");
  const [handOverItem, setHandOverItem] = useState(null); // its form covers the open tab
  const [claimsFor, setClaimsFor] = useState(null); // show only this item's claims
  const [claimsTab, setClaimsTab] = useState("waiting");
  const [deskView, setDeskView] = useState("held"); // held | ready
  const [keptPlaces, setKeptPlaces] = useState(null); // places used before; null if the server can't save them yet
  const [detailItem, setDetailItem] = useState(null);
  const [deskFilters, setDeskFilters] = useState(NO_FILTERS);

  useEffect(() => { window.scrollTo(0, 0); }, [activeTab, handOverItem]);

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

  // Quietly: without the loading placeholders or a message, for a list that is already on the screen
  const loadInventory = async (quietly = false) => {
    if (!quietly) setLoading(true);
    try {
      const [data, claimsData] = await Promise.all([
        API.getAllFound(),
        API.getClaims(),
      ]);
      setItems(data.items || []);
      setKeptPlaces(data.kept_places || null);
      setClaims(claimsData.claims || []);
    } catch (error) {
      console.error("Error loading items:", error);
      if (!quietly) toast.failed("Could not load the items", error, () => loadInventory());
    } finally { if (!quietly) setLoading(false); }
  };

  const opened = useRef(false);
  useEffect(() => {
    loadInventory(opened.current); // again on every change of page: others report and collect items meanwhile
    opened.current = true;
  }, [activeTab]);

  const handleDecideClaim = async (claimId, decision) => {
    setBusy(true);
    try {
      await API.decideClaim(claimId, decision);
      toast.success(decision === "approved" && keptPlaces ? "Approved. We sent the student a code to collect it." : `Claim ${decision}`);
      loadInventory();
    } catch (err) {
      toast.failed("Could not save the decision", err, () => handleDecideClaim(claimId, decision));
    } finally {
      setBusy(false);
    }
  };

  const [sendFound, sameItemModal] = useReportFound(setLoading);

  // Returns whether it was saved, so the form keeps what was typed if not
  const handleReportIntake = async (formData, reportFile, reportType = "found") => {
    if (reportType === "found") {
      const form = new FormData();
      form.append("file", reportFile);
      form.append("location", formData.location);
      form.append("contact", formData.contact);
      form.append("description", formData.description);
      form.append("category", formData.category);
      if (formData.hidden_detail) form.append("hidden_detail", formData.hidden_detail);
      if (formData.kept_at) form.append("kept_at", formData.kept_at);
      if (formData.vlm_tags) form.append("vlm_tags", formData.vlm_tags);
      (formData.extraFiles || []).forEach((ef) => form.append("extra_files", ef));
      setLoading(true);
      try {
        const res = await sendFound(form);
        if (res.status === "cancelled") return false;
        if (res.status === "same_item") {
          toast.info("Not added, it is already on the list");
          setActiveTab("desk");
          return true;
        }
        toast.success(
          res.proactive_alerts > 0
            ? "Item added. We told someone who may have lost it."
            : "Item added"
        );
        setActiveTab("desk");
        loadInventory();
        return true;
      } catch (error) {
        toast.failed("Could not add the item", error);
        return false;
      } finally { setLoading(false); }
    } else {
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
        toast.success("Lost report added");
        setActiveTab("desk");
        loadInventory();
        return true;
      } catch (error) {
        toast.failed("Could not add the report", error);
        return false;
      } finally { setLoading(false); }
    }
  };

  const confirmHandOver = async (item, { code = null, name = null, roll = null }) => {
    setBusy(true);
    try {
      await API.updateItemStatus(item.filename, "claimed", roll, name, code);
      toast.success("Item handed over");
      setHandOverItem(null);
      loadInventory();
    } catch (error) {
      toast.failed("Could not hand over the item", error);
    } finally { setBusy(false); }
  };

  const putBack = async (item) => {
    setBusy(true);
    try {
      await API.updateItemStatus(item.filename, "held");
      toast.success("Back at the desk. We told the student.");
      setHandOverItem(null);
      loadInventory();
    } catch (error) {
      toast.failed("Could not put the item back", error, () => putBack(item));
    } finally { setBusy(false); }
  };

  const saveKeptAt = async (item, keptAt) => {
    try {
      await API.setKeptAt(item.filename, keptAt);
      setDetailItem((open) => open && { ...open, kept_at: keptAt });
      loadInventory(true);
      return true;
    } catch (error) {
      toast.failed("Could not save the place", error);
      return false;
    }
  };

  const go = (tab) => { setActiveTab(tab); setHandOverItem(null); setClaimsFor(null); setClaimsTab("waiting"); };
  useEffect(() => {
    // The page asked for is open now; a reload should start on the desk again
    if (asked) navigate("/guard", { replace: true, state: null });
  }, [asked, navigate]);

  const locations = Array.from(new Set(items.map((i) => (i.location || "").trim()).filter(Boolean)));
  const toDecide = claims.filter((c) => isPending(c) && isAnswered(c));
  const waiting = toDecide.length + items.filter((i) => i.status === "disputed").length;
  const showing = handOverItem ? "handover" : activeTab;
  const titles = { desk: t("desk"), add: t("addItem"), claims: t("claims"), given: t("handedOver"), chat: t("chat"), alerts: t("alerts"), handover: t(handOverItem?.status === "ready" ? "giveItem" : "handOver") };

  const links = [
    { id: "desk", label: titles.desk, Icon: BoxIcon },
    { id: "add", label: titles.add, Icon: PlusCircleIcon, inMore: true },
    { id: "claims", label: titles.claims, Icon: ShieldCheckIcon, count: waiting },
    { id: "given", label: titles.given, Icon: ClipboardCheckIcon },
    { id: "chat", label: titles.chat, Icon: ChatIcon },
    { id: "alerts", label: titles.alerts, Icon: BellIcon, count: unreadAlerts, inHeader: true },
  ];

  return (
    <div className={`page staff-page guard-page animate-fade-in ${handOverItem ? "is-handover" : ""}`}>
      <Header title={titles[showing]} alerts={alerts} setAlerts={setAlerts} onOpenAlerts={() => go("alerts")} alertsOpen={showing === "alerts"} />

      <main className="page-content">
        {showing === "handover" && (
          <HandOver key={handOverItem.filename} item={handOverItem} busy={busy} onBack={() => setHandOverItem(null)} onConfirm={confirmHandOver}
            onPutBack={putBack} onSeeAnswers={(item) => { go("claims"); setClaimsTab("decided"); setClaimsFor(item.filename); }} />
        )}
        {showing === "desk" && (
          <Desk
            items={items}
            view={deskView}
            onView={keptPlaces && setDeskView}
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
          <div className="add-item animate-slide-up">
            <PageBanner scene="guard-add" title={t("addItem")} line={t("addItemLine")} />
            <button type="button" className="back-link phone-only" onClick={() => go("desk")}><ArrowLeftIcon size={17} />{t("desk")}</button>
            <ReportForm hideHeader keptPlaces={keptPlaces} onSubmit={handleReportIntake} loading={loading} onCancel={() => go("desk")} />
          </div>
        )}
        {showing === "claims" && (
          <Claims
            items={items}
            claims={claims}
            busy={busy}
            only={claimsFor}
            initialTab={claimsTab}
            onShowAll={() => setClaimsFor(null)}
            onDecide={handleDecideClaim}
            onResolve={setHandOverItem}
            onOpenItem={setDetailItem}
          />
        )}
        {showing === "given" && <HandedOver items={items} locations={locations} onOpen={setDetailItem} />}
        {showing === "alerts" && <StaffAlerts items={items} notifications={alerts} setNotifications={setAlerts} onOpenItem={setDetailItem} onOpenChat={() => go("chat")} onChanged={() => loadInventory(true)} />}
        {sameItemModal}
        {showing === "chat" && <CampusChat portalRole="guard" />}
      </main>

      <Sidebar links={links} active={activeTab} onGo={go} />

      {detailItem && (
        <ItemOverviewModal
          item={detailItem}
          onClose={() => closeSmoothly(".details-overlay", () => setDetailItem(null))}
          role="guard"
          onGuardHandover={setHandOverItem}
          keptPlaces={keptPlaces}
          onKeptAt={saveKeptAt}
        />
      )}
    </div>
  );
}
