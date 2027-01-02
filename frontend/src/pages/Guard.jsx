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
import BatchIntake from "../components/guard/BatchIntake";
import CampusChat from "../components/CampusChat";
import Desk from "../components/guard/Desk";
import Claims from "../components/guard/Claims";
import HandOver from "../components/guard/HandOver";
import HandedOver from "../components/guard/HandedOver";
import ShiftSummary from "../components/guard/ShiftSummary";
import ConfirmModal from "../components/ConfirmModal";
import { isAnswered, isPending } from "../utils/claimStatus";
import useShift from "../utils/useShift";
import useFreshClaims from "../utils/useFreshClaims";
import useAlerts from "../utils/useAlerts";
import { useBackCloses, useBackSteps } from "../utils/back";
import { readPickup } from "../utils/pickupQr";
import { closeSmoothly } from "../utils/motion";
import { NO_FILTERS } from "../utils/deskFilters";
import StaffItemDetails from "../components/StaffItemDetails";
import { useLanguage } from "../components/LanguageContext";
import { stateOf } from "../utils/handIn";
import useWide from "../utils/useWide";
import { countWaiting, guardLinks } from "../utils/staffLinks";
import { placeLabels } from "../utils/places";

const NO_BATCH = { rows: [], location: "Main Gate", spot: "", contact: "111111111", kept_at: "", agreed: false };

export default function Guard() {
  const toast = useToast();
  const { lang, t, translateBatch } = useLanguage();
  const navigate = useNavigate();
  const { state: asked } = useLocation();
  const [alerts, setAlerts, unreadAlerts] = useAlerts();
  const [collapsed, setCollapsed] = useState(false); // the laptop side menu
  const [items, setItems] = useState([]);
  const [claims, setClaims] = useState([]);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const phone = !useWide();
  const [activeTab, setActiveTab] = useState(asked?.tab || "desk");
  const [handOverItem, setHandOverItem] = useState(null); // its form covers the open tab
  const [claimsFor, setClaimsFor] = useState(null); // show only this item's claims
  const [claimsTab, setClaimsTab] = useState("waiting");
  const [deskView, setDeskView] = useState("held"); // held | fresh | ready | saved
  const me = API.getCurrentUser()?.email;
  const [lastVisit, startVisitNow] = useShift(me);
  const [undoing, setUndoing] = useState(null); // the item whose handover may be taken back
  const [keptPlaces, setKeptPlaces] = useState(null); // places used before; null if the server can't save them yet
  const [detailItem, setDetailItem] = useState(null);
  const itemToOpen = useRef(asked?.item); // from a shared link
  const [scan, setScan] = useState({ code: "", times: 0 }); // for the item that is being handed over
  const [adding, setAdding] = useState("found"); // found | lost | several
  const [batch, setBatch] = useState(NO_BATCH); // several found items, until they are added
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
      if (itemToOpen.current) {
        const item = (data.items || []).find((i) => i.filename === itemToOpen.current);
        itemToOpen.current = null;
        if (item) setDetailItem(item);
        else toast.info("That item is no longer on the site");
      }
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
      toast.success(decision === "approved" && keptPlaces ? items.find((i) => i.filename === claims.find((c) => c.id === claimId)?.item_filename)?.not_received
        ? "Approved. We asked the finder to hand the item in first." : "Approved. We sent the student a code to collect it." : `Claim ${decision}`);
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
      if (formData.spot) form.append("spot", formData.spot);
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
      if (formData.spot) form.append("spot", formData.spot);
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
      const { can_undo } = await API.updateItemStatus(item.filename, "claimed", roll, name, code);
      if (can_undo) toast.undoable("Item handed over", () => setUndoing(item));
      else toast.success("Item handed over");
      setHandOverItem(null);
      loadInventory();
    } catch (error) {
      toast.failed("Could not hand over the item", error);
    } finally { setBusy(false); }
  };

  // A student's QR code opens the item they collect, with their code filled in
  const openScanned = async (texts) => {
    const scanned = texts.map(readPickup).find(Boolean);
    if (!scanned) return t("scanOther");
    const isIt = (i) => i.filename === scanned.filename && i.status === "ready";
    let item = items.find(isIt);
    if (!item) { // approved after this page was loaded, or handed over already
      const data = await API.getAllFound().catch(() => ({}));
      item = (data.items || []).find(isIt);
      if (!item) return t("scanNotReady");
      setItems(data.items);
    }
    setScan((last) => ({ code: scanned.code, times: last.times + 1 }));
    setHandOverItem(item);
    return true;
  };
  const startHandOver = (item) => { setScan({ code: "", times: 0 }); setHandOverItem(item); };

  const putBack = async (item) => {
    setBusy(true);
    try {
      await API.updateItemStatus(item.filename, "held");
      toast.success(item.not_received ? "Approval cancelled. We told the student." : "Back at the desk. We told the student.");
      setHandOverItem(null);
      loadInventory();
    } catch (error) {
      toast.failed("Could not put the item back", error, () => putBack(item));
    } finally { setBusy(false); }
  };

  const undoHandover = async (item) => {
    setUndoing(null);
    try {
      await API.undoHandover(item.filename);
      toast.success("Taken back. The item is at the desk again.");
      loadInventory(true);
    } catch (error) {
      toast.failed("Could not undo the handover", error, () => undoHandover(item));
    }
  };

  const receive = async (item) => {
    try {
      await API.receiveItem(item.filename);
      toast.success(item.status === "ready" ? "Received. We told the owner to collect it." : "Received. The item is at the desk now.");
      setDetailItem((open) => open && { ...open, not_received: 0 });
    } catch (error) {
      toast.failed("Could not mark it as received", error, () => receive(item));
    }
    loadInventory(true);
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

  const showEdited = (item, changes) => {
    setDetailItem((open) => open && { ...open, ...changes });
    loadInventory(true);
  };

  const go = (tab) => { setActiveTab(tab); setHandOverItem(null); setClaimsFor(null); setClaimsTab("waiting"); };
  useBackSteps(activeTab, go, true);
  useBackCloses(() => setHandOverItem(null), Boolean(handOverItem));
  useEffect(() => {
    // The page asked for is open now; a reload should start on the desk again
    if (asked) navigate("/guard", { replace: true, state: null });
  }, [asked, navigate]);

  const locations = placeLabels(items);
  const toDecide = claims.filter((c) => isPending(c) && isAnswered(c));
  // Since the last visit, and not by this guard
  const isNew = (i) => ["held", "ready"].includes(i.status || "held") && i.timestamp > lastVisit && i.reported_by !== me;
  const newReady = items.filter((i) => stateOf(i) === "ready" && i.ready_at > lastVisit && claims.find((c) => c.id === i.ready_claim_id)?.decided_by !== me);
  const showing = handOverItem ? "handover" : activeTab;
  const titles = { desk: t("desk"), add: t("addItem"), claims: t("claims"), given: t("handedOver"), chat: t("chat"), alerts: t("alerts"), handover: t(handOverItem?.status === "ready" ? "giveItem" : "handOver") };

  const links = guardLinks(t, countWaiting(claims, items), unreadAlerts);

  return (
    <div className={`page staff-page guard-page animate-fade-in ${handOverItem ? "is-handover" : ""} ${collapsed ? "sidebar-collapsed" : ""}`}>
      <Header title={titles[showing]} alerts={alerts} setAlerts={setAlerts} onOpenAlerts={() => go("alerts")} alertsOpen={showing === "alerts"} />

      <main className="page-content">
        {showing === "handover" && (
          <HandOver key={`${handOverItem.filename} ${scan.times}`} item={handOverItem} scannedCode={scan.code} onScan={openScanned} claims={claims.filter((c) => c.item_filename === handOverItem.filename)} busy={busy} onBack={() => setHandOverItem(null)} onConfirm={confirmHandOver}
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
            onReceived={receive}
            onHandOver={startHandOver}
            onScan={openScanned}
            onReview={(item) => { go("claims"); setClaimsFor(item.filename); }}
            isNew={isNew}
            summary={keptPlaces && (
              <ShiftSummary since={lastVisit} came={items.filter(isNew).length} ready={newReady.length} claims={toDecide.filter((c) => c.updated_at > lastVisit).length}
                onCame={() => setDeskView("fresh")} onReady={() => setDeskView("ready")} onClaims={() => go("claims")} onClose={() => { startVisitNow(); if (deskView === "fresh") setDeskView("held"); }} />
            )}
          />
        )}
        {showing === "add" && (
          <div className="add-item animate-slide-up">
            <PageBanner scene="guard-add" title={t("addItem")} line={t("addItemLine")} onBack={phone && (() => go("desk"))} backLabel={t("back")} />
            {adding === "several" ? (
              <BatchIntake batch={batch} setBatch={setBatch} keptPlaces={keptPlaces} items={items} onTab={setAdding} onAdded={() => loadInventory(true)} onDone={() => { setBatch(NO_BATCH); go("desk"); }} />
            ) : (
              <ReportForm hideHeader initialType={adding} onSeveral={() => setAdding("several")} keptPlaces={keptPlaces} onSubmit={handleReportIntake} loading={loading} onCancel={() => go("desk")} />
            )}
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
            onResolve={startHandOver}
            onOpenItem={setDetailItem}
          />
        )}
        {showing === "given" && <HandedOver items={items} locations={locations} onOpen={setDetailItem} onUndo={setUndoing} />}
        {showing === "alerts" && <StaffAlerts items={items} notifications={alerts} setNotifications={setAlerts} onOpenItem={setDetailItem} onOpenChat={() => go("chat")} onChanged={() => loadInventory(true)} />}
        {sameItemModal}
        {showing === "chat" && <CampusChat portalRole="guard" />}
      </main>

      <Sidebar links={links} active={activeTab} onGo={go} collapsed={collapsed} onCollapse={() => setCollapsed((c) => !c)} />

      {detailItem && (
        <StaffItemDetails
          item={detailItem}
          onClose={() => closeSmoothly(".details-overlay", () => setDetailItem(null))}
          onReceived={receive}
          onHandOver={startHandOver}
          onUndo={setUndoing}
          onEdited={showEdited}
          keptPlaces={keptPlaces}
          onKeptAt={saveKeptAt}
        />
      )}
      {undoing && (
        <ConfirmModal title={t("undoTitle")} message={t("undoText")} confirmLabel={t("undoYes")}
          onCancel={() => closeSmoothly(".modal-overlay", () => setUndoing(null))} onConfirm={() => undoHandover(undoing)} />
      )}
    </div>
  );
}
