import { useEffect, useState } from "react";
import API from "../api/apiClient";
import { itemName } from "../utils/claimStatus";
import PickupCode from "./PickupCode";
import ConfirmModal from "./ConfirmModal";
import { closeSmoothly } from "../utils/motion";
import { useToast } from "./ToastContext";
import { ArrowRightIcon, BellIcon, CheckCircleIcon, LinkIcon, MessageIcon } from "./Icons";

const FILTERS = [["all", "All"], ["updates", "Updates", BellIcon], ["matches", "Matches", LinkIcon], ["messages", "Messages", MessageIcon]];
const CARD_ICONS = { matches: BellIcon, messages: MessageIcon, updates: CheckCircleIcon };

const isChat = (n) => /^new message|accepted your found tip/i.test(n.title || "");
const kindOf = (n) => {
  if (/match/i.test(n.title || "")) return "matches";
  if (isChat(n) || /found your lost item|qr tag scanned/i.test(n.title || "")) return "messages";
  return "updates";
};

const dayOf = (seconds) => {
  const midnight = new Date().setHours(0, 0, 0, 0);
  const at = seconds * 1000;
  if (at >= midnight) return "Today";
  return at >= new Date(midnight).setDate(new Date(midnight).getDate() - 1) ? "Yesterday" : "Earlier";
};
const timeOf = (seconds) => new Date(seconds * 1000).toLocaleString("en-US",
  dayOf(seconds) === "Today" ? { hour: "2-digit", minute: "2-digit" } : { month: "short", day: "numeric" });

// The alerts themselves. canOpen says whether an alert's item can still be opened. onStillMissing
// and onThank answer the alerts that ask something.
export default function AlertsPanel({ notifications, setNotifications, items = [], canOpen, onOpenItem, onOpenChat, onStillMissing, onThank, children }) {
  const toast = useToast();
  const [filter, setFilter] = useState("all");
  const [tips, setTips] = useState([]);
  const [clearing, setClearing] = useState(false); // asking whether to clear all
  const me = (API.getCurrentUser()?.email || "").trim().toLowerCase();

  const loadTips = () => API.getLostTips().then((d) => setTips(d.tips || [])).catch(() => {});
  useEffect(() => { loadTips(); }, []);
  const pendingTips = tips.filter((t) => t.status === "pending" && (t.owner_email || "").toLowerCase() === me);

  const count = (id) => (id === "all" ? notifications.length : notifications.filter((n) => kindOf(n) === id).length);
  const visible = notifications.filter((n) => filter === "all" || kindOf(n) === filter);
  const unread = notifications.filter((n) => !n.is_read);

  const markRead = (list) => {
    const ids = new Set(list.filter((n) => !n.is_read).map((n) => n.id));
    if (!ids.size) return;
    setNotifications((prev) => prev.map((n) => (ids.has(n.id) ? { ...n, is_read: 1 } : n)));
    ids.forEach((id) => API.markNotificationRead(id).catch(() => {}));
  };

  const dismiss = async (n) => {
    setNotifications((prev) => prev.filter((other) => other.id !== n.id));
    try {
      await API.dismissNotification(n.id);
    } catch (err) {
      setNotifications((prev) => [...prev, n].sort((a, b) => b.created_at - a.created_at || b.id - a.id));
      toast.failed("Could not dismiss the alert", err, () => dismiss(n));
    }
  };

  const clearAll = async () => {
    setClearing(false);
    try {
      await API.clearNotifications(notifications.map((n) => n.id));
      setNotifications([]);
      toast.success("Alerts cleared");
    } catch (err) {
      toast.failed("Could not clear the alerts", err, clearAll);
    }
  };

  const decideTip = async (tip, decision) => {
    try {
      const res = await API.decideLostTip(tip.id, decision);
      toast.success(decision === "accept" ? "Accepted. You can now chat with the finder." : "Tip dismissed");
      loadTips();
      if (decision === "accept" && res.chat_thread_id) onOpenChat?.();
    } catch (err) {
      toast.failed("Could not save your answer", err, () => decideTip(tip, decision));
    }
  };

  return (
    <>
      <div className="pill-row">
        {FILTERS.map(([id, label, Icon]) => (
          <button key={id} type="button" className="pill" aria-pressed={filter === id} onClick={() => setFilter(id)}>
            {Icon && <Icon size={15} />}{label} ({count(id)})
          </button>
        ))}
      </div>

      {pendingTips.map((tip) => (
        <article key={`tip-${tip.id}`} className="card alert-card">
          <span className="icon-tile"><MessageIcon size={22} /></span>
          <div>
            <div className="alert-head"><strong>{tip.handoff_type === "guard_desk" ? "Your item was left at the security desk" : "Someone found your item"}</strong></div>
            <p>{tip.note}</p>
            <p>Your report: {itemName(items, tip.lost_filename)}</p>
            {tip.proof_filename && <img src={API.getImageUrl(tip.proof_filename)} alt="Sent by the finder" />}
            <div className="alert-actions">
              <button type="button" className="soft-btn" onClick={() => decideTip(tip, "accept")}>Accept &amp; Chat <ArrowRightIcon size={15} /></button>
              <button type="button" className="line-btn" onClick={() => decideTip(tip, "dismiss")}>Dismiss</button>
            </div>
          </div>
        </article>
      ))}

      {visible.length === 0 && (
        <div className="alerts-empty">
          <BellIcon size={28} />
          <p>{filter === "all" ? "No alerts yet" : "No alerts in this category yet"}</p>
          {children}
        </div>
      )}

      {["Today", "Yesterday", "Earlier"].map((day) => {
        const group = visible.filter((n) => dayOf(n.created_at || 0) === day);
        if (!group.length) return null;
        return (
          <section key={day} className="alert-group">
            <div className="section-line">
              <h3>{day}</h3>
              {group[0] === visible[0] && (
                <div className="alert-bulk">
                  {unread.length > 0 && <button type="button" onClick={() => markRead(unread)}>Mark all read</button>}
                  <button type="button" onClick={() => setClearing(true)}>Clear all</button>
                </div>
              )}
            </div>
            {group.map((n) => {
              const kind = kindOf(n);
              const CardIcon = CARD_ICONS[kind];
              const item = items.find((i) => i.filename === (n.found_filename || n.lost_filename));
              const pickup = ["Ready to collect", "Reminder: collect your item"].includes(n.title) && item?.pickup;
              const asks = n.title === "Still missing?" && item?.asked_at && onStillMissing;
              return (
                <article key={n.id} className="card alert-card" onClick={() => markRead([n])}>
                  <span className="icon-tile">
                    <CardIcon size={22} />
                    {!n.is_read && <span className="unread-dot" role="img" aria-label="Unread"></span>}
                  </span>
                  <div>
                    <div className="alert-head">
                      <strong>{n.title}</strong>
                      {n.created_at && <time>{timeOf(n.created_at)}</time>}
                    </div>
                    {pickup ? <><p>{n.title === "Ready to collect" ? `Your claim for ${itemName(items, n.found_filename)} was approved.` : `${itemName(items, n.found_filename)} is still waiting for you.`}</p><PickupCode pickup={pickup} onChat={onOpenChat} /></> : <p>{n.message}</p>}
                    <div className="alert-actions">
                      {asks && (
                        <>
                          <button type="button" className="soft-btn" onClick={() => onStillMissing(item, true)}>Yes, still missing</button>
                          <button type="button" className="line-btn" onClick={() => onStillMissing(item, false)}>I found it</button>
                        </>
                      )}
                      {n.title === "Item collected" && item?.can_thank && onThank && (
                        <button type="button" className="soft-btn" onClick={() => onThank(item)}>Thank the finder</button>
                      )}
                      {n.found_filename && canOpen(n) && (
                        <button type="button" className="soft-btn" onClick={() => onOpenItem(n)}>
                          {kind === "matches" ? "View Match" : "View Item"} <ArrowRightIcon size={15} />
                        </button>
                      )}
                      {isChat(n) && onOpenChat && (
                        <button type="button" className="soft-btn" onClick={onOpenChat}>Open Chat <ArrowRightIcon size={15} /></button>
                      )}
                      <button type="button" className="line-btn" onClick={(e) => { e.stopPropagation(); dismiss(n); }}>Dismiss</button>
                    </div>
                  </div>
                </article>
              );
            })}
          </section>
        );
      })}

      {clearing && (
        <ConfirmModal title="Clear all alerts?" message="They are deleted from your list. Your items and reports stay as they are." confirmLabel="Clear all"
          onCancel={() => closeSmoothly(".modal-overlay", () => setClearing(false))} onConfirm={clearAll} />
      )}
    </>
  );
}
