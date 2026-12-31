import AlertsPanel from "./AlertsPanel";
import PageBanner from "./PageBanner";
import useStillMissing from "../utils/useStillMissing";

// Alerts for guards and admins, inside their own pages so the menu stays.
export default function StaffAlerts({ items, notifications, setNotifications, onOpenItem, onOpenChat, onChanged }) {
  const answerStillMissing = useStillMissing(onChanged);
  const itemOf = (n) => items.find((i) => i.filename === n.found_filename);
  return (
    <div className="animate-slide-up">
      <PageBanner scene="alerts" title="Alerts" line="New claims, disputes and messages" />
      <AlertsPanel
        notifications={notifications}
        setNotifications={setNotifications}
        items={items}
        canOpen={(n) => Boolean(itemOf(n))}
        onOpenItem={(n) => onOpenItem(itemOf(n))}
        onOpenChat={onOpenChat}
        onStillMissing={answerStillMissing}
      />
    </div>
  );
}
