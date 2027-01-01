import { useEffect, useState, useSyncExternalStore } from "react";

const watch = (tell) => {
  window.addEventListener("online", tell);
  window.addEventListener("offline", tell);
  return () => {
    window.removeEventListener("online", tell);
    window.removeEventListener("offline", tell);
  };
};

// Says that there is no connection, and shortly that it is back
export default function OfflineBar() {
  const online = useSyncExternalStore(watch, () => navigator.onLine);
  const [wasOffline, setWasOffline] = useState(false);
  if (!online && !wasOffline) setWasOffline(true);

  useEffect(() => {
    if (!online || !wasOffline) return undefined;
    const timer = setTimeout(() => setWasOffline(false), 2500);
    return () => clearTimeout(timer);
  }, [online, wasOffline]);

  return (
    <div className="offline-spot" role="status">
      {wasOffline && (
        <p className={online ? "is-back" : undefined}>
          <i className={`fas ${online ? "fa-wifi" : "fa-triangle-exclamation"}`} aria-hidden="true"></i>
          {online ? "You're back online" : "You're offline. New things won't load or send."}
        </p>
      )}
    </div>
  );
}
