import { useEffect, useState } from "react";
import API from "../api/apiClient";

const REFRESH_MS = 30000;

// The signed-in person's alerts, kept up to date: [alerts, setAlerts, how many are unread].
export default function useAlerts() {
  const [alerts, setAlerts] = useState([]);
  useEffect(() => {
    const load = () => API.getNotifications().then((d) => setAlerts(d.notifications || [])).catch(() => {});
    load();
    const timer = setInterval(load, REFRESH_MS);
    return () => clearInterval(timer);
  }, []);
  return [alerts, setAlerts, alerts.filter((n) => !n.is_read).length];
}
