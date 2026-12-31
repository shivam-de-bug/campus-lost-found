import { useEffect, useRef } from "react";
import API from "../api/apiClient";

// Keeps a staff page's claims up to date while it is open, because answers can arrive at any
// time from the website or the Telegram bot. Calls onChange only when something is new.
export default function useFreshClaims(onChange, everyMs = 20000) {
  const latest = useRef(onChange);
  const seen = useRef("");
  useEffect(() => { latest.current = onChange; });

  useEffect(() => {
    let stopped = false;
    const refresh = async () => {
      if (document.hidden) return;
      try {
        const claims = (await API.getClaims()).claims || [];
        const now = JSON.stringify(claims);
        if (stopped || now === seen.current) return;
        seen.current = now;
        latest.current(claims);
      } catch { /* the next try may work */ }
    };
    const timer = setInterval(refresh, everyMs);
    document.addEventListener("visibilitychange", refresh);
    return () => {
      stopped = true;
      clearInterval(timer);
      document.removeEventListener("visibilitychange", refresh);
    };
  }, [everyMs]);
}
