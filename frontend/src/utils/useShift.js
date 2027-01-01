import { useEffect, useState } from "react";

const AWAY = 30 * 60; // seconds without the page on screen, after which it counts as a new visit
const seconds = () => Math.floor(Date.now() / 1000);

// { since: when the last visit ended, seen: when the page was last on screen }
const read = (key) => {
  try { return JSON.parse(localStorage.getItem(key)) || null; } catch { return null; }
};
const write = (key, shift) => {
  try { localStorage.setItem(key, JSON.stringify(shift)); } catch { /* then it starts anew next time */ }
};
const visit = (key) => {
  const now = seconds();
  const last = read(key);
  const since = !last ? now : now - last.seen > AWAY ? last.seen : last.since;
  write(key, { since, seen: now });
  return since;
};

// When this person's visit before this one ended, and a way to start counting from now.
export default function useShift(email) {
  const key = `lastVisit:${email}`;
  const [since, setSince] = useState(() => visit(key));
  useEffect(() => {
    const look = () => { if (!document.hidden) setSince(visit(key)); };
    const timer = setInterval(look, 60000);
    document.addEventListener("visibilitychange", look);
    return () => { clearInterval(timer); document.removeEventListener("visibilitychange", look); };
  }, [key]);
  const startNow = () => { const now = seconds(); write(key, { since: now, seen: now }); setSince(now); };
  return [since, startNow];
}
