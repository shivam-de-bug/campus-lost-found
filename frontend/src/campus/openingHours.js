import { useEffect, useState } from "react";
import API from "../api/apiClient";

export const DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
const minutesOf = (time) => Number(time.slice(0, 2)) * 60 + Number(time.slice(3));
const clock = (time) => new Date(2000, 0, 1, time.slice(0, 2), time.slice(3)).toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit" });

// What time it is on campus, wherever the device is: India is always 5 h 30 min ahead of UTC
const onCampus = (time) => {
  const there = new Date(time + 330 * 60000);
  return { day: (there.getUTCDay() + 6) % 7, minute: there.getUTCHours() * 60 + there.getUTCMinutes() };
};

export function isOpen({ days, opens, closes }, time = Date.now()) {
  const { day, minute } = onCampus(time), from = minutesOf(opens), to = minutesOf(closes), on = (d) => days.includes(String((d + 7) % 7));
  if (from === to) return on(day);
  if (from < to) return on(day) && minute >= from && minute < to;
  return (on(day) && minute >= from) || (on(day - 1) && minute < to); // past midnight
}

// "Mon to Fri, 9:00 AM to 6:00 PM"
export function hoursText({ days, opens, closes }) {
  const runs = [];
  for (const d of [...days].map(Number)) { if (runs.at(-1)?.at(-1) === d - 1) runs.at(-1).push(d); else runs.push([d]); }
  const when = days.length === 7 ? "Every day" : runs.map((r) => (r.length > 2 ? `${DAYS[r[0]]} to ${DAYS[r.at(-1)]}` : r.map((d) => DAYS[d]).join(", "))).join(", ");
  return `${when}, ${opens === closes ? "all day" : `${clock(opens)} to ${clock(closes)}`}`;
}

// The opening hours that admins have set: [{ place id: hours }, set]. Only for people who are signed in.
export function useDeskHours(signedIn) {
  const [hours, setHours] = useState({});
  const [, tick] = useState(0);
  useEffect(() => {
    if (!signedIn) return undefined;
    let here = true;
    API.getDeskHours().then((all) => { if (here) setHours(all); }).catch(() => { /* then no hours are shown */ });
    const timer = setInterval(() => tick((n) => n + 1), 60000); // "Open now" changes by itself
    return () => { here = false; clearInterval(timer); };
  }, [signedIn]);
  return [hours, setHours];
}
