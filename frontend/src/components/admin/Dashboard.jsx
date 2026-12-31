import { useState } from "react";
import ActivityChart from "./ActivityChart";
import ItemStatus from "./ItemStatus";
import DeskRow from "../guard/DeskRow";
import PageBanner from "../PageBanner";
import { CheckCircleIcon, ClockIcon, GavelIcon, ShieldCheckIcon } from "../Icons";
import { isAnswered, isPending } from "../../utils/claimStatus";
import { daysUntilRemoval, formatDay } from "../../utils/deskTime";
import { formatLocation } from "../../utils/formatLocation";

const NAMED = 3;
const count = (n, one, many) => `${n} ${n === 1 ? one : many}`;
const nameOf = (item) => item.description || item.category || "Unnamed item";
const listed = (names) => names.slice(0, NAMED).join(", ") + (names.length > NAMED ? ` and ${names.length - NAMED} more` : "");

// What needs attention first, then the numbers.
export default function Dashboard({ items, records, claims, users, qrTags, loading, period, onPeriod, onClaims, onItems, onOpen }) {
  const [now] = useState(() => Date.now() / 1000);
  const waiting = claims.filter((c) => isPending(c) && isAnswered(c));
  const passed = waiting.filter((c) => c.recommendation === "accept").length;
  const disputes = items.filter((i) => i.status === "disputed");
  const held = items.filter((i) => (i.status || "held") === "held");
  const leaving = held.filter((i) => daysUntilRemoval(i, now) !== null).sort((a, b) => a.timestamp - b.timestamp);
  const returned = records.filter((i) => i.status === "claimed").length;
  const latest = [...items].sort((a, b) => (b.timestamp || 0) - (a.timestamp || 0)).slice(0, 5);

  const inDays = (item) => {
    const left = daysUntilRemoval(item, now);
    return `${nameOf(item)} ${left > 0 ? `in ${count(left, "day", "days")}` : "today"}`;
  };
  const tasks = [
    waiting.length > 0 && {
      Icon: ShieldCheckIcon, title: `${count(waiting.length, "claim", "claims")} waiting for a guard`,
      line: passed ? `${passed} passed the AI check` : "None passed the AI check", action: "View claims", go: () => onClaims("waiting"),
    },
    disputes.length > 0 && {
      Icon: GavelIcon, title: count(disputes.length, "open dispute", "open disputes"),
      line: listed(disputes.map(nameOf)), action: "View disputes", go: () => onClaims("disputes"),
    },
    leaving.length > 0 && {
      Icon: ClockIcon, title: `${count(leaving.length, "item", "items")} about to be removed`,
      line: listed(leaving.map(inDays)), action: "See items", go: () => onItems("leaving"),
    },
  ].filter(Boolean);
  const numbers = [
    [records.length, "items reported"], [held.length, "at the desk"], [returned, "returned"],
    [`${records.length ? Math.round((returned / records.length) * 100) : 0}%`, "recovery"], [users, "users"], [qrTags, "QR tags"],
  ];

  return (
    <div className="animate-slide-up">
      <PageBanner scene="admin-dashboard" title="Dashboard" />
      <section className="card panel tasks">
        <div className="panel-head"><h3>What needs attention</h3></div>
        {tasks.length === 0 ? (
          <p className="panel-empty">{loading ? "Loading…" : <><CheckCircleIcon size={18} /> Nothing right now. All claims and disputes are settled.</>}</p>
        ) : (
          <ul>
            {tasks.map(({ Icon, title, line, action, go }) => (
              <li key={title}>
                <Icon size={21} />
                <p><strong>{title}</strong>{line}</p>
                <button type="button" className="soft-btn" onClick={go}>{action}</button>
              </li>
            ))}
          </ul>
        )}
      </section>

      <dl className="card numbers">
        {numbers.map(([value, label]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
      </dl>

      <div className="panels">
        <ActivityChart records={records} period={period} onPeriod={onPeriod} />
        <section className="card panel">
          <div className="panel-head"><h3>Latest items</h3><button type="button" onClick={() => onItems("all")}>View all</button></div>
          {latest.length === 0 ? <p className="panel-empty">{loading ? "Loading…" : "Nothing reported yet."}</p> : (
            <ul className="latest-items">
              {latest.map((item) => (
                <DeskRow key={item.filename} filename={item.filename} title={nameOf(item)} onOpen={() => onOpen(item)} side={<ItemStatus status={item.status} />}>
                  <p>{[formatLocation(item.location) || "Campus", item.timestamp && formatDay(item.timestamp)].filter(Boolean).join(" · ")}</p>
                </DeskRow>
              ))}
            </ul>
          )}
        </section>
      </div>
    </div>
  );
}
