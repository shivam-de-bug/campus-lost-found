import { useState } from "react";
import ActivityChart from "./ActivityChart";
import ItemStatus from "./ItemStatus";
import { stateOf } from "../../utils/handIn";
import Numbers from "./Numbers";
import API from "../../api/apiClient";
import DeskRow from "../guard/DeskRow";
import PageBanner from "../PageBanner";
import { ArrowRightIcon, BoxIcon, CheckCircleIcon, ClockIcon, GavelIcon, PinIcon, ShieldCheckIcon } from "../Icons";
import { isAnswered, isPending } from "../../utils/claimStatus";
import { daysUntilRemoval, formatDay } from "../../utils/deskTime";
import { formatLocation } from "../../utils/formatLocation";
import { fadeInPhoto } from "../../utils/motion";

const NAMED = 3; // items shown for each task
const count = (n, one, many) => `${n} ${n === 1 ? one : many}`;
const nameOf = (item) => item.description || item.category || "Unnamed item";

// What needs attention first, then the numbers.
export default function Dashboard({ items, records, claims, users, qrTags, loading, period, onPeriod, onClaims, onItems, onOpen }) {
  const [now] = useState(() => Date.now() / 1000);
  const waiting = claims.filter((c) => isPending(c) && isAnswered(c));
  const passed = waiting.filter((c) => c.recommendation === "accept").length;
  const disputes = items.filter((i) => i.status === "disputed");
  const held = items.filter((i) => stateOf(i) === "held");
  const leaving = items.filter((i) => (i.status || "held") === "held" && daysUntilRemoval(i, now) !== null).sort((a, b) => a.timestamp - b.timestamp);
  const returned = records.filter((i) => i.status === "claimed").length;
  const latest = [...items].sort((a, b) => (b.timestamp || 0) - (a.timestamp || 0)).slice(0, 5);

  const itemOf = (filename) => items.find((i) => i.filename === filename);
  const timeLeft = (item) => {
    const left = daysUntilRemoval(item, now);
    return left > 0 ? `${count(left, "day", "days")} left` : "Last day";
  };
  // `photos` are the items it is about: [item, a few words under its name]
  const tasks = [
    waiting.length > 0 && {
      Icon: ShieldCheckIcon, look: "is-claims", title: `${count(waiting.length, "claim", "claims")} waiting for a guard`,
      line: passed ? `${passed} passed the AI check` : "None passed the AI check", action: "View claims", go: () => onClaims("waiting"),
      photos: [...new Set(waiting.map((c) => c.item_filename))].map((filename) => {
        const people = waiting.filter((c) => c.item_filename === filename);
        return [itemOf(filename), people.length > 1 ? `${people.length} claims` : people[0].claimant_name];
      }),
    },
    disputes.length > 0 && {
      Icon: GavelIcon, look: "is-dispute", title: count(disputes.length, "open dispute", "open disputes"),
      line: "Someone else says it is theirs", action: "View disputes", go: () => onClaims("disputes"),
      photos: disputes.map((i) => [i, formatLocation(i.location)]),
    },
    leaving.length > 0 && {
      Icon: ClockIcon, look: "is-leaving", title: `${count(leaving.length, "item", "items")} about to be removed`,
      line: "Nobody has claimed them", action: "See items", go: () => onItems("leaving"),
      photos: leaving.map((i) => [i, timeLeft(i)]),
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
            {tasks.map(({ Icon, look, title, line, action, go, photos }) => (
              <li key={title} className={look}>
                <span className="task-icon"><Icon size={20} /></span>
                <p><strong>{title}</strong>{line}</p>
                <button type="button" className="soft-btn" onClick={go}>{action}</button>
                <div className="task-photos">
                  {photos.filter(([item]) => item).slice(0, NAMED).map(([item, note], i) => (
                    <button key={`${item.filename}-${i}`} type="button" onClick={() => onOpen(item)}>
                      <img src={API.getImageUrl(item.filename)} alt="" onLoad={fadeInPhoto} onError={(e) => { e.target.onerror = null; e.target.src = "/placeholder.svg"; }} />
                      <span><b>{nameOf(item)}</b>{note}</span>
                    </button>
                  ))}
                </div>
              </li>
            ))}
          </ul>
        )}
      </section>

      <Numbers numbers={numbers} />

      <div className="panels">
        <ActivityChart records={records} period={period} onPeriod={onPeriod} />
        <section className="card panel latest">
          <div className="panel-head"><h3><BoxIcon size={22} />Latest Items</h3><button type="button" onClick={() => onItems("all")}>View All<ArrowRightIcon size={15} /></button></div>
          {latest.length === 0 ? <p className="panel-empty">{loading ? "Loading…" : "Nothing reported yet."}</p> : (
            <ul className="latest-items">
              {latest.map((item) => (
                <DeskRow key={item.filename} filename={item.filename} title={nameOf(item)} onOpen={() => onOpen(item)} side={<ItemStatus withIcon status={stateOf(item)} />}>
                  <p><PinIcon size={14} /><span>{formatLocation(item.location) || "Campus"}</span>{item.timestamp && <time>{formatDay(item.timestamp)}</time>}</p>
                </DeskRow>
              ))}
            </ul>
          )}
        </section>
      </div>
    </div>
  );
}
