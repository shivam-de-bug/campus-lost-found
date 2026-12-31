import { useMemo } from "react";
import CustomSelect from "../CustomSelect";
import { PERIODS } from "../../utils/csvReports";
import { formatDay } from "../../utils/deskTime";

const SHOWN_DATES = 6; // more would run into each other on a phone

const MONTHS_SHOWN = 6; // at least, for "All time"
const today = () => { const d = new Date(); return new Date(d.getFullYear(), d.getMonth(), d.getDate()); };
const plusDays = (date, n) => new Date(date.getFullYear(), date.getMonth(), date.getDate() + n);
const dayName = (date) => date.toLocaleDateString("en-GB", { day: "numeric", month: "short" });
const firstDate = (records) => {
  const first = Math.min(...records.map((r) => r.timestamp || Infinity));
  return Number.isFinite(first) ? new Date(first * 1000) : null;
};

// The dates of each group of bars: days or weeks for a period, calendar months or years for all time.
function datesOf(records, period) {
  if (period !== "all") {
    const days = Number(period);
    const size = days <= 14 ? 1 : 7;
    return Array.from({ length: Math.ceil(days / size) }, (_, i) => {
      const start = plusDays(today(), 1 - days + i * size);
      const end = plusDays(start, size);
      const last = plusDays(end, -1) > today() ? today() : plusDays(end, -1);
      return { start, end, label: dayName(start), dates: size === 1 ? dayName(start) : `${dayName(start)} to ${dayName(last)}` };
    });
  }
  const now = today();
  const first = firstDate(records) || now;
  const months = (now.getFullYear() - first.getFullYear()) * 12 + now.getMonth() - first.getMonth() + 1;
  if (months > 24) {
    return Array.from({ length: now.getFullYear() - first.getFullYear() + 1 }, (_, i) => {
      const year = first.getFullYear() + i;
      return { start: new Date(year, 0, 1), end: new Date(year + 1, 0, 1), label: String(year), dates: String(year) };
    });
  }
  const shown = Math.max(MONTHS_SHOWN, months);
  return Array.from({ length: shown }, (_, i) => {
    const start = new Date(now.getFullYear(), now.getMonth() - shown + 1 + i, 1);
    return {
      start, end: new Date(start.getFullYear(), start.getMonth() + 1, 1),
      label: start.toLocaleDateString("en-GB", { month: "short" }), dates: start.toLocaleDateString("en-GB", { month: "long", year: "numeric" }),
    };
  });
}

const groupByDate = (records, period) => datesOf(records, period).map(({ start, end, ...names }) => {
  const within = (seconds) => seconds * 1000 >= start && seconds * 1000 < end;
  return {
    ...names,
    reported: records.filter((r) => within(r.timestamp || 0)).length,
    returned: records.filter((r) => r.status === "claimed" && within(r.claimed_at || r.timestamp || 0)).length,
  };
});

export default function ActivityChart({ records, period, onPeriod }) {
  const groups = useMemo(() => groupByDate(records, period), [records, period]);
  const total = (kind) => groups.reduce((sum, g) => sum + g[kind], 0);
  const since = period === "all" && firstDate(records);
  const top = Math.max(4, ...groups.map((g) => Math.max(g.reported, g.returned)));
  const scale = Math.ceil(top / 2) * 2;
  const step = Math.ceil(groups.length / SHOWN_DATES);
  const height = (n) => ({ height: `${(n / scale) * 100}%` });

  return (
    <section className="card panel chart-panel">
      <div className="panel-head">
        <h3>Reported and returned</h3>
        <CustomSelect value={period} onChange={onPeriod} options={PERIODS} />
      </div>
      <p className="chart-key"><span><i className="is-reported" />Reported <b>{total("reported")}</b></span><span><i className="is-returned" />Returned <b>{total("returned")}</b></span>{since && <span>Since {formatDay(since / 1000)}</span>}</p>
      <div className="chart">
        {[scale, scale / 2, 0].map((n) => <span key={n} className="chart-line" style={{ bottom: `${(n / scale) * 100}%` }}><b>{n}</b></span>)}
        <ul>
          {groups.map((g, i) => (
            <li key={g.dates} tabIndex={0} aria-label={`${g.dates}: ${g.reported} reported, ${g.returned} returned`}>
              <span className="is-reported" style={height(g.reported)} />
              <span className="is-returned" style={height(g.returned)} />
              {i % step === 0 && <em>{g.label}</em>}
              <div className="chart-tip" aria-hidden="true"><strong>{g.dates}</strong><br />{g.reported} reported<br />{g.returned} returned</div>
            </li>
          ))}
        </ul>
      </div>
    </section>
  );
}
