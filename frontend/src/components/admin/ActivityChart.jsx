import { useMemo } from "react";
import CustomSelect from "../CustomSelect";
import { PERIODS } from "../../utils/csvReports";

const SHOWN_DATES = 5; // more would run into each other on a phone

// One group of bars a day, a week or a month, depending on how long the period is.
function groupByDate(records, period) {
  const today = new Date();
  const dayAt = (offset) => new Date(today.getFullYear(), today.getMonth(), today.getDate() + offset);
  let days = Number(period);
  if (period === "all") {
    const first = Math.min(...records.map((r) => r.timestamp || Infinity));
    days = Number.isFinite(first) ? Math.min(365, Math.max(7, Math.ceil((dayAt(0) / 1000 - first) / 86400) + 1)) : 7;
  }
  const size = days <= 14 ? 1 : days <= 98 ? 7 : 30;
  return Array.from({ length: Math.ceil(days / size) }, (_, i) => {
    const start = dayAt(1 - days + i * size);
    const end = dayAt(1 - days + (i + 1) * size);
    const within = (seconds) => seconds * 1000 >= start && seconds * 1000 < end;
    const day = (date) => date.toLocaleDateString("en-GB", { day: "numeric", month: "short" });
    return {
      label: day(start),
      dates: size === 1 ? day(start) : `${day(start)} to ${day(new Date(Math.min(dayAt(0), dayAt(-days + (i + 1) * size))))}`,
      reported: records.filter((r) => within(r.timestamp || 0)).length,
      returned: records.filter((r) => r.status === "claimed" && within(r.claimed_at || r.timestamp || 0)).length,
    };
  });
}

export default function ActivityChart({ records, period, onPeriod }) {
  const groups = useMemo(() => groupByDate(records, period), [records, period]);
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
      <p className="chart-key"><span><i className="is-reported" />Reported</span><span><i className="is-returned" />Returned</span></p>
      <div className="chart">
        {[scale, scale / 2, 0].map((n) => <span key={n} className="chart-line" style={{ bottom: `${(n / scale) * 100}%` }}><b>{n}</b></span>)}
        <ul>
          {groups.map((g, i) => (
            <li key={g.label} tabIndex={0} aria-label={`${g.dates}: ${g.reported} reported, ${g.returned} returned`}>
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
