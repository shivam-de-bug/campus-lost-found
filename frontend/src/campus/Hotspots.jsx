import { CloseButton } from "./Icon";
import { placeById } from "./places";

const PERIODS = [[7, "Week"], [30, "Month"], [180, "6 months"]];

export default function HotspotInfo({ hot, onOpen, onClose }) {
  const rows = [...(hot.places || [])];
  return (
    <section className="cm-info" aria-label="Hotspots">
      <div className="cm-info-top">
        <div><h2>Hotspots</h2><p>Where things are reported lost and found</p></div>
        <CloseButton onClick={onClose} />
      </div>
      <div className="cm-chips" role="group" aria-label="Time">{PERIODS.map(([days, label]) => <button key={days} type="button" aria-pressed={hot.days === days} onClick={() => hot.setDays(days)}>{label}</button>)}</div>
      <p className="cm-heat" aria-hidden="true">Fewer<i />More</p>
      {hot.loading ? <p role="status">Loading</p> : rows.length ? (
        <ol className="cm-ranks">
          {rows.map(([id, n]) => (
            <li key={id}><button type="button" onClick={() => onOpen(id)}>
              <span>{placeById.get(id).name}<small>{n.lost} lost, {n.found} found</small></span><b>{n.all}</b><i style={{ width: `${(n.all / hot.most) * 100}%` }} />
            </button></li>
          ))}
        </ol>
      ) : <p>Nothing was reported in this time.</p>}
    </section>
  );
}
