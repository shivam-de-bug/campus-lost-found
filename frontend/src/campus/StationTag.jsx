// A metro station, or at the edge of the map the way to it
export default function StationTag({ station, spot }) {
  return (
    <span className={`cm-station${spot?.turn != null ? " is-away" : ""}`} aria-hidden="true"
      style={{ width: station.wide, height: 26, opacity: spot ? 1 : 0, ...(spot && { transform: `translate(${spot.at[0]}px, ${spot.at[1]}px) translate(-50%, -50%)`, "--way": `${spot.turn || 0}rad` }) }}>
      <svg viewBox="0 0 16 16" width="14" height="14"><rect x="2.5" y="1.5" width="11" height="10.5" rx="3" /><path d="M2.5 7.5h11M4.5 15l1.5-3M11.5 15 10 12" /><circle cx="5.3" cy="9.8" r=".5" /><circle cx="10.7" cy="9.8" r=".5" /></svg>
      <span>{station.name}</span>
      <svg viewBox="0 0 12 12" width="11" height="11" className="cm-station-way"><path d="M2 6h8M6.5 2.5 10 6 6.5 9.5" /></svg>
    </span>
  );
}
