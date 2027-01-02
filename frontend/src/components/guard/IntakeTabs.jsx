import { LayersIcon } from "../Icons";

// What a guard adds: one found item, one that somebody lost, or several found ones together
export default function IntakeTabs({ value, onChange }) {
  return (
    <div className="tab-switcher mb-5 intake-tabs" style={{ width: "100%", maxWidth: "100%" }}>
      {[["found", <i key="i" className="fas fa-cube" />, "Found item", "Found"], ["lost", <i key="i" className="fas fa-search" />, "Lost item", "Lost"], ["several", <LayersIcon key="i" size={14} />, "Several found items", "Several"]].map(([id, icon, label, short]) => (
        <button key={id} type="button" aria-pressed={value === id} onClick={() => onChange(id)} className={value === id ? "active" : ""}>
          {icon}<span className="desktop-only-block">{label}</span><span className="mobile-only-block">{short}</span>
        </button>
      ))}
    </div>
  );
}
