import { CollapseLeftIcon, ExpandRightIcon } from "./Icons";

// Narrows the laptop side menu to its icons, and widens it again
export default function CollapseButton({ collapsed, onClick, label = collapsed ? "Expand sidebar" : "Collapse sidebar" }) {
  return (
    <button type="button" className="collapse-btn" onClick={onClick} title={label} aria-label={label} aria-expanded={!collapsed}>
      {collapsed ? <ExpandRightIcon /> : <CollapseLeftIcon />}
    </button>
  );
}
