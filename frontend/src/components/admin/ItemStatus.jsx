import { BoxIcon, CheckCircleIcon, ClockIcon, GavelIcon, SearchIcon } from "../Icons";

const LABELS = {
  held: ["At the Desk", "", BoxIcon], lost: ["Lost", "lost", SearchIcon], claimed: ["Handed Over", "done", CheckCircleIcon],
  disputed: ["Disputed", "alert", GavelIcon], ready: ["Ready to Collect", "done", ClockIcon],
};

export default function ItemStatus({ status, withIcon = false }) {
  const [label, look, Icon] = LABELS[status || "held"] || [status, "", BoxIcon];
  return <span className={`report-status ${look}`}>{withIcon && <Icon size={16} />}{label}</span>;
}
