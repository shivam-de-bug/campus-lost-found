const LABELS = { held: ["At the desk", ""], lost: ["Lost", "lost"], claimed: ["Handed over", "done"], disputed: ["Disputed", "alert"], ready: ["Ready to collect", "done"] };

export default function ItemStatus({ status }) {
  const [label, look] = LABELS[status || "held"] || [status, ""];
  return <span className={`report-status ${look}`}>{label}</span>;
}
