import { aiVerdict } from "./claimStatus";
import { notHandedIn } from "./handIn";

const REPORTS = {
  inventory: "Inventory report",
  recovery: "Handover report",
  claims: "Claims and disputes",
  lost: "Lost items report",
};
export const REPORT_TYPES = Object.entries(REPORTS).map(([value, label]) => ({ value, label }));
export const PERIODS = [
  { value: "7", label: "Last 7 days" },
  { value: "30", label: "Last 30 days" },
  { value: "90", label: "Last 90 days" },
  { value: "all", label: "All time" },
];

const dateTime = (seconds) => (seconds ? new Date(seconds * 1000).toLocaleString() : "");

const itemRows = (items) => [
  ["Filename", "Description", "Category", "Location", "Status", "Reported By", "Contact", "Date"],
  ...items.map((i) => [i.filename, i.description, i.category || "Others", i.location, notHandedIn(i) ? "not handed in" : i.status || "held", i.reported_by || "anonymous", i.contact, dateTime(i.timestamp)]),
];

// Rows of a report, headings first. `records` also has items that live on only as text.
// `filters` is { category, location, days }, where "All" and "all" mean no limit.
export function reportRows(type, { category, location, days }, records, claims, now = Date.now() / 1000) {
  const since = days === "all" ? 0 : now - Number(days) * 86400;
  const itemOk = (i) =>
    (category === "All" || (i.category || "Others") === category) &&
    (location === "All" || (i.location || "").trim().toLowerCase() === location.toLowerCase());
  const matching = records.filter(itemOk);
  const reported = matching.filter((i) => (i.timestamp || 0) >= since);

  if (type === "recovery") {
    return [
      ["Filename", "Description", "Category", "Location", "Status", "Claimed By", "Claimant Name", "Handed Over By", "Handed Over At", "Logged Date"],
      ...matching
        .filter((i) => (i.status === "claimed" || i.status === "resolved") && (i.claimed_at || i.timestamp || 0) >= since)
        .map((i) => [i.filename, i.description, i.category || "Others", i.location, i.status, i.claimed_by, i.claimed_by_name, i.handed_over_by, dateTime(i.claimed_at), dateTime(i.timestamp)]),
    ];
  }
  if (type === "claims") {
    const byFile = new Map(records.map((i) => [i.filename, i]));
    const anyItem = category === "All" && location === "All";
    return [
      ["Record Type", "Item Filename", "Description", "Person Name", "Email", "AI Verdict", "Status / Decision", "Details / Location", "Date"],
      ...reported
        .filter((i) => i.status === "disputed")
        .map((i) => ["Dispute", i.filename, i.description, i.claimed_by_name, i.reported_by, "N/A", "DISPUTED", `${i.category || "Others"} · ${i.location || ""}`, dateTime(i.timestamp)]),
      ...claims
        .filter((c) => (c.created_at || 0) >= since && (anyItem || (byFile.has(c.item_filename) && itemOk(byFile.get(c.item_filename)))))
        .map((c) => ["Claim", c.item_filename, byFile.get(c.item_filename)?.description, c.claimant_name, c.claimant_email, aiVerdict(c).label.replace("AI: ", ""), String(c.admin_decision || "pending").toUpperCase(), c.reasoning, dateTime(c.created_at)]),
    ];
  }
  return itemRows(type === "lost" ? reported.filter((i) => i.status === "lost") : reported);
}

export function downloadCsv(name, rows) {
  const csv = rows.map((r) => r.map((v) => `"${String(v ?? "").replace(/"/g, '""')}"`).join(",")).join("\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8;" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = `${name.toLowerCase().replace(/[^a-z0-9]+/g, "_")}.csv`;
  a.click();
  URL.revokeObjectURL(url);
}
