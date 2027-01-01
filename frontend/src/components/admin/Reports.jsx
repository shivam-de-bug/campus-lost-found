import { useState } from "react";
import CustomSelect from "../CustomSelect";
import Posters from "./Posters";
import PageBanner from "../PageBanner";
import { DownloadIcon, FileTextIcon } from "../Icons";
import { CATEGORIES } from "../../utils/deskFilters";
import { PERIODS, REPORT_TYPES } from "../../utils/csvReports";
import { formatLocation } from "../../utils/formatLocation";

const labelOf = (options, value) => options.find((o) => o.value === value).label;
const describe = ({ category, location, days }) =>
  [labelOf(PERIODS, days), category !== "All" && category, location !== "All" && formatLocation(location)].filter(Boolean).join(" · ");

export default function Reports({ reports, locations, onCreate, onDownload }) {
  const [form, setForm] = useState({ type: "inventory", category: "All", location: "All", days: "all" });
  const field = (key, label, options) => (
    <div className="report-field">
      <span>{label}</span>
      <CustomSelect value={form[key]} onChange={(value) => setForm({ ...form, [key]: value })} options={options} minWidth={0} />
    </div>
  );

  return (
    <div className="animate-slide-up">
      <PageBanner scene="admin-reports" title="Reports" />
      <section className="card panel report-form">
        <div className="panel-head"><h3>Create a report</h3></div>
        <div>
          {field("type", "Report", REPORT_TYPES)}
          {field("days", "Period", PERIODS)}
          {field("category", "Category", [{ value: "All", label: "All categories" }, ...CATEGORIES])}
          {field("location", "Place", [{ value: "All", label: "All places" }, ...locations.map((l) => ({ value: l, label: formatLocation(l) }))])}
          <button type="button" className="btn-primary" onClick={() => onCreate({ ...form, name: labelOf(REPORT_TYPES, form.type) })}><DownloadIcon size={18} />Create and download</button>
        </div>
      </section>
      <div className="section-line"><h3>Ready to download</h3></div>
      <ul className="card desk-list">
        {reports.map((r) => (
          <li key={r.id} className="desk-row report-row">
            <FileTextIcon size={22} />
            <div className="desk-row-text"><strong>{r.name}</strong><p>{describe(r)}</p></div>
            <button type="button" className="soft-btn" onClick={() => onDownload(r)} aria-label={`Download ${r.name}`}>Download</button>
          </li>
        ))}
      </ul>
      <Posters />
    </div>
  );
}
