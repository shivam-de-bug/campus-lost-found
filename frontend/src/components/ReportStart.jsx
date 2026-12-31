import PageBanner from "./PageBanner";
import ReportCard from "./ReportCard";
import ItemRows from "./ItemRows";
import { reportStatus } from "../utils/reportStatus";
import { formatLocation } from "../utils/formatLocation";
import { ArrowRightIcon, BoxIcon, SearchIcon } from "./Icons";

const CHOICES = [
  { mode: "lost", Icon: SearchIcon, title: "Report Lost Item", text: "Can't find something? Let the campus know." },
  { mode: "found", Icon: BoxIcon, title: "Report Found Item", text: "Found something on campus? Report it here." },
];

// The first screen of Report: what happened, and the user's latest reports.
// Laptops get `beside` (items handed in lately) next to the reports, or below the choices if there are none.
export default function ReportStart({ reports, onChoose, onViewAll, beside, ...cardActions }) {
  return (
    <div className="animate-slide-up">
      <PageBanner scene="report" title="Report" />
      <div className="choice-grid">
        {CHOICES.map(({ mode, Icon, title, text }) => (
          <button key={mode} type="button" className="card choice-card" onClick={() => onChoose(mode)}>
            <Icon size={32} />
            <strong>{title}</strong>
            <span>{text}</span>
            <span className="round-arrow"><ArrowRightIcon size={16} /></span>
          </button>
        ))}
      </div>
      {beside && reports.length === 0 && beside(5)}
      {beside && reports.length > 0 && (
        <div className="reports-beside">
          <section>
            <div className="section-line">
              <h3>Your Recent Reports</h3>
              <button type="button" onClick={onViewAll}>View All <ArrowRightIcon size={15} /></button>
            </div>
            <div className="card panel">
              <ItemRows rows={reports.map((item) => ({
                id: item.filename, item, title: item.description || item.category || "Reported item", text: formatLocation(item.location) || "Campus",
                side: reportStatus(item).label, onOpen: () => cardActions.onOpen(item),
              }))} />
            </div>
          </section>
          {beside(3)}
        </div>
      )}
      {!beside && reports.length > 0 && (
        <>
          <div className="section-line">
            <h3>Your Recent Reports</h3>
            <button type="button" onClick={onViewAll}>View All <ArrowRightIcon size={15} /></button>
          </div>
          <div className="report-grid recent">
            {reports.map((item) => <ReportCard key={item.filename} item={item} {...cardActions} />)}
          </div>
        </>
      )}
    </div>
  );
}
