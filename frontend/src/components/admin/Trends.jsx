import { useNavigate } from "react-router-dom";
import ActivityChart from "./ActivityChart";
import BarList from "./BarList";
import PageBanner from "../PageBanner";
import WaitingLongest from "../WaitingLongest";
import { DownloadIcon } from "../Icons";
import { formatLocation } from "../../utils/formatLocation";
import { placeLabel } from "../../utils/places";

const PLACES = 5;

const countBy = (items, nameOf) => {
  const counts = new Map();
  items.forEach((i) => { const name = nameOf(i); if (name) counts.set(name, (counts.get(name) || 0) + 1); });
  return [...counts].map(([name, count]) => ({ name, count })).sort((a, b) => b.count - a.count);
};

export default function Trends({ items, records, period, onPeriod, onOpen, onExport }) {
  const navigate = useNavigate();
  return (
    <div className="animate-slide-up">
      <PageBanner scene="admin-trends" title="Trends" action={<button type="button" className="line-btn" onClick={onExport}><DownloadIcon size={17} />Export CSV</button>} />
      <div className="panels is-even">
        <ActivityChart records={records} period={period} onPeriod={onPeriod} />
        <BarList title="What gets reported" rows={countBy(items, (i) => (i.category || "Others").trim())} total={items.length} empty="No items yet." />
        <BarList title="Where it happens most" rows={countBy(items, (i) => formatLocation(placeLabel(i))).slice(0, PLACES)} total={items.length} empty="No places yet."
          action={<button type="button" onClick={() => navigate("/campus-map?show=hotspots")}>View on map</button>} />
        <WaitingLongest items={items} onOpen={onOpen} />
      </div>
    </div>
  );
}
