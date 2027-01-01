import API from "../../api/apiClient";
import { fadeInPhoto } from "../../utils/motion";

// One line of a guard list: photo, name and facts. Tapping it opens the details.
export default function DeskRow({ filename, title, onOpen, children, badge, side, ...rest }) {
  return (
    <li className="desk-row" {...rest}>
      <img src={API.getImageUrl(filename || "")} alt="" onLoad={fadeInPhoto} onError={(e) => { e.target.onerror = null; e.target.src = "/placeholder.svg"; }} />
      <div className="desk-row-text">
        <button type="button" onClick={onOpen}>{title}</button>
        {badge}
        {children}
      </div>
      {side && <div className="desk-row-side">{side}</div>}
    </li>
  );
}

export function DeskRowsLoading({ className = "card desk-list" }) {
  return (
    <div className={className} aria-hidden="true">
      {[1, 2, 3, 4, 5].map((i) => <div key={i} className="desk-row"><span className="skeleton desk-photo"></span><div className="desk-row-text"><span className="skeleton skeleton-text"></span><span className="skeleton skeleton-text-sm"></span></div></div>)}
    </div>
  );
}
