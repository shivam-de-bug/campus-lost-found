import API from "../../api/apiClient";
import { fadeInPhoto } from "../../utils/motion";
import { CheckIcon } from "../Icons";

// One line of a guard list: photo, name and facts. Tapping it opens the details, or chooses it
// where several can be chosen (`picked` is true or false then).
export default function DeskRow({ filename, title, onOpen, children, badge, side, picked, ...rest }) {
  return (
    <li className={`desk-row ${picked ? "is-picked" : ""}`} {...rest}>
      {picked !== undefined && <span className="pick-box" aria-hidden="true">{picked && <CheckIcon size={15} />}</span>}
      <img src={API.getImageUrl(filename || "")} alt="" onLoad={fadeInPhoto} onError={(e) => { e.target.onerror = null; e.target.src = "/placeholder.svg"; }} />
      <div className="desk-row-text">
        {onOpen ? <button type="button" aria-pressed={picked} onClick={onOpen}>{title}</button> : <strong>{title}</strong>}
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
