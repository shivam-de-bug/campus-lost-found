import API from "../../api/apiClient";
import { fadeInPhoto } from "../../utils/motion";

// One line of a guard list: photo, name and facts. Tapping it opens the details.
export default function DeskRow({ filename, title, onOpen, children, side, ...rest }) {
  return (
    <li className="desk-row" {...rest}>
      <img src={API.getImageUrl(filename || "")} alt="" onLoad={fadeInPhoto} onError={(e) => { e.target.onerror = null; e.target.src = "/placeholder.svg"; }} />
      <div className="desk-row-text">
        <button type="button" onClick={onOpen}>{title}</button>
        {children}
      </div>
      {side && <div className="desk-row-side">{side}</div>}
    </li>
  );
}
