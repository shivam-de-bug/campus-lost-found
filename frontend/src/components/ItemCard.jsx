import { useState } from "react";
import API from "../api/apiClient";
import { formatLocation } from "../utils/formatLocation";
import { fadeInPhoto } from "../utils/motion";
import { BookmarkIcon } from "./Icons";

const CATEGORY_ICONS = {
  Electronics: "fa-laptop",
  Bottles: "fa-bottle-water",
  "ID Cards": "fa-id-card",
  Bags: "fa-briefcase",
  Books: "fa-book",
  Accessories: "fa-glasses",
  Others: "fa-cube",
};

const badgeFor = ({ status, pickup }) => {
  if (status === "ready") return [pickup ? "Ready" : "Reserved", "done"];
  if (status === "claimed") return ["Handed over", "done"];
  if (status === "lost") return ["Lost", "lost"];
  return ["Found", "found"];
};

// A lost or found item. Tapping it opens the details; its buttons (children) sit at the bottom.
export default function ItemCard({ item, onOpen, saved, onToggleSaved, blurPreview = false, children }) {
  const photoUrl = item.image_url || API.getPhotoUrl(item.filename);
  const [failedUrl, setFailedUrl] = useState(null);
  const imageUrl = photoUrl && photoUrl !== failedUrl ? photoUrl : null;
  const addBlur = blurPreview && !API.isBlurredCopy(imageUrl);
  const [badge, tone] = badgeFor(item);
  const name = item.description || item.category || "Unnamed item";

  return (
    <article className="card item-card">
      <div className="item-photo">
        {imageUrl
          ? <img src={imageUrl} alt="" className={addBlur ? "is-blurred" : undefined} onLoad={fadeInPhoto} onError={() => setFailedUrl(imageUrl)} />
          : <i className={`fas ${CATEGORY_ICONS[item.category] || "fa-cube"}`}></i>}
        <span className={`item-badge ${tone}`}>{badge}</span>
        {blurPreview && imageUrl && (
          <span className="item-protected" title="Protected preview: the photo stays blurred"><i className="fas fa-eye-slash"></i></span>
        )}
      </div>
      {onToggleSaved && (
        <button
          type="button"
          className="item-save"
          aria-pressed={saved}
          aria-label={saved ? `Remove ${name} from saved` : `Save ${name}`}
          onClick={() => onToggleSaved(item.filename)}
        >
          <BookmarkIcon filled={saved} size={17} />
        </button>
      )}
      <h3><button type="button" className="item-open" onClick={() => onOpen(item)}><span>{name}</span></button></h3>
      <p><b>Location:</b><span>{formatLocation(item.location) || "Campus"}</span></p>
      <p>
        <b>Date:</b>
        <span>{item.timestamp ? new Date(item.timestamp * 1000).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" }) : "Recently"}</span>
      </p>
      {children && <div className="item-extra">{children}</div>}
    </article>
  );
}
