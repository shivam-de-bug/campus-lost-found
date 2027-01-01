import { useState } from "react";
import API from "../api/apiClient";

function RowPhoto({ item }) {
  const url = item && API.getSmallPhotoUrl(item.filename);
  const [failed, setFailed] = useState(null);
  return url && url !== failed
    ? <img src={url} loading="lazy" decoding="async" alt="" onError={() => setFailed(url)} />
    : <span className="row-photo"><i className="fas fa-cube"></i></span>;
}

// A short list with small photos, used beside the main part of a laptop page.
// `rows` is [{ id, item, title, text, side, onOpen }]; `current` is the id of the one that is open.
export default function ItemRows({ rows, current }) {
  return (
    <ul className="item-rows">
      {rows.map(({ id, item, title, text, side, onOpen }) => (
        <li key={id}>
          <button type="button" aria-current={id === current || undefined} onClick={onOpen}>
            <RowPhoto item={item} />
            <span><strong>{title}</strong><span>{text}</span></span>
            {side && <time>{side}</time>}
          </button>
        </li>
      ))}
    </ul>
  );
}
