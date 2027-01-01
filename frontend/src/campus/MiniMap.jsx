import { Land } from "./CampusMap2D";
import { placeById, spotToMetres } from "./places";
import "./campus-map.css";

// A still picture of the campus around one place, or the exact spot if it is known, in the middle of whatever space it gets
export default function MiniMap({ id, spot }) {
  const { at, box, name } = placeById.get(id), [x, y] = spotToMetres(spot) || at;
  const wide = Math.max(210, (box.right - box.left) * 1.7), high = Math.max(80, (box.top - box.bottom) * 1.25);
  return (
    <span className="cm cm-mini">
      <svg viewBox={`${x - wide / 2} ${-y - high / 2} ${wide} ${high}`} preserveAspectRatio="xMidYMid slice" aria-hidden="true"><Land selectedId={id} /></svg>
      <svg className="cm-mini-pin" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 1.5A7.5 7.5 0 0 0 4.5 9c0 5.5 7.5 13.5 7.5 13.5S19.5 14.5 19.5 9A7.5 7.5 0 0 0 12 1.5Z" /><circle cx="12" cy="9" r="2.8" /></svg>
      <span className="cm-mini-name">{name}</span>
    </span>
  );
}
