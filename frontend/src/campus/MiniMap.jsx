import { useMemo } from "react";
import { Land } from "./CampusMap2D";
import { placeById, spotToMetres } from "./places";
import { trailRoute } from "./trail";
import "./campus-map.css";

const ACROSS = 330, HIGH = 118; // about how large it is on the screen, for the size of the numbers

// A still picture of the way through several places
function WayMap({ ids }) {
  const route = useMemo(() => trailRoute(ids), [ids]);
  const xs = route.line.map((p) => p[0]), ys = route.line.map((p) => -p[1]);
  const [left, top] = [Math.min(...xs), Math.min(...ys)], wide = Math.max(Math.max(...xs) - left, 60), high = Math.max(Math.max(...ys) - top, 30);
  const px = Math.max((wide * 1.2) / ACROSS, (high * 1.5) / HIGH), line = `M${route.line.map(([x, y]) => `${x.toFixed(1)} ${(-y).toFixed(1)}`).join("L")}`;
  return (
    <span className="cm cm-mini">
      <svg viewBox={`${left - wide * 0.1} ${top - high * 0.25} ${wide * 1.2} ${high * 1.5}`} aria-hidden="true">
        <Land />
        <path d={line} className="cm-route-edge" /><path d={line} className="cm-route" />
        {ids.map((id, i) => {
          const [x, y] = placeById.get(id).at;
          return <g key={id} className="cm-stop" transform={`translate(${x} ${-y}) scale(${px})`}><circle r="10" /><text textAnchor="middle" y="4">{i + 1}</text></g>;
        })}
      </svg>
    </span>
  );
}

// A still picture of the campus around one place, or the exact spot if it is known, in the middle of whatever space it gets.
// With `ids` of several places it shows the way through them instead.
export default function MiniMap({ id, spot, ids }) {
  const all = useMemo(() => [...new Set(ids)].filter((other) => placeById.has(other)), [ids]);
  if (all.length > 1) return <WayMap ids={all} />;
  const { at, box, name } = placeById.get(id || all[0]), [x, y] = spotToMetres(spot) || at;
  const wide = Math.max(210, (box.right - box.left) * 1.7), high = Math.max(80, (box.top - box.bottom) * 1.25);
  return (
    <span className="cm cm-mini">
      <svg viewBox={`${x - wide / 2} ${-y - high / 2} ${wide} ${high}`} preserveAspectRatio="xMidYMid slice" aria-hidden="true"><Land selectedId={id || all[0]} /></svg>
      <svg className="cm-mini-pin" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 1.5A7.5 7.5 0 0 0 4.5 9c0 5.5 7.5 13.5 7.5 13.5S19.5 14.5 19.5 9A7.5 7.5 0 0 0 12 1.5Z" /><circle cx="12" cy="9" r="2.8" /></svg>
      <span className="cm-mini-name">{name}</span>
    </span>
  );
}
