import { useMemo } from "react";
import { floorName, shortFloor } from "../utils/floors";

// One button for each floor, with the number of items on it
export function FloorChips({ levels, value, counts, onChange }) {
  return (
    <div className="cm-floors" role="group" aria-label="Floor">
      {Array.from({ length: levels }, (_, n) => (
        <button key={n} type="button" aria-pressed={value === n} aria-label={floorName(n)} onClick={() => onChange(value === n ? null : n)}>
          {shortFloor(n)}{counts?.get(n) > 0 && <b>{counts.get(n)}</b>}
        </button>
      ))}
    </div>
  );
}

const WIDE = 276, LEAN = 0.5; // the picture's width, and how flat the floors lie

// The building taken apart into its floors, in its true outline. Rooms are not drawn: their plans are not known.
// `spots` are the marked items: [{ floor, at }]
export function FloorStack({ place, value, counts, spots, onChange }) {
  const { levels } = place;
  const draw = useMemo(() => {
    const ring = place.ring, sides = ring.slice(1).map((b, i) => [b[0] - ring[i][0], b[1] - ring[i][1]]);
    const long = sides.reduce((a, b) => (Math.hypot(...b) > Math.hypot(...a) ? b : a)), turn = Math.atan2(long[1], long[0]) - 0.45; // seen from a corner
    const flat = ([x, y]) => [x * Math.cos(turn) + y * Math.sin(turn), -(y * Math.cos(turn) - x * Math.sin(turn)) * LEAN];
    const all = [ring, place.wing].filter(Boolean).map((r) => r.map(flat)), xs = all.flat().map((p) => p[0]), ys = all.flat().map((p) => p[1]);
    const left = Math.min(...xs), top = Math.min(...ys), k = Math.min((WIDE - 8) / (Math.max(...xs) - left), 130 / (Math.max(...ys) - top));
    const inset = (WIDE - (Math.max(...xs) - left) * k) / 2, put = ([x, y]) => [inset + (x - left) * k, (y - top) * k];
    const path = (r, down = 0) => `M${r.slice(0, -1).map(put).map(([x, y]) => `${x.toFixed(1)} ${(y + down).toFixed(1)}`).join("L")}Z`;
    return { deep: (Math.max(...ys) - top) * k, spot: (at) => put(flat(at)), face: all.map((r) => path(r)).join(""), under: [1, 2, 3, 4].map((d) => all.map((r) => path(r, d)).join("")).join("") };
  }, [place]);
  const gap = Math.max(15, Math.min(34, 150 / (levels - 1))), high = draw.deep + gap * (levels - 1) + 10;
  return (
    <svg className="cm-stack" viewBox={`0 0 ${WIDE} ${high}`} aria-hidden="true">
      {Array.from({ length: levels }, (_, n) => (
        <g key={n} className={value === n ? "is-on" : value !== null && n > value ? "is-off" : ""} transform={`translate(0 ${3 + (levels - 1 - n) * gap})`} onClick={() => onChange(value === n ? null : n)}>
          <path d={draw.under} className="cm-slab" fillRule="nonzero" /><path d={draw.face} className={`cm-floor${counts?.get(n) ? " has-items" : ""}`} fillRule="nonzero" />
          {value === n && spots.filter((s) => s.floor === n).map((s) => { const [x, y] = draw.spot(s.at); return <circle key={s.id} cx={x} cy={y} r="4.5" className="cm-dot-item" />; })}
        </g>
      ))}
    </svg>
  );
}
