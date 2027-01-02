import { memo, useEffect, useImperativeHandle, useMemo, useRef } from "react";
import { kioskBenches } from "./kiosks";
import { DESK, PinMark } from "./Icon";
import MapTools from "./MapTools";
import { COUNT_WIDE, inOrder, isClear, labels } from "./labels";
import { cornerEdges, corners } from "./corners";
import { bankSteps, bankWalls } from "./banks";
import { fence, stairLines, wallStrips } from "./sports";
import { aprons, beds, fieldSeats, hedges, joints, marks, pads, pits, playGround, sign, strips, trees, walks } from "./landscape";
import { usePanZoom } from "./usePanZoom";
import StationTag from "./StationTag";
import { approaches, boxOfTag, metro, railway, range, stations, tagSpots } from "./railways";
import { edge, isIn, neighbour, paths, places, wall, widthOf } from "./places";

const at = ([x, y]) => `${x.toFixed(2)} ${(-y).toFixed(2)}`; // up on the screen is north
const outline = (ring) => `M${ring.slice(0, -1).map(at).join("L")}Z`;
const line = (points) => `M${points.map(at).join("L")}`;

const ORDER = { garden: 0, pitch: 1, court: 2, sand: 2, paved: 3, building: 4 };
const areas = places.filter((p) => p.ring).sort((a, b) => ORDER[a.kind] - ORDER[b.kind]);
const grounds = areas.filter((p) => p.kind !== "building");
const buildings = areas.filter((p) => p.kind === "building");

// Colours from few to many reports, in the hotspot view
const heatStyle = (heat, id) => heat && { fill: heat.has(id) ? `color-mix(in srgb, var(--map-heat-high) ${Math.round(heat.get(id) * 100)}%, var(--map-heat-low))` : "var(--map-cold)" };

const Area = ({ place, selected, heat }) => (
  <path style={place.kind === "building" || heat?.has(place.id) ? heatStyle(heat, place.id) : undefined}
    d={outline(place.ring) + (place.wing ? outline(place.wing) : "")}
    data-place={place.id}
    className={`cm-${place.kind} cm-g-${place.group}${selected ? " is-selected" : ""}`}
  />
);

const pieces = (list) => list.map(({ at: [x, y], turn }) => `M${(x - Math.cos(turn) * 0.75).toFixed(1)} ${(-y + Math.sin(turn) * 0.75).toFixed(1)}L${(x + Math.cos(turn) * 0.75).toFixed(1)} ${(-y - Math.sin(turn) * 0.75).toFixed(1)}`).join("");
const hedgeShapes = pieces(hedges), bedShapes = pieces(beds);
const treeShapes = trees.map(({ at: [x, y], r }) => `M${(x - r).toFixed(1)} ${(-y).toFixed(1)}a${r.toFixed(1)} ${r.toFixed(1)} 0 1 0 ${(r * 2).toFixed(1)} 0a${r.toFixed(1)} ${r.toFixed(1)} 0 1 0 ${(-r * 2).toFixed(1)} 0`).join("");
const benchShapes = fieldSeats.map(({ at: [x, y], turn }) => { const u = [Math.cos((turn * Math.PI) / 180), Math.sin((turn * Math.PI) / 180)]; return line([[x - u[0], y - u[1]], [x + u[0], y + u[1]]]); }).concat(kioskBenches.map(line)).join("");
const markShapes = marks.map(line).join(""), jointShapes = [...joints.road, ...joints.footpath].map(line).join("");
// The IIITD sign from above: its steps, its bed and the line of letters
const letters = line([-5, 5].map((n) => [sign.at[0] - sign.facing[1] * n, sign.at[1] + sign.facing[0] * n]));

// A small arrow outside the wall, pointing in
const Entrance = ({ at: [x, y], out: [e, n] }) => {
  const p = (away, side) => [x + e * away - n * side, y + n * away + e * side];
  return <path d={outline([p(0.4, 0), p(5, 3), p(5, -3), p(0.4, 0)])} className="cm-entrance" />;
};

// The roads and the footpath from the gates to the metro
const Ways = () => (
  <g className="cm-tracks">
    {approaches.map((a) => <path key={`${a.id} edge`} d={line(a.line)} className="cm-approach-edge" strokeWidth={a.wide + 1.4} />)}
    {approaches.map((a) => <path key={a.id} d={line(a.line)} className={a.isWalk ? "cm-approach is-walk" : "cm-approach"} strokeWidth={a.wide} />)}
  </g>
);
// This road goes along the wall from Gate 1, and where the map ends it would look like one that leads nowhere
const rounds = (list) => list.map(({ ring }) => outline([...ring, ring[0]])).join("");
const insideWays = paths.filter((p) => !p.outside && p.id !== "path-812408441");

export const Land = memo(function Land({ selectedId, heat, ways }) {
  return (
    <>
      <path d={outline(neighbour.ring)} className="cm-neighbour" />
      <path d={outline(edge.ring)} className="cm-campus" />
      {paths.filter((p) => p.outside).map((p) => <path key={p.id} d={line(p.line)} className="cm-road is-outside" strokeWidth={widthOf(p)} />)}
      {ways && <Ways />}
      {aprons.map((a, i) => <path key={i} d={outline(a.ring)} className={`cm-${a.colour} cm-no-tap`} />)}
      {grounds.map((p) => <Area key={p.id} place={p} selected={p.id === selectedId} heat={heat} />)}
      {insideWays.map((p) => <path key={p.id} d={line(p.line)} className="cm-road-edge" strokeWidth={widthOf(p) + 1.2} />)}
      <path d={rounds(cornerEdges)} className="cm-corner-edge" />
      {insideWays.map((p) => <path key={p.id} d={line(p.line)} className={`cm-${p.kind}`} strokeWidth={widthOf(p)} />)}
      <path d={rounds(corners.filter((c) => c.isFoot))} className="cm-corner is-foot" /><path d={rounds(corners.filter((c) => !c.isFoot))} className="cm-corner" />
      <path d={[...wallStrips, ...bankWalls].map(outline).join("")} className="cm-rocks" /><path d={[...stairLines, ...bankSteps].map(line).join("")} className="cm-steps" /><path d={[fence.onWall, ...fence.onGround].map(line).join("")} className="cm-fence" />
      <path d={[...playGround, ...pits.map((q) => [...q, q[0]])].map(outline).join("")} className="cm-play" /><path d={[...walks, ...pads].map((q) => outline([...q, q[0]])).join("")} className="cm-walk" />
      <path d={strips.map(outline).join("")} className="cm-strip cm-no-tap" /><path d={markShapes} className="cm-marks" /><path d={benchShapes} className="cm-benches" /><path d={jointShapes} className="cm-joints" /><path d={hedgeShapes} className="cm-hedges" /><path d={bedShapes} className="cm-hedges cm-beds" /><path d={treeShapes} className="cm-trees" />
      <g className="cm-sign" transform={`translate(${at(sign.at)})`}><circle r={sign.tiers[0]} /><circle r={sign.tiers.at(-1)} /></g><path d={letters} className="cm-letters" />
      <path d={outline(edge.ring)} className="cm-wall" />
      {buildings.map((p) => <Area key={p.id} place={p} selected={p.id === selectedId} heat={heat} />)}
      {ways && <path d={approaches.map((a) => line(a.line)).join("")} className="cm-to-metro" />}
      {buildings.flatMap((p) => p.entrances.map((e) => <Entrance key={`${p.id} ${e.at}`} {...e} />))}
    </>
  );
});

// The railway and the metro outside the campus
const railLines = railway.map((t) => line(t.line)).join(""), metroLines = metro.map((t) => line(t.line)).join("");
const Railways = memo(() => (
  <g className="cm-tracks">
    <path d={railLines} className="cm-rail-bed" /><path d={railLines} className="cm-rail" /><path d={railLines} className="cm-sleepers" />
    <path d={metroLines} className="cm-metro-edge" /><path d={metroLines} className="cm-metro" />{stations.flatMap((s) => s.doors).map((d) => <circle key={d.join()} cx={d[0]} cy={-d[1]} r="4" className="cm-metro-door" />)}{stations.map((s) => <circle key={s.name} cx={s.at[0]} cy={-s.at[1]} r="9" className="cm-metro-stop" />)}
  </g>
));

// Where the name of the college next door goes: the middle of its land
const beyond = [(neighbour.box.left + neighbour.box.right) / 2, (neighbour.box.bottom + neighbour.box.top) / 2];

// A name sits on its place where it can, otherwise right beside it, never on a different place.
// A number of items always shows, without the name if need be, and gives way to no gate or parking sign.
// `margin` is how far, in pixels, names may reach past the campus before the screen would cut them off.
const SLIDES = [-48, -36, -24, -12, 0, 12, 24, 36, 48].flatMap((dy) => [-27, -18, -9, 0, 9, 18, 27].map((dx) => [dx, dy]))
  .sort((a, b) => Math.hypot(...a) - Math.hypot(...b));
const ACROSS = [-0.45, -0.2, 0, 0.2, 0.45];
function namesThatFit(k, selectedId, margin, counts, tags) {
  const shown = [];
  const around = ({ place: { at: [x, y] } }) => [x * k - 10, -y * k - 10, x * k + 10, -y * k + 10];
  const order = inOrder(selectedId, counts), counted = order.filter((l) => counts?.get(l.place.id));
  const numbers = new Map(counted.map((l) => [l, around(l)]));
  let pins = labels.filter((l) => l.pin), taken = [...tags];
  const clear = (b) => b[0] >= wall.box.left * k - margin && b[2] <= wall.box.right * k + margin
    && isClear(b, taken);
  const settle = () => { // the signs that are left once the numbers have their place
    pins = pins.filter((l) => l.place.id === selectedId || isClear(around(l), taken));
    taken.push(...pins.map(around));
  };
  if (!counted.length) settle();
  for (const l of [...counted, ...order.filter((o) => !numbers.has(o))]) {
    if (l.pin && !pins.includes(l)) continue;
    const own = numbers.get(l);
    numbers.delete(l);
    const count = counts?.get(l.place.id) || 0, wide = l.wide + (count ? COUNT_WIDE : 0), { tall } = l, { at: [mx, my], box, ring } = l.place, x = mx * k, y = -my * k;
    const half = l.pin ? 11 : ((box.right - box.left) / 2) * k + 2, high = l.pin ? 11 : ((box.top - box.bottom) / 2) * k + 2;
    const [cx, cy] = ring ? [((box.left + box.right) / 2 - mx) * k, (my - (box.bottom + box.top) / 2) * k] : [0, 0];
    const beside = [[0, high + tall / 2], [-half - wide / 2, 0], [half + wide / 2, 0], [0, -high - tall / 2]].map(([dx, dy]) => [cx + dx, cy + dy])
      .filter(([dx, dy]) => !areas.some((a) => a !== l.place && ACROSS.some((f) => isIn([mx + (dx + f * wide) / k, my - dy / k], a.ring))));
    const on = ring ? SLIDES.filter(([dx, dy]) => isIn([mx + dx / k, my - dy / k], ring)) : [];
    const boxAt = ([dx, dy]) => [x + dx - wide / 2, y + dy - tall / 2, x + dx + wide / 2, y + dy + tall / 2];
    const spot = [...on, ...beside].find((s) => clear(boxAt(s)) && isClear(boxAt(s), [...numbers.values()]));
    if (spot) { taken.push(boxAt(spot)); shown.push({ ...l, spot, count }); }
    else if (own) { taken.push(own); shown.push({ ...l, lines: [], spot: [0, 0], count, wide: 0 }); }
    if (l === counted.at(-1)) settle();
  }
  return { names: shown, pins };
}

export default function CampusMap2D({ ref: control, room, selectedId, counts, heat, route, here, spot, pointsOut, onSelect, onReset, onReady, onNear }) {
  const map = usePanZoom(wall.box, room, range);
  const { ref, size, view, handlers, wasDragged, side } = map;
  useImperativeHandle(control, () => ({ goTo: map.goTo, reset: map.reset }));
  const begin = useRef(onReady);
  useEffect(() => { if (size) { begin.current?.(); begin.current = null; } }, [size]);
  const w = size?.w || 0, h = size?.h || 0;
  const left = w / 2 - view.x * view.k, top = h / 2 + view.y * view.k;
  // At the stations, or from the whole campus the way to them
  const onScreen = ([x, y]) => [left + x * view.k, top - y * view.k];
  const [nx, ny] = onScreen(beyond); // the labels keep clear of the gates, the name of the college next door and the compass
  const tags = tagSpots(onScreen, [room.left, room.top, w - room.right, h - room.bottom], [...labels.filter((l) => l.pin).map((l) => { const [x, y] = onScreen(l.place.at); return [x - 12, y - 12, x + 12, y + 12]; }), [nx - 72, ny - 14, nx + 72, ny + 8], [w - 48, h - 132, w, h - 84], [w - 48, 0, w, 52]], pointsOut && !selectedId && !route && view.k < map.fitK * 1.6)
    .map((t) => (t?.turn === null ? { ...t, at: [t.at[0], t.at[1] - 24] } : t));
  const tagBoxes = JSON.stringify(tags.flatMap((t, i) => (t ? [boxOfTag({ at: [t.at[0] - left, t.at[1] - top] }, i).map(Math.round)] : [])));
  const { names, pins } = useMemo(() => namesThatFit(view.k, selectedId, side - 4, counts, JSON.parse(tagBoxes)), [view.k, selectedId, side, counts, tagBoxes]);
  const pick = (e) => {
    if (wasDragged()) return;
    const r = ref.current.getBoundingClientRect();
    onSelect(e.target.closest("[data-place]")?.dataset.place || null, [(e.clientX - r.left - left) / view.k, -(e.clientY - r.top - top) / view.k]);
  };

  return (
    <>
    <div className="cm-canvas" ref={ref} {...handlers} onClick={pick}>
      {size && (
        <svg width={w} height={h} role="img" aria-label="Map of the IIIT-Delhi campus, north at the top. The same places are in the list.">
          <g transform={`translate(${left} ${top}) scale(${view.k})`}><Railways /><Land selectedId={selectedId} heat={heat} ways />
            {route && <><path d={line(route.line)} className="cm-route-edge" /><path d={line(route.line)} className="cm-route" /></>}
          </g>
          <g transform={`translate(${left} ${top})`}>
            {pins.map(({ place }) => (
              <g key={place.id} data-place={place.id} className={`cm-pin cm-pin-${place.kind}${place.id === selectedId ? " is-selected" : ""}`}
                transform={`translate(${place.at[0] * view.k} ${-place.at[1] * view.k})`}>
                <circle r="20" className="cm-touch" /><circle r="9" /><PinMark kind={place.kind} />
              </g>
            ))}
            <text textAnchor="middle" className="cm-name cm-name-neighbour" transform={`translate(${beyond[0] * view.k} ${-beyond[1] * view.k})`}>{neighbour.name}</text>
            {names.map(({ place, lines, spot, count, wide }) => (
              <g key={place.id} data-place={place.id}
                transform={`translate(${place.at[0] * view.k + spot[0]} ${-place.at[1] * view.k + spot[1]})`}>
                <text textAnchor="middle" className={`cm-name cm-name-${place.kind}${place.id === selectedId ? " is-selected" : ""}`}>
                  {lines.map((t, i) => <tspan key={t} x={count ? -COUNT_WIDE / 2 : 0} y={(i - (lines.length - 1) / 2) * 14 + 4}>{t}</tspan>)}
                </text>
                {count !== 0 && <g className={`cm-count2d${typeof count === "number" ? "" : ` cm-desk is-${count}`}`} transform={`translate(${wide / 2} 0)`}><circle r="9" />{typeof count === "number" ? <text textAnchor="middle" y="3.8">{count}</text> : <path d={DESK} />}</g>}
              </g>
            ))}
            {here && <g className="cm-here" transform={`translate(${here[0] * view.k} ${-here[1] * view.k})`}><circle r="16" /><circle r="7" /></g>}
            {spot && <g className="cm-spot" transform={`translate(${spot[0] * view.k} ${-spot[1] * view.k}) scale(1.4) translate(-12 -22.5)`}><path d="M12 1.5A7.5 7.5 0 0 0 4.5 9c0 5.5 7.5 13.5 7.5 13.5S19.5 14.5 19.5 9A7.5 7.5 0 0 0 12 1.5Z" /><circle cx="12" cy="9" r="2.8" /></g>}
          </g>
        </svg>
      )}
      {size && stations.map((s, i) => <StationTag key={s.name} station={s} spot={tags[i]} />)}
    </div>
    {size && <MapTools k={view.k} onNear={onNear} onZoom={map.zoomBy} onReset={onReset} resetOff={map.isWhole && !selectedId} />}
    </>
  );
}
