import { useMemo } from "react";
import { floorPieces, printOf } from "./cutaway";
import { freeOnes, insideLabels, roomAt } from "./insideLabels";
import MapTools from "./MapTools";
import { isIn, placeById } from "./places";
import { planOf, toneOf } from "./plans";
import { usePanZoom } from "./usePanZoom";

const path = (ring) => `M${ring.map(([x, y]) => `${x.toFixed(2)} ${(-y).toFixed(2)}`).join("L")}Z`;
const widths = new Map();
let pen;
const widthOf = (text) => { // of a name in the plan, in pixels
  if (!widths.has(text)) { pen ??= document.createElement("canvas").getContext("2d"); pen.font = '600 11.5px "Inter", "Segoe UI", sans-serif'; widths.set(text, pen.measureText(text).width); }
  return widths.get(text);
};

// The chosen floor as a flat plan, where the map is flat
export default function InsidePlan({ id, floor, room, counts, dots, spaces, onRoom }) {
  const { box } = placeById.get(id), { ref, size, view: { k, x, y }, handlers, isWhole, wasDragged, zoomBy, reset } = usePanZoom(box, spaces, box, 40), w = size?.w || 1, h = size?.h || 1;
  const plan = planOf(id, floor), labels = useMemo(() => insideLabels(id, floor, room, counts), [id, floor, room, counts]);
  const drawn = useMemo(() => {
    const p = floorPieces(id, floor), isWall = (o) => ["wall", "outer"].includes(o.colour), all = [...p.box, ...p.round, ...p.ball], of = (list) => list.map((o) => path(printOf(o))).join("");
    return { things: of(all.filter((o) => !isWall(o) && o.colour !== "riser")), walls: of(all.filter(isWall)), panes: of(p.panes) };
  }, [id, floor]);
  const at = ([e, n]) => [w / 2 + (e - x) * k, h / 2 - (n - y) * k];
  const boxes = labels.map((l) => { const [a, b] = at(l.at); return { x: a, y: b, w: widthOf(l.text) + (l.count ? 34 : 12), h: 20 }; }), free = freeOnes(boxes, { width: w, height: h });
  const pick = (e) => {
    if (wasDragged()) return;
    const r = ref.current.getBoundingClientRect(), p = [x + (e.clientX - r.left - w / 2) / k, y - (e.clientY - r.top - h / 2) / k];
    onRoom(roomAt(id, floor, (ring) => isIn(p, [...ring, ring[0]])));
  };
  return (
    <div className="cm-rooms">
      <div ref={ref} className="cm-canvas" {...handlers} onClick={pick}>
        <svg width={w} height={h} role="img" aria-label="Floor plan">
          <g key={floor} className="cm-plan"><g transform={`translate(${w / 2 - x * k} ${h / 2 + y * k}) scale(${k})`}>
            {plan.rings.map((r, i) => <path key={i} d={path(r)} className="cm-plan-floor" />)}
            {[...plan.cells, ...plan.seen].map((c, i) => <path key={i} d={path(c.ring)} className={`cm-plan-room${c.room.id === room ? " is-selected" : ""}`} style={{ fill: c.room.id === room ? undefined : `var(--in-${toneOf(c.room.kind)})` }} />)}
            <path d={drawn.things} className="cm-plan-things" /><path d={drawn.panes} className="cm-plan-panes" /><path d={drawn.walls} className="cm-plan-walls" />
          </g></g>
        </svg>
      </div>
      <div className="cm-names" aria-hidden="true">
        {labels.map((l, i) => <span key={l.key} className={`cm-room-name${l.key === room ? " is-selected" : ""}`} style={{ transform: `translate(${boxes[i].x}px, ${boxes[i].y}px) translate(-50%, -50%)`, opacity: free[i] ? 1 : 0 }}>{l.text}{l.count > 0 && <b>{l.count}</b>}</span>)}
        {dots.map((d) => { const [a, b] = at(d.at); return <i key={d.id} className="cm-room-dot" style={{ transform: `translate(${a}px, ${b}px)` }} />; })}
      </div>
      <MapTools k={k} whole="building" onZoom={zoomBy} onReset={() => { onRoom(null); reset(); }} resetOff={isWhole && !room} />
    </div>
  );
}
