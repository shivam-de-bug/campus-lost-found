import { isService, listOn } from "./rooms";
import { labelsOf, planOf } from "./plans";

// What is written on a floor, the most important first: { key, room, text, at, count }. `counts`: items by room id
export function insideLabels(id, floor, selected, counts) {
  const rank = ({ room }) => (room.id === selected ? 0 : counts.get(room.id) ? 1 : room.code ? 2 : 3);
  return labelsOf(planOf(id, floor)).map(({ room, at }) => ({ key: room.id, room, at, text: room.title, count: counts.get(room.id) || 0 })).sort((a, b) => rank(a) - rank(b) || b.room.size - a.room.size);
}
// Which of the labels stand free of those before them. `boxes`: { x, y, w, h }, x and y their middles
export function freeOnes(boxes, { width, height }) {
  const shown = [];
  return boxes.map((b) => {
    const isFree = b.x - b.w / 2 > 2 && b.x + b.w / 2 < width - 2 && b.y - b.h / 2 > 2 && b.y + b.h / 2 < height - 2 && !shown.some((o) => Math.abs(o.x - b.x) < (o.w + b.w) / 2 + 3 && Math.abs(o.y - b.y) < (o.h + b.h) / 2 + 2);
    if (isFree) shown.push(b);
    return isFree;
  });
}
// The room at a point of the floor that one can open, or null
export function roomAt(id, floor, hit) {
  const cell = planOf(id, floor).cells.find((c) => hit(c.ring));
  return cell && !isService(cell.room.kind) && listOn(id, floor).some((r) => r.id === cell.room.id) ? cell.room.id : null;
}
