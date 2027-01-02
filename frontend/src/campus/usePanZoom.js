import { useCallback, useEffect, useRef, useState } from "react";

const MAX_ZOOM = 50, NEAR = 9; // pixels per metre: as close as one can go, and as close as the map goes by itself
const still = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

// Drag, pinch, wheel and button control of a flat map. The view is the map point at the centre and the pixels per metre.
// `box` (metres) is what the whole-campus view shows; `room` is the space on each side kept clear of it, in pixels.
// `range` is how far the middle of the picture can be moved, and `most` the closest it gets.
export function usePanZoom(box, room, range = box, most = MAX_ZOOM) {
  const ref = useRef(null);
  const [size, setSize] = useState(null);
  const [moved, setMoved] = useState(null); // null: the whole campus
  const fingers = useRef(new Map());
  const dragged = useRef(false);
  const frame = useRef(0);
  const middle = useRef([0, 0]); // from the middle of the picture to that of the part no panel covers, in pixels

  useEffect(() => {
    const el = ref.current;
    const watch = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }));
    watch.observe(el);
    return () => { watch.disconnect(); cancelAnimationFrame(frame.current); };
  }, []);

  const w = size?.w || 1, h = size?.h || 1;
  const fitK = Math.max(0.1, Math.min((w - room.left - room.right) / (box.right - box.left), (h - room.top - room.bottom) / (box.top - box.bottom)));
  const whole = {
    k: fitK,
    x: (box.left + box.right) / 2 - (room.left - room.right) / 2 / fitK,
    y: (box.bottom + box.top) / 2 + (room.top - room.bottom) / 2 / fitK,
  };
  const view = moved || whole;
  const now = useRef(view);
  useEffect(() => { now.current = view; });

  const keep = useCallback((v) => ({
    k: Math.min(most, Math.max(fitK * 0.8, v.k)),
    x: Math.min(range.right, Math.max(range.left, v.x)),
    y: Math.min(range.top, Math.max(range.bottom, v.y)),
  }), [fitK, range, most]);

  const set = useCallback((v) => { now.current = keep(v); setMoved(now.current); }, [keep]);

  const glide = useCallback((to, after) => {
    cancelAnimationFrame(frame.current);
    const from = now.current, start = performance.now(), ms = still() ? 1 : 420;
    const step = (t) => {
      const p = Math.min(1, Math.max(0, (t - start) / ms)), e = 1 - (1 - p) ** 3;
      const v = { k: from.k * (to.k / from.k) ** e, x: from.x + (to.x - from.x) * e, y: from.y + (to.y - from.y) * e };
      now.current = v;
      setMoved(p === 1 && after ? after(v) : v);
      if (p < 1) frame.current = requestAnimationFrame(step);
    };
    frame.current = requestAnimationFrame(step);
  }, []);

  // Zoom so that the map point under (px, py) stays where it is
  const zoomAt = useCallback((by, px, py, smooth) => {
    const v = now.current, k = keep({ ...v, k: v.k * by }).k, f = 1 / v.k - 1 / k;
    const next = keep({ k, x: v.x + (px - w / 2) * f, y: v.y - (py - h / 2) * f });
    if (smooth) glide(next); else { cancelAnimationFrame(frame.current); set(next); }
  }, [keep, glide, set, w, h]);

  useEffect(() => {
    const el = ref.current;
    const onWheel = (e) => {
      e.preventDefault();
      const r = el.getBoundingClientRect();
      const step = Math.max(-60, Math.min(60, e.deltaMode ? e.deltaY * 20 : e.deltaY));
      zoomAt(Math.exp(-step * (e.ctrlKey ? 0.01 : 0.004)), e.clientX - r.left, e.clientY - r.top);
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [zoomAt]);

  const spot = (list) => ({
    x: list.reduce((s, f) => s + f.x, 0) / list.length, y: list.reduce((s, f) => s + f.y, 0) / list.length,
    apart: list.length > 1 ? Math.hypot(list[0].x - list[1].x, list[0].y - list[1].y) : 0,
  });
  const handlers = {
    onPointerDown: (e) => {
      if (e.button) return;
      if (!fingers.current.size) dragged.current = false;
      cancelAnimationFrame(frame.current);
      fingers.current.set(e.pointerId, { x: e.clientX, y: e.clientY, fromX: e.clientX, fromY: e.clientY });
    },
    onPointerMove: (e) => {
      const f = fingers.current.get(e.pointerId);
      if (!f) return;
      if (!dragged.current) {
        if (fingers.current.size < 2 && Math.hypot(e.clientX - f.fromX, e.clientY - f.fromY) < 6) return;
        dragged.current = true;
        for (const id of fingers.current.keys()) { try { ref.current.setPointerCapture(id); } catch { /* that finger is already up */ } }
      }
      const before = spot([...fingers.current.values()]);
      fingers.current.set(e.pointerId, { ...f, x: e.clientX, y: e.clientY });
      const after = spot([...fingers.current.values()]);
      const v = now.current;
      set({ ...v, x: v.x - (after.x - before.x) / v.k, y: v.y + (after.y - before.y) / v.k });
      if (before.apart && after.apart) {
        const r = ref.current.getBoundingClientRect();
        zoomAt(after.apart / before.apart, after.x - r.left, after.y - r.top);
      }
    },
    onPointerUp: (e) => fingers.current.delete(e.pointerId),
    onPointerCancel: (e) => fingers.current.delete(e.pointerId),
  };

  return {
    ref, size, view, handlers,
    fitK, side: Math.min(room.left, room.right),
    isWhole: !moved,
    wasDragged: () => dragged.current,
    zoomBy: (by) => zoomAt(by, w / 2 + middle.current[0], h / 2 + middle.current[1], true),
    reset: () => { middle.current = [0, 0]; glide(whole, () => null); },
    // Bring a place to the middle of the space that is not covered by panels
    goTo: (place, cover = {}, atOnce) => {
      middle.current = [(cover.left || 0) / 2, ((cover.top || 0) - (cover.bottom || 0)) / 2];
      const b = place.box, side = Math.max(b.right - b.left, b.top - b.bottom, 45);
      const clearW = w - (cover.left || 0), clearH = h - (cover.bottom || 0) - (cover.top || 0);
      const k = Math.min(place.whole ? NEAR / 2 : NEAR, place.whole
        ? Math.max(fitK * (cover.top ? 0.45 : 0.8), Math.min(clearW / Math.max(b.right - b.left, 45), clearH / Math.max(b.top - b.bottom, 45)) * 0.7)
        : Math.max(fitK, Math.min(clearW, clearH) / side * 0.45));
      const x = place.ring ? (b.left + b.right) / 2 : place.at[0], y = place.ring ? (b.bottom + b.top) / 2 : place.at[1];
      const to = { k, x: x - (cover.left || 0) / 2 / k, y: y - ((cover.bottom || 0) - (cover.top || 0)) / 2 / k };
      if (atOnce) { now.current = to; setMoved(to); } else glide(to);
    },
  };
}
