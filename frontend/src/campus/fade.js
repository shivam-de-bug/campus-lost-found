import { useLayoutEffect, useRef } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import { isChanged } from "./stillness";

// How far something has come between off (0) and on (1). `draw` is called while it changes, and the map keeps drawing.
const FADE = 0.45; // seconds
export function useFade(on, draw) {
  const at = useRef(0), invalidate = useThree((s) => s.invalidate);
  useLayoutEffect(() => { draw(at.current); isChanged(); invalidate(); });
  useFrame((_, delta) => {
    const to = on ? 1 : 0;
    if (at.current === to) return;
    const step = Math.min(delta, 0.05) / FADE;
    at.current = on ? Math.min(1, at.current + step) : Math.max(0, at.current - step);
    draw(at.current * at.current * (3 - 2 * at.current));
    isChanged(); invalidate();
  });
}
