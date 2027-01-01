import { useSyncExternalStore } from "react";

// Whether the window is at least this wide (px). From 768 the menu is at the side.
export default function useWide(px = 768) {
  const query = typeof px === "string" ? px : `(min-width: ${px}px)`;
  return useSyncExternalStore(
    (tell) => {
      const media = window.matchMedia(query);
      media.addEventListener("change", tell);
      return () => media.removeEventListener("change", tell);
    },
    () => window.matchMedia(query).matches,
  );
}
