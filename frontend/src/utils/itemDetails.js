import { useEffect, useRef } from "react";

export const formatDay = (seconds) =>
  new Date(seconds * 1000).toLocaleDateString(undefined, { day: "2-digit", month: "short", year: "numeric" });

export const formatMoment = (seconds) =>
  new Date(seconds * 1000).toLocaleString(undefined, { day: "2-digit", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" });

// The server keeps them as a JSON list of names
export const extraPhotos = (item) => {
  try { return JSON.parse(item.extra_photos || "[]") || []; } catch { return []; }
};

// Short descriptions already serve as the title, so they are not repeated below it.
export const titleOf = (item, description) =>
  item.item_name || (description.length > 80 ? `${description.slice(0, 80).trim()}...` : description);

// Moves focus into the details, closes them on Escape unless something is open on top of them,
// and gives focus back afterwards. Returns the ref for the close button.
export function useDetailsFocus(onClose) {
  const closeRef = useRef(null);
  const onCloseRef = useRef(onClose);
  useEffect(() => { onCloseRef.current = onClose; });
  useEffect(() => {
    const opener = document.activeElement;
    closeRef.current?.focus();
    const onKey = (e) => {
      if (e.key === "Escape" && !document.querySelector('[role="alertdialog"], .lightbox-overlay, .edit-report')) onCloseRef.current();
    };
    document.addEventListener("keydown", onKey, true); // before what is on top closes itself
    return () => {
      document.removeEventListener("keydown", onKey, true);
      opener?.focus?.();
    };
  }, []);
  return closeRef;
}
