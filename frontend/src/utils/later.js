// Fetches parts of the site once the page itself is there and the device has nothing to do, so that
// they open at once. Not for who saves data.
export default function soon(...loads) {
  if (navigator.connection?.saveData) return;
  const start = () => (window.requestIdleCallback || ((f) => setTimeout(f, 1500)))(() => loads.forEach((load) => load().catch(() => {})));
  if (document.readyState === "complete") start(); else window.addEventListener("load", start, { once: true });
}
