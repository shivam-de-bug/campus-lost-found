// What the site is busy with, shown by components/Progress.jsx. While it is set the page can't be
// used or left, so a search or an upload is neither lost halfway nor sent twice.
let current = null; // { step }: a key of STEPS in Progress.jsx
let page = null; // the page it began on
const listeners = new Set();

const set = (next) => {
  current = next;
  listeners.forEach((listener) => listener());
};

export const getProgress = () => current;
export const watchProgress = (listener) => {
  listeners.add(listener);
  return () => listeners.delete(listener);
};
export const hideProgress = () => { if (current) set(null); };

export const withProgress = async (step, work) => {
  const mine = { step };
  page = { state: window.history.state, href: window.location.href };
  set(mine);
  try {
    return await work();
  } finally {
    if (current === mine) set(null);
  }
};

// The Back button stays on the page. Added before the router's own listener, so it never hears of it.
window.addEventListener("popstate", (e) => {
  if (!current) return;
  e.stopImmediatePropagation();
  window.history.pushState(page.state, "", page.href);
}, true);

// Closing or reloading the page asks first.
window.addEventListener("beforeunload", (e) => { if (current) e.preventDefault(); });
