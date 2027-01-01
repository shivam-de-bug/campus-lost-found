import { useEffect, useRef } from "react";
import { useLocation, useNavigationType } from "react-router-dom";
import { getProgress, watchProgress } from "./progress"; // first: while the site is busy, its listener keeps Back from us

// The Back button of the phone or browser closes what was opened last, and goes back through the
// pages inside Home, Guard and Admin, which share one address.
//
// `open` lists what Back can undo, the newest last. The browser's history gets one entry for each,
// numbered by `depth`, so the two can be compared and brought in line.
const open = [];
let goingBack = false; // we moved the history ourselves, nobody pressed Back
let timer;

const depth = () => window.history.state?.depth || 0;

// A moment later, so that closing one thing and opening the next costs no step back and forth
const inLine = () => {
  clearTimeout(timer);
  timer = setTimeout(() => {
    if (goingBack || getProgress()) return;
    const missing = open.length - depth();
    for (let i = 0; i < missing; i++) window.history.pushState({ ...window.history.state, depth: depth() + 1 }, "");
    if (missing < 0) {
      goingBack = true;
      window.history.go(missing);
      setTimeout(() => { goingBack = false; }, 1000); // should the browser not answer
    }
  }, 0);
};

window.addEventListener("popstate", (e) => {
  if (goingBack) {
    goingBack = false;
    e.stopImmediatePropagation(); // same page for everyone else
  } else {
    while (open.length > depth()) open.pop().undo();
  }
  inLine();
}, true);
watchProgress(inLine);
if (depth()) inLine(); // after a reload nothing is open any more

const add = (undo) => {
  const entry = { undo };
  open.push(entry);
  inLine();
  return entry;
};
const remove = (entry) => {
  const at = open.indexOf(entry);
  if (at < 0) return;
  open.splice(at, 1);
  inLine();
};

// While `isOpen`, Back runs `close`. For windows that only exist while they are open, leave it out.
export function useBackCloses(close, isOpen = true) {
  const latest = useRef(close);
  useEffect(() => { latest.current = close; });
  useEffect(() => {
    if (!isOpen) return undefined;
    const entry = add(() => latest.current());
    return () => remove(entry);
  }, [isOpen]);
}

const lastPlaces = new Map(); // the place somebody was at on each address, for coming back to it
export const getPlace = () => lastPlaces.get(window.location.pathname);
try { // utils/newVersion.js reloaded the page
  const [pathname, place] = JSON.parse(sessionStorage.getItem("place-after-reload")) || [];
  if (place) lastPlaces.set(pathname, place);
  sessionStorage.removeItem("place-after-reload");
} catch { /* it opens as usual */ }

// Back returns to the earlier values of `place` (a text). Going to one that is already behind you
// shortens the way instead of making it longer. `isPage`: for the page itself, not a part of it,
// which opens where it was left when Back returns to it from another address.
export function useBackSteps(place, goTo, isPage = false) {
  const steps = useRef([]); // { place, entry }
  const now = useRef(place);
  const latest = useRef(goTo);
  const { pathname } = useLocation();
  const cameBack = useNavigationType() === "POP";
  useEffect(() => { latest.current = goTo; });

  useEffect(() => {
    const last = isPage && lastPlaces.get(pathname);
    if (cameBack && last && last !== now.current) latest.current(last);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- once, when the page opens
  }, []);

  useEffect(() => {
    if (isPage) lastPlaces.set(pathname, place);
    const before = now.current;
    if (place === before) return;
    now.current = place;
    const at = steps.current.findIndex((s) => s.place === place);
    if (at >= 0) {
      steps.current.splice(at).forEach((s) => remove(s.entry));
      return;
    }
    const step = { place: before };
    step.entry = add(() => {
      steps.current = steps.current.filter((s) => s !== step);
      now.current = before;
      latest.current(before);
    });
    steps.current.push(step);
  }, [place, pathname, isPage]);

  useEffect(() => () => steps.current.splice(0).forEach((s) => remove(s.entry)), []);
}
