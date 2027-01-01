import { getPlace } from "./back";
import { getProgress } from "./progress";

// A page that stays open keeps the version of the site it was opened with. So when somebody comes
// back to it, this looks for a newer one and loads it, unless that would lose what they are doing.
const SCRIPT = /\/assets\/index-[\w-]+\.js/;
const TRIED = "version-tried"; // the version last reloaded for, so that it is never tried in a loop
const mine = [...document.scripts].map((s) => s.src.match(SCRIPT)?.[0]).find(Boolean); // none in development

let choosingPhoto = false; // the camera or gallery of the phone is open: coming back from it is not a return
let lastTouch = 0;
let lastLook = Date.now();

const NO_TEXT = ["checkbox", "radio", "hidden", "range", "button", "submit", "file"];
const typed = (el) => !NO_TEXT.includes(el.type) && Boolean(el.value.trim());
const isBusy = () => Boolean(getProgress()) || choosingPhoto
  || Boolean(document.querySelector('[role="dialog"], [role="alertdialog"], .lightbox-overlay, video, img[src^="blob:"]'))
  || [...document.querySelectorAll("input, textarea")].some(typed);

const reloadFor = (version) => {
  try {
    if (sessionStorage.getItem(TRIED) === version) return;
    sessionStorage.setItem(TRIED, version);
    sessionStorage.setItem("place-after-reload", JSON.stringify([window.location.pathname, getPlace()]));
  } catch { return; } // it could not be kept from trying again and again
  window.location.reload();
};

const look = async () => {
  if (document.hidden || !navigator.onLine || Date.now() - lastLook < 30000 || isBusy()) return;
  const began = Date.now();
  lastLook = began;
  try {
    const page = await fetch("/", { cache: "no-store", signal: AbortSignal.timeout(5000) });
    const newest = page.ok && (await page.text()).match(SCRIPT)?.[0];
    // Whoever has begun to use the page meanwhile gets it the next time
    if (newest && newest !== mine && lastTouch < began && !document.hidden && !isBusy()) reloadFor(newest);
  } catch { /* the next time */ }
};

if (mine) {
  const touch = () => { lastTouch = Date.now(); };
  for (const type of ["pointerdown", "keydown", "wheel", "touchmove"]) window.addEventListener(type, touch, { capture: true, passive: true });
  document.addEventListener("click", (e) => { if (e.target.type === "file") choosingPhoto = true; }, true);
  for (const type of ["change", "cancel"]) document.addEventListener(type, (e) => { if (e.target.type === "file") choosingPhoto = false; }, true);

  document.addEventListener("visibilitychange", look);
  window.addEventListener("focus", look);
  window.addEventListener("pageshow", (e) => { if (e.persisted) look(); });
  // A part of the old version, such as the map, is no longer on the server
  window.addEventListener("vite:preloadError", () => { if (navigator.onLine && !isBusy()) reloadFor(`part of ${mine}`); });
}
