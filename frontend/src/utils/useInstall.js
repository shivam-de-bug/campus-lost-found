import { useSyncExternalStore } from "react";

// Chrome and Edge announce once, early, that the site can be installed as an app
let offer = null;
const listeners = new Set();
const setOffer = (event) => { offer = event; listeners.forEach((tell) => tell()); };
window.addEventListener("beforeinstallprompt", (e) => { e.preventDefault(); setOffer(e); });
window.addEventListener("appinstalled", () => setOffer(null));

const subscribe = (tell) => { listeners.add(tell); return () => listeners.delete(tell); };
const installed = () => window.matchMedia("(display-mode: standalone)").matches || navigator.standalone === true;
const isApple = /iphone|ipad|ipod/i.test(navigator.userAgent) || (/mac/i.test(navigator.userAgent) && navigator.maxTouchPoints > 1);

// [install, or null if the browser does not offer it; whether iPhone steps are needed instead]
export default function useInstall() {
  const event = useSyncExternalStore(subscribe, () => offer);
  const install = event && (() => { event.prompt(); setOffer(null); });
  return [install, isApple && !installed()];
}
