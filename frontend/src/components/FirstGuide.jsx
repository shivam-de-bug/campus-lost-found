import { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { useBackCloses } from "../utils/back";
import { canPush, pushState, turnOnPush } from "../utils/push";
import { useToast } from "./ToastContext";

const SCREENS = [
  { art: "report", title: "Report it", text: "Lost or found something? Add a photo and where it was. You get an alert when something similar turns up." },
  { art: "guide-claim", title: "Claim it", text: "Photos of found items are blurred. Tap the one that looks like yours and answer a few questions only the owner can." },
  { art: "guide-collect", title: "Collect it", text: "Once approved, you get a QR code. Show it at the security desk with your college ID and take your item home." },
];

// How the site works, in three short screens
export default function FirstGuide({ onClose }) {
  const toast = useToast();
  const [at, setAt] = useState(0);
  const [canAsk, setCanAsk] = useState(false);
  useEffect(() => { pushState().then((state) => setCanAsk(canPush && state === "off")); }, []);
  useBackCloses(onClose);
  const screen = SCREENS[at];
  const last = at === SCREENS.length - 1;

  const turnOn = async () => {
    try {
      if (await turnOnPush() === "on") toast.success("Notifications are on");
    } catch (err) {
      toast.failed("Could not turn on the notifications", err);
    }
    onClose();
  };

  return createPortal(
    <div className="modal-overlay">
      <div className="edit-report guide" role="dialog" aria-modal="true" aria-label="How 404 Found works" onKeyDown={(e) => { if (e.key === "Escape") onClose(); }}>
        <div key={at} className="guide-screen">
          <img src={`/banners/${screen.art}.webp`} alt="" />
          <h3>{screen.title}</h3>
          <p>{screen.text}</p>
        </div>
        <div className="guide-dots" role="img" aria-label={`Screen ${at + 1} of ${SCREENS.length}`}>{SCREENS.map((s, i) => <span key={s.art} className={i === at ? "is-on" : undefined}></span>)}</div>
        <div className="edit-report-buttons">
          {last && canAsk ? <button type="button" className="btn-secondary" onClick={onClose}>Not now</button>
            : !last && <button type="button" className="btn-secondary" onClick={onClose}>Skip</button>}
          {last
            ? <button type="button" className="btn-primary" autoFocus onClick={canAsk ? turnOn : onClose}>{canAsk ? "Turn on alerts" : "Got it"}</button>
            : <button type="button" className="btn-primary" autoFocus onClick={() => setAt(at + 1)}>Next</button>}
        </div>
      </div>
    </div>,
    document.body
  );
}
