import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { useLanguage } from "./LanguageContext";
import { getProgress, hideProgress, watchProgress } from "../utils/progress";

const STEPS = {
  search: "Searching for matches",
  report: "Sending the report",
  batch: "Adding the items",
  readPhoto: "Reading the photo",
  questions: "Preparing your questions",
  answers: "Checking your answers",
  register: "Registering your item",
  tip: "Sending your message",
  sendPhoto: "Sending the photo",
  deleteItem: "Deleting the item",
  deleteItems: "Deleting the items",
  restoreItem: "Bringing it back",
  moveItems: "Moving the items",
  deleteAll: "Deleting all data",
};
const SLOW_AFTER = 30000; // then the person may stop waiting

function ProgressWindow({ step, note }) {
  const { t, lang } = useLanguage();
  const box = useRef(null);
  const [slow, setSlow] = useState(false);
  const guard = lang === "hinglish" && window.location.pathname === "/guard"; // the other pages are in English
  const say = (key, english) => (guard ? t(key) : english);

  // As a modal dialog it covers everything, open pop-ups too, and keeps the keyboard out of the page
  useEffect(() => {
    const dialog = box.current;
    dialog.showModal();
    const timer = setTimeout(() => setSlow(true), SLOW_AFTER);
    return () => { clearTimeout(timer); dialog.close(); };
  }, []);

  return (
    <dialog
      ref={box}
      className="progress-window"
      aria-labelledby="progress-title"
      onCancel={(e) => e.preventDefault()}
      onKeyDown={(e) => { if (e.key === "Escape") e.preventDefault(); }}
    >
      <div className="progress-box" tabIndex={-1} autoFocus>
        <h3 id="progress-title">{say(`progress_${step}`, STEPS[step])}{note && <span>{note}</span>}</h3>
        <p role="status">{slow
          ? say("progressSlow", "This is taking longer than usual.")
          : say("progressWait", "Please stay on this page until it's done.")}</p>
        <div className="progress-line" aria-hidden="true"><span /></div>
        {slow && <button type="button" className="btn-secondary" onClick={hideProgress}>{say("progressHide", "Stop waiting")}</button>}
      </div>
    </dialog>
  );
}

export default function Progress() {
  const progress = useSyncExternalStore(watchProgress, getProgress);
  return progress && <ProgressWindow step={progress.step} note={progress.note} />;
}
