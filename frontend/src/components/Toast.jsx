import { useEffect } from "react";
import { useToast } from "./ToastContext";

const ICONS = {
  success: "fa-circle-check",
  error: "fa-circle-exclamation",
  warning: "fa-circle-exclamation",
  info: "fa-bell",
};
const GOES_TO_A_PAGE = ".nav-item, .mobile-more-item, .app-header a, .app-header button";

export default function Toast() {
  const { toast, close } = useToast();
  const { id, type, message, retry, undo, leaving } = toast || {};

  // A message belongs to the page it appeared on, so it goes when another page is opened
  useEffect(() => {
    if (!id || type === "error") return;
    const leave = () => close(id);
    const onClick = (e) => { if (e.target.closest?.(GOES_TO_A_PAGE)) leave(); };
    document.addEventListener("click", onClick, true);
    window.addEventListener("popstate", leave);
    return () => {
      document.removeEventListener("click", onClick, true);
      window.removeEventListener("popstate", leave);
    };
  }, [id, type, close]);

  // The outer part is always there, so that screen readers read out what appears in it
  return (
    <div className="toast-spot" role="status">
      {toast && (
        <div key={id} className={`toast is-${type} ${leaving ? "is-leaving" : ""}`}>
          <i className={`fas ${ICONS[type]}`} aria-hidden="true"></i>
          <span>{message}</span>
          {retry && <button type="button" className="toast-retry" onClick={() => { close(id); retry(); }}>Try again</button>}
          {undo && <button type="button" className="toast-undo" onClick={() => { close(id); undo(); }}>Undo</button>}
          {type === "error" && <button type="button" className="toast-close" aria-label="Close message" onClick={() => close(id)}><i className="fas fa-times"></i></button>}
        </div>
      )}
    </div>
  );
}
