import { createContext, useContext, useState, useCallback, useMemo, useRef } from "react";

const ToastContext = createContext(null);
const LEAVE_MS = 200; // the fade-out in shell.css
export const UNDO_MS = 5000;

// The server's own reason if it gave one, else words a person can act on.
const reasonFor = (err) => {
  if (err instanceof TypeError) return "Check your connection.";
  if (/^HTTP \d/.test(err?.message || "")) return "Something went wrong on our side.";
  return err?.message || "";
};
const canRetry = (err) => err instanceof TypeError || /^(HTTP 5|Failed to)/.test(err?.message || "");

// Short messages at the bottom of the screen, one at a time. Errors stay until closed.
export function ToastProvider({ children }) {
  const [toast, setToast] = useState(null);
  const lastId = useRef(0);

  const close = useCallback((id) => {
    setToast((t) => (t?.id === id ? { ...t, leaving: true } : t));
    setTimeout(() => setToast((t) => (t?.id === id ? null : t)), LEAVE_MS);
  }, []);

  const show = useCallback((message, type, retry, undo) => {
    const id = ++lastId.current;
    // News from the server must not push out an error that is still unread
    setToast((t) => (type === "info" && t?.type === "error" && !t.leaving ? t : { id, message, type, retry, undo }));
    if (type !== "error") setTimeout(() => close(id), undo ? UNDO_MS : Math.max(3000, message.length * 70));
  }, [close]);

  const value = useMemo(() => ({
    toast,
    close,
    clear: () => setToast(null),
    success: (message) => show(message, "success"),
    info: (message) => show(message, "info"),
    warning: (message) => show(message, "warning"),
    error: (message) => show(message, "error"),
    undoable: (message, undo) => show(message, "success", undefined, undo),
    // "Could not do this" with the reason, and "Try again" when trying again can help
    failed: (what, err, retry) => show(`${what}. ${reasonFor(err)}`.trim(), "error", canRetry(err) ? retry : undefined),
  }), [toast, close, show]);

  return <ToastContext.Provider value={value}>{children}</ToastContext.Provider>;
}

export function useToast() {
  const context = useContext(ToastContext);
  if (!context) {
    throw new Error("useToast must be used within a ToastProvider");
  }
  return context;
}
