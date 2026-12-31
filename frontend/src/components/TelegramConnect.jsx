import { useEffect, useState } from "react";
import API from "../api/apiClient";

// Connects the signed-in account to a Telegram chat with a one-time code.
export default function TelegramConnect() {
  const [status, setStatus] = useState(null);
  const [link, setLink] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const connected = Boolean(status?.connected);

  useEffect(() => {
    API.getTelegramLink().then(setStatus).catch(() => setStatus(null));
  }, []);

  // While a code is showing, notice when the bot has accepted it, and drop it when it expires.
  useEffect(() => {
    if (!link) return undefined;
    const poll = setInterval(async () => {
      const next = await API.getTelegramLink().catch(() => null);
      if (next?.connected) {
        setStatus(next);
        setLink(null);
      }
    }, 4000);
    const expiry = setTimeout(() => {
      setLink(null);
      setError("That code expired. Get a new one to connect.");
    }, link.expires_in * 1000);
    return () => {
      clearInterval(poll);
      clearTimeout(expiry);
    };
  }, [link]);

  const run = async (action) => {
    setBusy(true);
    setError("");
    try {
      await action();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const connect = () => run(async () => setLink(await API.createTelegramLink()));
  const disconnect = () =>
    run(async () => {
      await API.removeTelegramLink();
      setStatus((s) => ({ ...s, connected: false }));
    });

  if (!status?.configured) return null;

  return (
    <div className="card mb-3" style={{ borderRadius: 16, padding: "14px 16px" }}>
      <div className="flex items-center justify-between gap-3 flex-wrap">
        <div style={{ flex: "1 1 220px", minWidth: 0 }}>
          <h3 style={{ margin: 0, fontSize: "0.95rem", fontWeight: 700, color: "#0f172a" }}>Telegram</h3>
          <p style={{ margin: "4px 0 0", fontSize: "0.82rem", color: "#475569" }}>
            {connected
              ? "Connected. Alerts are also sent to your Telegram chat."
              : "Get alerts, report and search items from Telegram."}
          </p>
        </div>
        {connected ? (
          <button type="button" className="btn-secondary" disabled={busy} onClick={disconnect} style={{ padding: "8px 14px", fontSize: "0.8rem" }}>
            Disconnect
          </button>
        ) : (
          <button type="button" className={link ? "btn-secondary" : "btn-primary"} disabled={busy} onClick={connect} style={{ padding: "8px 14px", fontSize: "0.8rem" }}>
            {link ? "New code" : "Connect Telegram"}
          </button>
        )}
      </div>

      {link && !connected && (
        <div style={{ marginTop: 14, paddingTop: 14, borderTop: "1px solid var(--border)", fontSize: "0.84rem", color: "#334155" }}>
          {link.url && (
            <a href={link.url} target="_blank" rel="noopener noreferrer" className="btn-primary" style={{ padding: "8px 14px", fontSize: "0.8rem", textDecoration: "none" }}>
              Open Telegram and tap Start
            </a>
          )}
          <p style={{ margin: link.url ? "12px 0 0" : 0 }}>
            {link.url ? "Or send this to the bot: " : "Send this to the 404 Found bot: "}
            <code style={{ fontWeight: 700, color: "#0f172a", userSelect: "all", overflowWrap: "anywhere" }}>/link {link.code}</code>
          </p>
          <p style={{ margin: "6px 0 0", fontSize: "0.78rem", color: "#5f6b7a" }}>
            Works once, for 10 minutes. Don&apos;t share it: it connects a chat to your account.
          </p>
        </div>
      )}
      {error && <p role="alert" style={{ margin: "10px 0 0", fontSize: "0.82rem", color: "#b91c1c" }}>{error}</p>}
    </div>
  );
}
