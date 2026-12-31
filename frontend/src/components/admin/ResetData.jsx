import { useState } from "react";

// Erases everything but the accounts. The button works once RESET is typed.
export default function ResetData({ busy, onReset }) {
  const [phrase, setPhrase] = useState("");
  const submit = async (e) => {
    e.preventDefault();
    if (await onReset()) setPhrase("");
  };
  return (
    <form className="card panel reset-data" onSubmit={submit}>
      <div className="panel-head"><h3>Delete all data</h3></div>
      <p>Clears all items, claims, disputes, chats, alerts, QR tags and the text records of erased items. Accounts are kept. This cannot be undone.</p>
      <div>
        <input type="text" autoComplete="off" placeholder="Type RESET to confirm" aria-label="Type RESET to confirm" value={phrase} onChange={(e) => setPhrase(e.target.value)} />
        <button type="submit" className="line-btn is-danger" disabled={phrase !== "RESET" || busy}>Delete all data</button>
      </div>
    </form>
  );
}
