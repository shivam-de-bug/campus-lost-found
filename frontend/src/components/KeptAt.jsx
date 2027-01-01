import { useState } from "react";
import { PencilIcon } from "./Icons";

export function PlacePicks({ places, value, onPick }) {
  const others = places.filter((p) => p !== value);
  return others.length > 0 && (
    <div className="place-picks">
      {others.map((p) => <button key={p} type="button" className="soft-btn" onClick={() => onPick(p)}>{p}</button>)}
    </div>
  );
}

// Where staff keep an item, with a small form to change it. onSave returns whether it was saved.
export default function KeptAt({ value, places, onSave }) {
  const [draft, setDraft] = useState(null); // null = only showing it
  const [saving, setSaving] = useState(false);

  const save = async (e) => {
    e.preventDefault();
    setSaving(true);
    if (await onSave(draft.trim())) setDraft(null);
    setSaving(false);
  };

  if (draft === null) {
    return (
      <div className="kept-at">
        <p><span>Kept at</span>{value || "Not set"}</p>
        <button type="button" className="line-btn" onClick={() => setDraft(value || "")}><PencilIcon size={15} />{value ? "Change" : "Add"}</button>
      </div>
    );
  }
  return (
    <form className="kept-at is-open" onSubmit={save}>
      <label>Where is it kept?
        <input type="text" value={draft} maxLength={80} placeholder="E.g., Student Centre, shelf B" autoFocus onChange={(e) => setDraft(e.target.value)} />
      </label>
      <PlacePicks places={places} value={draft} onPick={setDraft} />
      <div>
        <button type="button" className="line-btn" onClick={() => setDraft(null)}>Cancel</button>
        <button type="submit" className="btn-primary" disabled={saving || draft.trim() === (value || "")}>{saving ? "Saving..." : "Save"}</button>
      </div>
    </form>
  );
}
