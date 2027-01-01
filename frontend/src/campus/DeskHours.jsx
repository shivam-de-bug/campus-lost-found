import { useState } from "react";
import API from "../api/apiClient";
import { useToast } from "../components/ToastContext";
import { DAYS, hoursText, isOpen } from "./openingHours";
import { places } from "./places";

const DESKS = places.filter((p) => p.collection).map((p) => p.id);

function HoursForm({ place, own, onSaved, onClose }) {
  const toast = useToast();
  const [form, setForm] = useState(own || { days: "01234", opens: "09:00", closes: "18:00" });
  const [all, setAll] = useState(false);
  const [saving, setSaving] = useState(false);
  const turn = (d) => setForm((f) => ({ ...f, days: [0, 1, 2, 3, 4, 5, 6].filter((n) => (n === d) !== f.days.includes(n)).join("") }));
  const save = async (days) => {
    setSaving(true);
    try {
      onSaved(await API.setDeskHours({ ...form, days, places: all ? DESKS : [place.id] }));
      toast.success(days ? "Opening hours saved" : "Opening hours removed");
      onClose();
    } catch (err) {
      toast.failed("Could not save the opening hours", err);
      setSaving(false);
    }
  };
  return (
    <form className="cm-hours-form" onSubmit={(e) => { e.preventDefault(); save(form.days); }}>
      <div className="cm-days" role="group" aria-label="Open on">
        {DAYS.map((day, d) => <button key={day} type="button" aria-pressed={form.days.includes(d)} aria-label={day} onClick={() => turn(d)}>{day.slice(0, 2)}</button>)}
      </div>
      <div className="cm-times">
        <label>Opens<input type="time" required value={form.opens} onChange={(e) => setForm({ ...form, opens: e.target.value })} /></label>
        <label>Closes<input type="time" required value={form.closes} onChange={(e) => setForm({ ...form, closes: e.target.value })} /></label>
      </div>
      {form.opens === form.closes && <p>The same time twice means open all day.</p>}
      <label className="cm-all"><input type="checkbox" checked={all} onChange={(e) => setAll(e.target.checked)} />Same hours for every collection point</label>
      <div className="cm-form-end">
        {own && <button type="button" className="line-btn" disabled={saving} onClick={() => save("")}>Remove</button>}
        <button type="button" className="soft-btn" onClick={onClose}>Cancel</button>
        <button type="submit" className="btn-primary" disabled={saving || !form.days || !form.opens || !form.closes}>{saving ? "Saving..." : "Save"}</button>
      </div>
    </form>
  );
}

// When the collection point of a place is open. Admins can set it.
export default function DeskHours({ place, hours, onHours, admin }) {
  const [editing, setEditing] = useState(false);
  const own = hours[place.id], open = own && isOpen(own);
  if (editing) return <HoursForm place={place} own={own} onSaved={onHours} onClose={() => setEditing(false)} />;
  if (!own && !admin) return null;
  return (
    <div className="cm-hours">
      {own ? <p><b className={open ? "is-open" : ""}>{open ? "Open now" : "Closed now"}</b>{hoursText(own)}</p> : <p>No opening hours yet</p>}
      {admin && <button type="button" onClick={() => setEditing(true)}>{own ? "Change" : "Set hours"}</button>}
    </div>
  );
}
