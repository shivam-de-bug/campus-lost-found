import { useState } from "react";
import CustomSelect from "./CustomSelect";
import { createPortal } from "react-dom";
import API from "../api/apiClient";
import { useToast } from "./ToastContext";
import { useBackCloses } from "../utils/back";
import Form, { FieldNote, SubmitButton } from "./Form";
import PlaceInput from "./PlaceInput";

const CATEGORIES = ["Electronics", "Bottles", "ID Cards", "Bags", "Books", "Accessories", "Others"];

// Corrects the words of a report: the user's own open one, or any for staff. The photo stays as it is.
export default function EditReportModal({ item, onClose, onSaved, staff = false }) {
  const toast = useToast();
  useBackCloses(onClose);
  const lost = item.status === "lost";
  const [form, setForm] = useState({
    description: item.description || "",
    location: item.location || "",
    category: CATEGORIES.includes(item.category) ? item.category : "",
    contact: item.contact || "",
    time_window: item.time_window || "",
    spot: item.spot || "",
  });
  const [saving, setSaving] = useState(false);
  const field = (name) => ({
    name,
    value: form[name],
    onChange: (e) => setForm((prev) => ({ ...prev, [name]: e.target.value })),
  });

  const save = async (e) => {
    e.preventDefault();
    setSaving(true);
    try {
      await API.editReport(item.filename, form);
      toast.success(staff ? "Details updated" : "Report updated");
      onSaved(form);
    } catch (err) {
      toast.failed("Could not save the changes", err);
      setSaving(false);
    }
  };

  return createPortal(
    <div className="modal-overlay" onClick={onClose}>
      <Form
        className="edit-report"
        role="dialog"
        aria-modal="true"
        aria-label="Edit report"
        onSubmit={save}
        onClick={(e) => e.stopPropagation()}
        onKeyDown={(e) => { if (e.key === "Escape") onClose(); }}
      >
        <div className="edit-report-top">
          <h3>{staff ? "Edit details" : "Edit report"}</h3>
          <button type="button" className="details-close" onClick={onClose} aria-label="Close"><i className="fas fa-times"></i></button>
        </div>
        <label>Description<textarea {...field("description")} rows={3} maxLength={1000} required autoFocus /><FieldNote name="description">Describe the item</FieldNote></label>
        <label>{staff ? "Location" : lost ? "Where you lost it" : "Where you found it"}<PlaceInput name="location" value={form.location} spot={form.spot} onChange={(location, spot) => setForm((prev) => ({ ...prev, location, spot }))} maxLength={200} required /><FieldNote name="location">Enter the place</FieldNote></label>
        <label>Category
          <CustomSelect field inline name="category" required label="Category" placeholder="Select category" value={form.category} onChange={(category) => setForm((prev) => ({ ...prev, category }))} options={CATEGORIES} />
          <FieldNote name="category">Choose a category</FieldNote>
        </label>
        {lost && <label>{staff ? "Time window (optional)" : "When you lost it (optional)"}<input type="text" {...field("time_window")} maxLength={200} placeholder="E.g., Today 10:00 AM - 12:30 PM" /></label>}
        <label>Contact<input type="text" {...field("contact")} maxLength={200} required /><FieldNote name="contact">Enter your phone number or email</FieldNote></label>
        {!staff && <p>To change the photo, remove this report and make a new one.</p>}
        <div className="edit-report-buttons">
          <button type="button" className="btn-secondary" onClick={onClose}>Cancel</button>
          <SubmitButton className="btn-primary" disabled={saving}>{saving ? "Saving..." : "Save changes"}</SubmitButton>
        </div>
      </Form>
    </div>,
    document.body
  );
}
