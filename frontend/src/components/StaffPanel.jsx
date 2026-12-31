import { useEffect, useState } from "react";
import API from "../api/apiClient";
import ConfirmModal from "./ConfirmModal";
import { useToast } from "./ToastContext";

const EMPTY = { name: "", email: "", role: "guard" };
const ROLE_LABEL = { guard: "Guard", admin: "Admin" };

// Admins add guards and admins by email; they sign in with that Google account.
export default function StaffPanel() {
  const toast = useToast();
  const myEmail = API.getCurrentUser()?.email;
  const [staff, setStaff] = useState(null);
  const [loadError, setLoadError] = useState("");
  const [form, setForm] = useState(EMPTY);
  const [formError, setFormError] = useState("");
  const [busy, setBusy] = useState(false);
  const [removing, setRemoving] = useState(null);

  const load = () =>
    API.getStaff()
      .then((data) => {
        setStaff(data.staff);
        setLoadError("");
      })
      .catch((err) => setLoadError(err.message));

  useEffect(() => {
    load();
  }, []);

  const change = (field) => (e) => {
    setFormError("");
    setForm((f) => ({ ...f, [field]: e.target.value }));
  };

  const add = async (e) => {
    e.preventDefault();
    setBusy(true);
    setFormError("");
    try {
      const { staff: added } = await API.addStaff(form);
      toast.success(`${added.name} added as ${ROLE_LABEL[added.role].toLowerCase()}`);
      setForm(EMPTY);
      await load();
    } catch (err) {
      setFormError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const remove = async (person) => {
    setRemoving(null);
    setFormError("");
    setBusy(true);
    try {
      await API.removeStaff(person.id);
      toast.success(`${person.name} removed`);
    } catch (err) {
      toast.error(err.message);
    } finally {
      await load();
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6 animate-slide-up">
      <div>
        <h2 className="page-title">Staff</h2>
        <p style={{ color: "var(--text-muted)", fontSize: "0.84rem", margin: "4px 0 0" }}>
          Add or remove guards and admins. They sign in with Google, using the address you add here.
        </p>
      </div>

      <form className="card staff-form" onSubmit={add}>
        <label>
          <span>Name</span>
          <input type="text" value={form.name} onChange={change("name")} placeholder="Full name" maxLength={80} autoComplete="off" required />
        </label>
        <label>
          <span>Gmail address</span>
          <input type="email" value={form.email} onChange={change("email")} placeholder="name@gmail.com" autoComplete="off" required />
        </label>
        <label className="staff-form-role">
          <span>Role</span>
          <select value={form.role} onChange={change("role")}>
            <option value="guard">Guard</option>
            <option value="admin">Admin</option>
          </select>
        </label>
        <button type="submit" className="btn-primary" disabled={busy}>
          Add {ROLE_LABEL[form.role].toLowerCase()}
        </button>
        {formError && <p role="alert" className="staff-error">{formError}</p>}
      </form>

      <div className="card staff-list">
        {loadError && (
          <div className="staff-row">
            <p role="alert" className="staff-error">{loadError}</p>
            <button type="button" className="btn-secondary" onClick={load}>Try again</button>
          </div>
        )}
        {!staff && !loadError && <p className="staff-row">Loading staff…</p>}
        {["admin", "guard"].map((role) => {
          const people = (staff || []).filter((p) => p.role === role);
          return staff && (
            <section key={role}>
              <h3>{role === "admin" ? "Admins" : "Guards"} ({people.length})</h3>
              {people.length === 0 && <p className="staff-row staff-email">No guards yet. Add one above.</p>}
              {people.map((p) => (
                <div key={p.id} className="staff-row">
                  <div style={{ minWidth: 0, flex: 1 }}>
                    <div className="staff-name">{p.name}</div>
                    <div className="staff-email">{p.email}</div>
                  </div>
                  {p.email === myEmail ? (
                    <span className="staff-email">You</span>
                  ) : (
                    <button type="button" className="btn-secondary staff-remove" disabled={busy} onClick={() => setRemoving(p)} aria-label={`Remove ${p.name}`}>
                      Remove
                    </button>
                  )}
                </div>
              ))}
            </section>
          );
        })}
      </div>

      {removing && (
        <ConfirmModal
          title={`Remove ${removing.name}?`}
          message={`${removing.email} will be signed out and lose ${ROLE_LABEL[removing.role].toLowerCase()} access right away. Items they reported stay.`}
          confirmLabel="Remove"
          danger
          onCancel={() => setRemoving(null)}
          onConfirm={() => remove(removing)}
        />
      )}
    </div>
  );
}
