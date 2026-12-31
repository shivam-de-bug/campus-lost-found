import { createContext, useContext, useState } from "react";

const Notes = createContext({});

const isMissing = (el) => {
  if (!el.willValidate) return false;
  if (!el.validity.valid) return true;
  const text = typeof el.value === "string" ? el.value.trim() : "";
  // Spaces alone, or fewer letters than asked for, count as missing too
  if (el.required && el.type !== "checkbox" && text.length < Math.max(1, el.minLength || 0)) {
    el.setCustomValidity("missing");
    return true;
  }
  return false;
};

// A form that shows what is missing next to each field: a red outline and its <FieldNote>.
// Fields use the usual "required", and need a "name".
export default function Form({ onSubmit, children, ...props }) {
  const [notes, setNotes] = useState({});

  const submit = (e) => {
    e.preventDefault();
    const fields = [...e.currentTarget.elements].filter((el) => el.name);
    fields.forEach((el) => {
      el.setCustomValidity("");
      el.removeAttribute("aria-invalid");
      el.removeAttribute("aria-describedby");
    });
    const missing = fields.filter(isMissing);
    missing.forEach((el) => {
      el.setAttribute("aria-invalid", "true");
      el.setAttribute("aria-describedby", `note-${el.name}`);
    });
    setNotes(Object.fromEntries(missing.map((el) => [el.name, true])));
    if (!missing.length) return onSubmit(e);
    const first = missing[0];
    first.focus({ preventScroll: true });
    (first.offsetParent ? first : first.closest("label"))?.scrollIntoView({ block: "center", behavior: "smooth" });
  };

  // The note itself hides through CSS once the field is filled in
  const onInput = (e) => {
    e.target.setCustomValidity?.("");
    if (e.target.validity?.valid) e.target.removeAttribute("aria-invalid");
  };

  return (
    <form noValidate onSubmit={submit} onInput={onInput} {...props}>
      <Notes.Provider value={notes}>{children}</Notes.Provider>
    </form>
  );
}

// Goes right after its field, or after the label around it.
export function FieldNote({ name, children }) {
  return useContext(Notes)[name] ? <span id={`note-${name}`} className="field-note">{children}</span> : null;
}
