import { createContext, useContext, useEffect, useRef, useState } from "react";

const Notes = createContext({});
const Complete = createContext(true);

const tooShort = (el) => {
  // Spaces alone, or fewer letters than asked for, count as missing too
  const text = typeof el.value === "string" ? el.value.trim() : "";
  return el.required && el.type !== "checkbox" && text.length < Math.max(1, el.minLength || 0);
};

const isMissing = (el) => {
  if (!el.willValidate) return false;
  if (!el.validity.valid) return true;
  if (tooShort(el)) {
    el.setCustomValidity("missing");
    return true;
  }
  return false;
};

// A saved password the browser filled in: its text stays hidden from the page until the first click
const isAutofilled = (el) => {
  try { return el.matches(":autofill"); } catch { return false; }
};
const isFilledIn = (el) => {
  const { valid, customError } = el.validity;
  return !el.willValidate || isAutofilled(el) || ((valid || customError) && !tooShort(el));
};

// A form whose <SubmitButton> works once every required field is filled in. A field left half
// filled gets a red outline and shows its <FieldNote>.
// Fields use the usual "required", and need a "name".
export default function Form({ onSubmit, children, ...props }) {
  const [notes, setNotes] = useState({});
  const [complete, setComplete] = useState(false);
  const form = useRef(null);

  const check = () => setComplete([...form.current.elements].filter((el) => el.name).every(isFilledIn));
  useEffect(check); // after every change, as fields can also come, go or be filled in by the page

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
    check();
  };

  const onBlur = ({ target: el, relatedTarget }) => {
    if (!el.name || !el.value || ["checkbox", "file"].includes(el.type)) return;
    if (relatedTarget?.closest("button")) return; // a note appearing now would move the button being pressed
    if (!isMissing(el)) return;
    el.setAttribute("aria-invalid", "true");
    el.setAttribute("aria-describedby", `note-${el.name}`);
    setNotes((all) => ({ ...all, [el.name]: true }));
  };

  return (
    <form ref={form} noValidate onSubmit={submit} onInput={onInput} onBlur={onBlur} onAnimationStart={(e) => { if (e.animationName === "autofilled") check(); }} {...props}>
      <Complete.Provider value={complete}>
        <Notes.Provider value={notes}>{children}</Notes.Provider>
      </Complete.Provider>
    </form>
  );
}

// The button that sends a <Form>: off until everything required is filled in.
export function SubmitButton({ disabled, children, ...props }) {
  const complete = useContext(Complete);
  return <button type="submit" {...props} disabled={disabled || !complete}>{children}</button>;
}

// Goes right after its field, or after the label around it.
export function FieldNote({ name, children }) {
  return useContext(Notes)[name] ? <span id={`note-${name}`} className="field-note">{children}</span> : null;
}
