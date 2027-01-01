import { useEffect, useRef, useState } from "react";

// A list with long names must not leave the window on the right, and starts at what is chosen
const settle = (menu) => {
  if (!menu) return;
  if (menu.getBoundingClientRect().right > document.documentElement.clientWidth - 8) Object.assign(menu.style, { left: "auto", right: 0 });
  const chosen = menu.querySelector('[aria-selected="true"]');
  if (chosen) menu.scrollTop = chosen.offsetTop - menu.clientHeight / 2;
};

// A dropdown in the style of the site. `options` are texts or { value, label, group }; a new `group` gets a heading.
// In a <Form>, `name` and `required` work as on any field. `inline`: the list opens inside the page instead of over it,
// for cards that would cut it off. `field`: as wide and high as the boxes for typing around it.
export default function CustomSelect({ value, onChange, options, placeholder = "Select...", minWidth = 138, name, required, inline, field, label }) {
  const [open, setOpen] = useState(false);
  const box = useRef(null);

  useEffect(() => {
    if (!open) return undefined;
    const onPress = (e) => { if (!box.current?.contains(e.target)) setOpen(false); };
    document.addEventListener("mousedown", onPress);
    return () => document.removeEventListener("mousedown", onPress);
  }, [open]);
  useEffect(() => { if (open && inline) box.current.querySelector(".custom-select-menu").scrollIntoView({ block: "nearest", behavior: "smooth" }); }, [open, inline]);

  const all = options.map((opt) => (typeof opt === "string" ? { value: opt, label: opt } : opt));
  const selected = all.find((opt) => opt.value === value);
  const close = () => { setOpen(false); box.current.querySelector(".custom-select-trigger").focus({ preventScroll: true }); };

  const onKeyDown = (e) => {
    if (!open) {
      if (e.key === "ArrowDown") { e.preventDefault(); setOpen(true); }
      return;
    }
    if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); close(); }
    if (e.key === "Tab") setOpen(false);
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    e.preventDefault();
    const rows = [...box.current.querySelectorAll(".custom-select-option")], now = rows.indexOf(document.activeElement);
    const next = now < 0 ? Math.max(0, all.indexOf(selected)) : now + (e.key === "ArrowDown" ? 1 : -1);
    rows[Math.min(rows.length - 1, Math.max(0, next))].focus();
  };

  return (
    <div ref={box} className={`custom-select${open ? " open" : ""}${inline ? " is-inline" : ""}${field ? " is-field" : ""}`} style={{ minWidth: field ? 0 : minWidth }} onKeyDown={onKeyDown}>
      <button type="button" onClick={() => setOpen((o) => !o)} className={`custom-select-trigger${selected ? "" : " is-empty"}`} aria-haspopup="listbox" aria-expanded={open} aria-label={label && `${label}: ${selected ? selected.label : placeholder}`}>
        <span className="truncate">{selected ? selected.label : placeholder}</span>
        <i className={`fas fa-chevron-down custom-select-chevron ${open ? "rotated" : ""}`}></i>
      </button>
      {name && <input className="custom-select-value" name={name} value={value} onChange={() => {}} required={required} tabIndex={-1} aria-hidden="true" autoComplete="off" />}

      {open && (
        <div
          ref={settle}
          className="custom-select-menu"
          role="listbox"
          onWheel={(e) => e.stopPropagation()}
        >
          {all.flatMap((opt, i) => {
            const isSelected = opt.value === value;
            return [
              opt.group && opt.group !== all[i - 1]?.group && <div key={`group ${opt.group}`} role="presentation" className="custom-select-group">{opt.group}</div>,
              <button key={opt.value} type="button" role="option" aria-selected={isSelected} onClick={() => { onChange(opt.value); close(); }} className={`custom-select-option ${isSelected ? "selected" : ""}`}>
                <span>{opt.label}</span>
                {isSelected && <i className="fas fa-check custom-select-check"></i>}
              </button>,
            ];
          })}
        </div>
      )}
    </div>
  );
}
