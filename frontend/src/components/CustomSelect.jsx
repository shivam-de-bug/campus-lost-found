import { useState, useRef, useEffect } from "react";

// A list with long names must not leave the window on the right
const keepInside = (menu) => {
  if (menu && menu.getBoundingClientRect().right > document.documentElement.clientWidth - 8) Object.assign(menu.style, { left: "auto", right: 0 });
};

export default function CustomSelect({ value, onChange, options, placeholder = "Select...", minWidth = 138 }) {
  const [open, setOpen] = useState(false);
  const containerRef = useRef(null);

  useEffect(() => {
    if (!open) return;
    const handleClickOutside = (e) => {
      if (containerRef.current && !containerRef.current.contains(e.target)) {
        setOpen(false);
      }
    };
    const handleKeyDown = (e) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", handleClickOutside);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("mousedown", handleClickOutside);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [open]);

  const normalized = options.map((opt) =>
    typeof opt === "string" ? { value: opt, label: opt } : opt
  );
  const selected = normalized.find((opt) => opt.value === value);

  return (
    <div ref={containerRef} className={`custom-select ${open ? "open" : ""}`} style={{ minWidth }}>
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="custom-select-trigger"
        aria-haspopup="listbox"
        aria-expanded={open}
      >
        <span className="truncate">{selected ? selected.label : placeholder}</span>
        <i className={`fas fa-chevron-down custom-select-chevron ${open ? "rotated" : ""}`}></i>
      </button>

      {open && (
        <div
          ref={keepInside}
          className="custom-select-menu"
          role="listbox"
          onWheel={(e) => {
            const el = e.currentTarget;
            const canScroll = el.scrollHeight > el.clientHeight;
            const atTop = el.scrollTop <= 0 && e.deltaY < 0;
            const atBottom = el.scrollTop + el.clientHeight >= el.scrollHeight - 1 && e.deltaY > 0;
            if (!canScroll || atTop || atBottom) {
              e.preventDefault();
            }
            e.stopPropagation();
          }}
        >
          {normalized.map((opt) => {
            const isSelected = opt.value === value;
            return (
              <button
                key={opt.value}
                type="button"
                role="option"
                aria-selected={isSelected}
                onClick={() => {
                  onChange(opt.value);
                  setOpen(false);
                }}
                className={`custom-select-option ${isSelected ? "selected" : ""}`}
              >
                <span style={{ whiteSpace: "nowrap" }}>{opt.label}</span>
                {isSelected && <i className="fas fa-check custom-select-check"></i>}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
