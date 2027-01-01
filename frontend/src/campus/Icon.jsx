export const Icon = ({ d }) => (
  <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={d} /></svg>
);

export const CloseButton = ({ onClick }) => <button type="button" className="cm-icon-btn" onClick={onClick} aria-label="Close"><Icon d="M6 6l12 12M18 6L6 18" /></button>;

// What stands beside a name: a number of items, or a collection point that is open, closed or has no hours
export const DESK = "M-5 -1.5 0 -4.5 5 -1.5V4.5H-5ZM-5 -1.5 0 1 5 -1.5M0 1V4.5";
export const Tag = ({ value }) => (typeof value === "number" ? <b>{value}</b>
  : <b className={`cm-desk is-${value}`}><svg viewBox="-7 -7 14 14" width="12" height="12" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round"><path d={DESK} /></svg></b>);

// What marks a gate or a parking place on both maps
export const PinMark = ({ kind }) => kind === "gate"
  ? <path d="M-4 4.5V-1.5A4 4 0 0 1 4 -1.5V4.5M-5.5 4.5H5.5M0 -5V4.5" fill="none" stroke="#fff" strokeWidth="1.5" strokeLinecap="round" />
  : <text dy="4" textAnchor="middle">P</text>;
