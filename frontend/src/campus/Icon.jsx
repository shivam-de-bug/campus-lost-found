export const Icon = ({ d }) => (
  <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={d} /></svg>
);

// What marks a gate or a parking place on both maps
export const PinMark = ({ kind }) => kind === "gate"
  ? <path d="M-4 4.5V-1.5A4 4 0 0 1 4 -1.5V4.5M-5.5 4.5H5.5M0 -5V4.5" fill="none" stroke="#fff" strokeWidth="1.5" strokeLinecap="round" />
  : <text dy="4" textAnchor="middle">P</text>;
