import { Suspense } from "react";
import Optional from "./Optional";

// A part that comes on its own (see utils/later.js): its outline until it is here, and a way out if it cannot be loaded
export default function Later({ children }) {
  return (
    <Optional instead={(
      <div className="card part-failed">
        <p>This part could not be loaded. Check your connection.</p>
        <button type="button" className="btn-secondary" onClick={() => window.location.reload()}>Try again</button>
      </div>
    )}>
      <Suspense fallback={<div className="part-waits" aria-hidden="true"><div className="skeleton" /><div className="skeleton" /><div className="skeleton" /></div>}>{children}</Suspense>
    </Optional>
  );
}
