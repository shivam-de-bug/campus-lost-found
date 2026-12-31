export function SkeletonCard() {
  return (
    <div className="card" style={{ pointerEvents: "none" }}>
      <div className="skeleton" style={{ height: 200, borderRadius: "var(--radius-2xl) var(--radius-2xl) 0 0" }}></div>
      <div style={{ padding: "var(--space-5)" }}>
        <div className="skeleton skeleton-text" style={{ width: "70%", marginBottom: 12 }}></div>
        <div className="skeleton skeleton-text-sm" style={{ width: "90%", marginBottom: 8 }}></div>
        <div className="skeleton skeleton-text-sm" style={{ width: "60%", marginBottom: 8 }}></div>
        <div className="skeleton skeleton-text-sm" style={{ width: "75%" }}></div>
      </div>
    </div>
  );
}

export function SkeletonRow() {
  return (
    <tr>
      <td><div className="skeleton" style={{ width: 48, height: 48, borderRadius: "var(--radius-md)" }}></div></td>
      <td><div className="skeleton skeleton-text" style={{ width: "80%" }}></div></td>
      <td><div className="skeleton skeleton-text" style={{ width: "60%" }}></div></td>
      <td><div className="skeleton skeleton-text" style={{ width: "50%" }}></div></td>
    </tr>
  );
}

export function SkeletonGrid({ count = 4 }) {
  return (
    <div className="grid grid-4">
      {Array.from({ length: count }).map((_, i) => (
        <SkeletonCard key={i} />
      ))}
    </div>
  );
}

// Mirrors ItemCard: photo, badge, title, place, date and button.
function SkeletonItemCard() {
  return (
    <div className="card item-card" aria-hidden="true">
      <div className="skeleton item-photo"></div>
      <div className="skeleton" style={{ width: 52, height: 20, borderRadius: 999, margin: "8px 0 6px" }}></div>
      <div className="skeleton" style={{ width: "80%", height: 14, marginBottom: 10 }}></div>
      <div className="skeleton" style={{ width: "55%", height: 11, marginBottom: 7 }}></div>
      <div className="skeleton" style={{ width: "62%", height: 11 }}></div>
      <div className="skeleton" style={{ height: 38, marginTop: 12, borderRadius: 10 }}></div>
    </div>
  );
}

export function SkeletonItemGrid({ count = 6 }) {
  return (
    <div className="item-grid">
      {Array.from({ length: count }).map((_, i) => (
        <SkeletonItemCard key={i} />
      ))}
    </div>
  );
}
