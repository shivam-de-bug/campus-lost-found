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

// Mirrors ItemCard: 145px image area, title, two info rows and the claim button.
export function SkeletonItemCard({ showAction = true }) {
  return (
    <div className="card" style={{ display: "flex", flexDirection: "column", justifyContent: "space-between", height: "100%", pointerEvents: "none" }}>
      <div>
        <div className="skeleton" style={{ height: 145, borderRadius: 0 }}></div>
        <div style={{ padding: "12px 14px" }}>
          <div className="skeleton skeleton-text" style={{ width: "70%", height: 13, marginBottom: 10 }}></div>
          <div className="skeleton skeleton-text-sm" style={{ width: "80%", height: 10, marginBottom: 8 }}></div>
          <div className="skeleton skeleton-text-sm" style={{ width: "60%", height: 10 }}></div>
        </div>
      </div>
      {showAction && (
        <div style={{ padding: "0 14px 12px" }}>
          <div className="skeleton" style={{ height: 34, borderRadius: "var(--radius-md)" }}></div>
        </div>
      )}
    </div>
  );
}

export function SkeletonItemGrid({ count = 6 }) {
  return (
    <div className="grid gap-3" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(215px, 1fr))" }}>
      {Array.from({ length: count }).map((_, i) => (
        <SkeletonItemCard key={i} />
      ))}
    </div>
  );
}
