// Counts by name, the largest first, as labelled bars.
export default function BarList({ title, rows, total, empty, action }) {
  const largest = rows[0]?.count || 1;
  return (
    <section className="card panel">
      <div className="panel-head"><h3>{title}</h3>{action}</div>
      {rows.length === 0 ? <p className="panel-empty">{empty}</p> : (
        <ul className="bar-list">
          {rows.map(({ name, count }) => (
            <li key={name}>
              <span>{name}</span>
              <span>{count} ({Math.round((count / total) * 100)}%)</span>
              <i style={{ width: `${(count / largest) * 100}%` }} />
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
