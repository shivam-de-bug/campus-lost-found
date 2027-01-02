import { floorName, shortFloor } from "../utils/floors";

// One button for each floor, with the number of items on it
export function FloorChips({ levels, lowest = 0, value, counts, onChange }) {
  return (
    <div className="cm-floors" role="group" aria-label="Floor">
      {Array.from({ length: levels - lowest }, (_, i) => i + lowest).map((n) => (
        <button key={n} type="button" aria-pressed={value === n} aria-label={floorName(n)} onClick={() => onChange(value === n ? null : n)}>
          {shortFloor(n)}{counts?.get(n) > 0 && <b>{counts.get(n)}</b>}
        </button>
      ))}
    </div>
  );
}
