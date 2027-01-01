// Where an item was lost, where it was found and where it waits, as far as that is known
import { placeById } from "./places";

const WHAT = { lost: "Lost here", found: "Found here", at: "Waits for you here" };

// The stops in their order: [{ id, what: [words] }]. A place that comes twice in a row is one stop. Null if there are none.
export function journeyStops(journey) {
  const stops = [];
  for (const step of ["lost", "found", "at"]) {
    const id = journey?.[step];
    if (!placeById.has(id)) continue;
    const last = stops.at(-1);
    if (last?.id === id) last.what.push(WHAT[step]); else stops.push({ id, what: [WHAT[step]] });
  }
  return stops.length ? stops : null;
}
