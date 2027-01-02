// Whether the still part of the 3D map is drawn from a kept picture (see Painter). Whoever changes something there says so.
export const stillness = { isKept: false, changes: 0 };
export function isChanged() { stillness.changes += 1; }
