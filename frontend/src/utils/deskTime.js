const DAY = 86400;
const REMOVED_AFTER_DAYS = 30; // the server deletes unclaimed items after this
const RESTORED_STAYS_DAYS = 7; // at least, after an admin brought it back from the deleted ones
const WARN_DAYS = 7;

export const daysWaiting = (item, now) => Math.max(0, Math.floor((now - item.timestamp) / DAY));

// Days until an unclaimed item is deleted, or null while that is still far away.
export const daysUntilRemoval = (item, now) => {
  const since = item.held_since || item.timestamp; // it may have gone back to the desk later
  if (!since) return null;
  const leftOf = (days, from) => days - Math.max(0, Math.floor((now - from) / DAY));
  const left = Math.max(leftOf(REMOVED_AFTER_DAYS, since), item.restored_at ? leftOf(RESTORED_STAYS_DAYS, item.restored_at) : -Infinity);
  return left <= WARN_DAYS ? left : null;
};

export const formatDay = (seconds) =>
  new Date(seconds * 1000).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" });
export const formatDayTime = (seconds) =>
  `${formatDay(seconds)}, ${new Date(seconds * 1000).toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit" })}`;
