import { comingForMe, notHandedIn } from "./handIn";
import { MAIN_DESK, placeIdOf, placeName } from "./places";

const isMine = (item, email) => Boolean(email) && (item.reported_by || "").trim().toLowerCase() === email;
const nameOf = (item) => { const text = item.item_name || item.description || ""; return text && text.length <= 40 ? text : item.category && item.category !== "Others" ? `Your item (${item.category})` : "Your item"; };
export const visitedOf = (item) => (item.visited || "").split(",").filter((id) => placeName(id));

// What is open for this person, the most urgent first: [{ id, kind, item, title, text, place, from, match }].
// kind: ready to collect, match for a lost report, hand in, coming (approved but not at the desk) or searching.
export function yourItems(items, email, notifications) {
  const all = { ready: [], match: [], handin: [], coming: [], searching: [] };
  const add = (kind, item, more) => all[kind].push({ id: item.filename, kind, item, ...more });
  for (const item of items) {
    if (item.pickup) add("ready", item, { title: `${nameOf(item)} is ready`, text: `Collect it from ${item.pickup.place}. Your code is ${item.pickup.code}` });
    else if (comingForMe(item)) add("coming", item, { title: `${nameOf(item)} is yours`, text: "Its finder still has to hand it in. We'll tell you when it is there" });
    else if (isMine(item, email) && notHandedIn(item)) add("handin", item, { title: `Hand in: ${nameOf(item)}`, text: item.status === "ready" ? `Its owner is waiting. Take it to the ${MAIN_DESK}` : `Take it to the ${MAIN_DESK}`, from: placeIdOf(item) });
    else if (isMine(item, email) && item.status === "lost") {
      const alert = notifications.find((n) => n.lost_filename === item.filename && n.found_filename && /match/i.test(n.title || "") && items.some((i) => i.filename === n.found_filename && (i.status || "held") === "held"));
      const places = [...new Set([placeIdOf(item), ...visitedOf(item)])].map(placeName).filter(Boolean);
      if (alert) add("match", item, { title: nameOf(item), text: "We found something similar. Is it yours?", match: items.find((i) => i.filename === alert.found_filename) });
      else add("searching", item, { title: nameOf(item), text: places.length ? `Still searching: ${places.join(", ")}` : "Still searching" });
    }
  }
  return Object.values(all).flatMap((own) => own.sort((a, b) => (b.item.timestamp || 0) - (a.item.timestamp || 0)));
}

// Where this person's item was lost, found and waits, as place ids. Only after their claim was approved.
// The lost report is the one an alert joined to this item, or else the only one of the same kind.
export function journeyOf(item, items, email, notifications) {
  if (!item?.claimed_by_me || !["ready", "claimed"].includes(item.status)) return null;
  const own = items.filter((i) => isMine(i, email) && ["lost", "resolved"].includes(i.status));
  const joined = notifications.find((n) => n.found_filename === item.filename && own.some((i) => i.filename === n.lost_filename));
  const alike = own.filter((i) => i.category && i.category !== "Others" && i.category === item.category);
  const report = joined ? own.find((i) => i.filename === joined.lost_filename) : alike.length === 1 ? alike[0] : null;
  return { lost: report && placeIdOf(report), found: placeIdOf(item), desk: item.pickup?.place || null };
}
