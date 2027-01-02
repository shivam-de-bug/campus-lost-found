import { useEffect, useSyncExternalStore } from "react";
import API from "../api/apiClient";
import { placeName } from "./places";

// What the signed-in person wants to hear about ("a wallet", "anything from the Library"), shared by all parts of the page.
// `list` is null until it is known, and stays so with a server that does not have this yet.
const NOTHING = { who: null, list: null, most: 5 };
let now = NOTHING;
const listeners = new Set();
const set = (next) => { now = next; listeners.forEach((f) => f()); };
const subscribe = (f) => { listeners.add(f); return () => listeners.delete(f); };
const me = () => API.getCurrentUser()?.email || "";

const load = () => {
  const who = me();
  if (now.who === who) return;
  set({ ...NOTHING, who });
  API.getWatches().then(({ watches, most }) => { if (now.who === who) set({ who, list: watches, most }); }).catch(() => { if (now.who === who) set(NOTHING); });
};

export const addWatch = async (watch) => {
  const { id } = await API.addWatch(watch);
  if (!now.list.some((w) => w.id === id)) set({ ...now, list: [...now.list, { ...watch, id }] });
};
export const removeWatch = async (id) => {
  await API.removeWatch(id);
  set({ ...now, list: now.list.filter((w) => w.id !== id) });
};

const nameOf = (id) => placeName(id) || "a place no longer on the map"; // such as a gate that was closed
export const watchName = ({ what, place_id: place }) => (!place ? what : what ? `${what}, ${nameOf(place)}` : `Anything from ${nameOf(place)}`);

export default function useWatches() {
  useEffect(load, []);
  return useSyncExternalStore(subscribe, () => now);
}
