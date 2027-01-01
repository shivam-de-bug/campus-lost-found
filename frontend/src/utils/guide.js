import API from "../api/apiClient";

// Whether this person has seen how the site works, on this device
const key = () => `guide_seen_${(API.getCurrentUser()?.email || "").toLowerCase()}`;
const inThisVisit = new Set(); // where the browser stores nothing, once per visit

export const guideSeen = () => {
  try { return inThisVisit.has(key()) || Boolean(localStorage.getItem(key())); } catch { return inThisVisit.has(key()); }
};
export const rememberGuide = () => {
  inThisVisit.add(key());
  try { localStorage.setItem(key(), "1"); } catch { /* asked again at the next visit */ }
};
