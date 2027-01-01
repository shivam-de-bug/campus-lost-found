import { isAtPlace } from "./places";

export const CATEGORIES = ["Electronics", "Bottles", "ID Cards", "Bags", "Books", "Accessories", "Others"];
export const NO_FILTERS = { query: "", category: "All", location: "All" };

// `extra` adds more texts to search, such as who collected the item.
export const matchesFilters = (item, { query, category, location }, extra = []) => {
  const q = query.trim().toLowerCase();
  return (!q || [item.description, item.location, item.category, ...extra].some((text) => (text || "").toLowerCase().includes(q)))
    && (category === "All" || (item.category || "Others") === category)
    && (location === "All" || isAtPlace(item, location));
};
