import { useState } from "react";
import CustomSelect from "../CustomSelect";
import { useLanguage } from "../LanguageContext";
import { SearchIcon, SlidersIcon } from "../Icons";
import { formatLocation } from "../../utils/formatLocation";

const CATEGORIES = ["Electronics", "Bottles", "ID Cards", "Bags", "Books", "Accessories", "Others"];

// Search with category and place. On phones the two lists open with the filter button.
// `filters` is { query, category, location }; children are extra lists.
export default function ItemFilters({ filters, onChange, locations, placeholder, activeCount = 0, children }) {
  const { t } = useLanguage();
  const [open, setOpen] = useState(false);
  const set = (key) => (value) => onChange({ ...filters, [key]: value });
  const active = activeCount + [filters.category, filters.location].filter((v) => v !== "All").length;

  return (
    <div className={`desk-filters ${open ? "is-open" : ""}`}>
      <div className="search-field">
        <SearchIcon />
        <input type="search" aria-label={placeholder} placeholder={placeholder} value={filters.query} onChange={(e) => set("query")(e.target.value)} />
      </div>
      <button type="button" className={`mobile-filter-btn ${active ? "active" : ""}`} aria-label={t("filters")} aria-expanded={open} onClick={() => setOpen(!open)}>
        <SlidersIcon size={19} />
        {active > 0 && <span className="mobile-filter-badge">{active}</span>}
      </button>
      <div className="desk-selects">
        {children}
        <CustomSelect value={filters.category} onChange={set("category")} minWidth={148}
          options={[{ value: "All", label: t("allCategories") }, ...CATEGORIES]} />
        <CustomSelect value={filters.location} onChange={set("location")} minWidth={148}
          options={[{ value: "All", label: t("allLocations") }, ...locations.map((l) => ({ value: l, label: formatLocation(l) }))]} />
      </div>
    </div>
  );
}
