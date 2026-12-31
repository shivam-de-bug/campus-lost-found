import { useState } from "react";
import CustomSelect from "../CustomSelect";
import DeskRow from "./DeskRow";
import ItemFilters from "./ItemFilters";
import PageBanner from "../PageBanner";
import { LanguageToggle, useLanguage } from "../LanguageContext";
import { ClipboardCheckIcon } from "../Icons";
import { formatDayTime } from "../../utils/deskTime";
import { formatLocation } from "../../utils/formatLocation";
import { matchesFilters, NO_FILTERS } from "../../utils/deskFilters";

const givenAt = (item) => item.claimed_at || item.timestamp || 0;

// Items already given back, newest first.
export default function HandedOver({ items, locations, onOpen }) {
  const { t, tx } = useLanguage();
  const [now] = useState(() => Date.now() / 1000);
  const [filters, setFilters] = useState(NO_FILTERS);
  const [days, setDays] = useState("30");
  const given = items.filter((i) => i.status === "claimed");
  const shown = given
    .filter((i) => (days === "all" || !givenAt(i) || givenAt(i) >= now - Number(days) * 86400)
      && matchesFilters(i, filters, [i.claimed_by_name, i.claimed_by]))
    .sort((a, b) => givenAt(b) - givenAt(a));

  return (
    <div className="animate-slide-up">
      <PageBanner scene="guard-given" title={t("handedOver")} line={t("handedOverLine")} action={<LanguageToggle />} />
      <ItemFilters filters={filters} onChange={setFilters} locations={locations} placeholder={t("searchHandedOver")} activeCount={days === "30" ? 0 : 1}>
        <CustomSelect value={days} onChange={setDays} minWidth={132} options={[
          { value: "7", label: t("last7") }, { value: "30", label: t("last30") }, { value: "90", label: t("last90") }, { value: "all", label: t("allTime") },
        ]} />
      </ItemFilters>
      {shown.length === 0 ? (
        <div className="alerts-empty"><ClipboardCheckIcon size={28} /><p>{given.length ? t("nothingMatches") : t("nothingHandedOver")}</p></div>
      ) : (
        <ul className="card desk-list">
          {shown.map((item) => (
            <DeskRow key={item.filename} filename={item.filename} title={tx(item.description) || item.category || "Unnamed item"} onOpen={() => onOpen(item)}>
              <p className="desk-given">{t("givenTo")} <strong>{item.claimed_by_name || "N/A"}</strong> ({item.claimed_by || "N/A"})</p>
              <p>{givenAt(item) ? formatDayTime(givenAt(item)) : "Recently"} · {t("by")} {item.handed_over_by || "Gate Desk"}</p>
              <p>{t("foundAt")} {formatLocation(item.location) || "Campus"} · {item.category || "Others"}</p>
            </DeskRow>
          ))}
        </ul>
      )}
    </div>
  );
}
