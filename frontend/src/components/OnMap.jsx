import { Suspense, lazy } from "react";
import { useNavigate } from "react-router-dom";
import { deskId, placeIdOf, placeName } from "../utils/places";
import Optional from "./Optional";

const MiniMap = lazy(() => import("../campus/MiniMap"));

// Where an item was lost or found, as a small piece of the campus map that opens the whole one.
// Nothing, if the map does not have that place. With `journey` ({ lost, found, desk }) the way that somebody's own item took.
export default function OnMap({ item, journey }) {
  const navigate = useNavigate();
  const id = placeIdOf(item);
  const stops = journey && [["lost", journey.lost], ["found", journey.found], ["at", journey.desk && deskId(journey.desk)]].filter(([, place]) => place);
  const ids = stops && [...new Set(stops.map(([, place]) => place))];
  const open = (path, label, map) => (
    <button type="button" className="on-map" aria-label={label} onClick={() => navigate(path)}>
      <Optional instead="Show on map"><Suspense fallback={<span className="on-map-wait" />}>{map}</Suspense></Optional>
    </button>
  );
  if (ids?.length > 1 && journey.found) return <>{open(`/campus-map?${stops.map(([step, place]) => `${step}=${place}`).join("&")}`, "Show the way of your item on the campus map", <MiniMap ids={ids} />)}<p className="on-map-steps">{stops.map(([step, place]) => `${{ lost: "Lost", found: "Found", at: "Waits" }[step]} at ${placeName(place)}`).join(", ").replace(/, (Found|Waits)/g, (_, w) => `, ${w.toLowerCase()}`)}</p></>;
  if (!id) return null;
  return open(`/campus-map?place=${id}${item.spot ? `&spot=${item.spot}` : ""}`, `Show ${placeName(id)} on the campus map`, <MiniMap id={id} spot={item.spot} />);
}
