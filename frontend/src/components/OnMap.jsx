import { Suspense, lazy } from "react";
import { useNavigate } from "react-router-dom";
import { placeIdOf, placeName } from "../utils/places";
import Optional from "./Optional";

const MiniMap = lazy(() => import("../campus/MiniMap"));

// Where an item was lost or found, as a small piece of the campus map that opens the whole one.
// Nothing, if the map does not have that place.
export default function OnMap({ item }) {
  const navigate = useNavigate();
  const id = placeIdOf(item);
  if (!id) return null;
  return (
    <button type="button" className="on-map" aria-label={`Show ${placeName(id)} on the campus map`} onClick={() => navigate(`/campus-map?place=${id}`)}>
      <Optional instead="Show on map"><Suspense fallback={<span className="on-map-wait" />}><MiniMap id={id} /></Suspense></Optional>
    </button>
  );
}
