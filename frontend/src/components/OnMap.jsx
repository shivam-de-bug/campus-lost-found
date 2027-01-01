import { useNavigate } from "react-router-dom";
import { formatLocation } from "../utils/formatLocation";
import { placeIdOf } from "../utils/places";

export function MapLink({ id }) {
  const navigate = useNavigate();
  return <button type="button" className="map-link" onClick={() => navigate(`/campus-map?place=${id}`)}>Show on map</button>;
}

// Where an item was lost or found, with a way to see it on the campus map if the map has that place
export default function OnMap({ item }) {
  const id = placeIdOf(item);
  return (
    <>
      {formatLocation(item.location) || "Campus"}
      {id && <MapLink id={id} />}
    </>
  );
}
