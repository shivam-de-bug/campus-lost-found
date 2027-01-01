import { useEffect, useState } from "react";
import API from "../api/apiClient";
import { useToast } from "../components/ToastContext";
import { placeById } from "./places";

// How many things were reported at each place: { days, setDays, places: Map of id to { lost, found, all }, most }
export function useReportsByPlace(on) {
  const toast = useToast();
  const [days, setDays] = useState(30);
  const [got, setGot] = useState(null); // { days, places }
  useEffect(() => {
    if (!on) return undefined;
    let here = true;
    API.getReportsByPlace(days).then((reply) => {
      const places = new Map(Object.entries(reply.places).filter(([id]) => placeById.has(id)).map(([id, n]) => [id, { ...n, all: n.lost + n.found }]).sort((a, b) => b[1].all - a[1].all));
      if (here) setGot({ days, places });
    }).catch((err) => { if (here) { toast.failed("Could not load the hotspots", err); setGot({ days, places: new Map() }); } });
    return () => { here = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- only when shown, or for another time
  }, [on, days]);
  const places = got?.places;
  return { days, setDays, loading: got?.days !== days, places, most: Math.max(1, ...[...(places?.values() || [])].map((n) => n.all)) };
}
