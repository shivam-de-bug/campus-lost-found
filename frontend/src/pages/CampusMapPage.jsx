import { useEffect, useState } from "react";
import { useLocation, useNavigate, useNavigationType, useSearchParams } from "react-router-dom";
import API, { rememberReturnPath } from "../api/apiClient";
import CampusMap from "../campus/CampusMap";
import { ArrowLeftIcon } from "../components/Icons";
import { useToast } from "../components/ToastContext";
import { forMap } from "../utils/places";

let lastPlace; // the place whose item was opened, to come back to

// The campus map on its own page. ?place=library opens a place, and ?to=library the way there,
// from where somebody is or from &from=canteen.
// ?found=library&at=student-centre&lost=... shows the journey of an item, for its owner.
// &spot=latitude,longitude marks a spot, ?play starts the game, and ?show=hotspots is for staff.
// Without signing in it shows the places and the ways only, and asks the server for nothing.
export default function CampusMapPage() {
  const navigate = useNavigate();
  const toast = useToast();
  const { key } = useLocation();
  const cameBack = useNavigationType() === "POP";
  const [asked] = useSearchParams();
  const [role] = useState(() => (localStorage.getItem("token") ? API.getCurrentUser()?.role : undefined));
  const staff = role === "guard" || role === "admin";
  const [start] = useState(() => ({ place: (cameBack && lastPlace) || asked.get("to") || asked.get("place"), way: asked.has("to"), from: asked.get("from"), journey: asked.has("found") ? { lost: asked.get("lost"), found: asked.get("found"), at: asked.get("at") } : null, spot: asked.get("spot"), hot: asked.get("show") === "hotspots", play: asked.has("play") }));
  const [items, setItems] = useState([]);

  useEffect(() => {
    lastPlace = null;
    if (!role) return undefined;
    let here = true;
    API.getAllFound()
      .then((data) => { if (here) setItems(forMap(data.items || [], staff)); })
      .catch((err) => { if (here) toast.failed("Could not load the items on the map", err); });
    return () => { here = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- once, when the page opens
  }, []);

  const back = () => {
    if (key === "default") navigate(role ? (staff ? `/${role}` : "/") : "/login", { replace: true });
    else navigate(-1 - (window.history.state?.depth || 0)); // past what is open on the map
  };

  return (
    <div className="cm-page">
      <header className="cm-page-top">
        <button type="button" className="cm-icon-btn" onClick={back} aria-label="Back"><ArrowLeftIcon size={20} /></button>
        <h1>Campus map</h1>
        {!role && <button type="button" className="soft-btn cm-sign-in" onClick={() => { rememberReturnPath(); navigate("/login"); }}>Sign in to see items</button>}
      </header>
      <main className="cm-page-map">
        <CampusMap items={role && items} staff={staff} admin={role === "admin"} start={start} onOpenItem={(item, place) => { lastPlace = place; navigate(`/item/${encodeURIComponent(item.filename)}`); }} />
      </main>
    </div>
  );
}
