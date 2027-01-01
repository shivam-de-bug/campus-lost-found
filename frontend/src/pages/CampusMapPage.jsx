import { useEffect, useState } from "react";
import { useLocation, useNavigate, useNavigationType, useSearchParams } from "react-router-dom";
import API from "../api/apiClient";
import CampusMap from "../campus/CampusMap";
import { ArrowLeftIcon } from "../components/Icons";
import { useToast } from "../components/ToastContext";

let lastPlace; // the place whose item was opened, to come back to

// Items that somebody is still looking for. Students don't see those that are kept for somebody else.
const isOpen = (staff) => ({ status, pickup }) => !["claimed", "resolved"].includes(status) && (status !== "ready" || staff || Boolean(pickup));

// The campus map on its own page. ?place=library opens a place, and ?to=library the way there.
export default function CampusMapPage() {
  const navigate = useNavigate();
  const toast = useToast();
  const { key } = useLocation();
  const cameBack = useNavigationType() === "POP";
  const [asked] = useSearchParams();
  const role = API.getCurrentUser()?.role;
  const staff = role === "guard" || role === "admin";
  const [start] = useState(() => ({ place: (cameBack && lastPlace) || asked.get("to") || asked.get("place"), way: asked.has("to") }));
  const [items, setItems] = useState([]);

  useEffect(() => {
    lastPlace = null;
    let here = true;
    API.getAllFound()
      .then((data) => { if (here) setItems((data.items || []).filter(isOpen(staff))); })
      .catch((err) => { if (here) toast.failed("Could not load the items on the map", err); });
    return () => { here = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- once, when the page opens
  }, []);

  const back = () => {
    if (key === "default") navigate(staff ? `/${role}` : "/", { replace: true });
    else navigate(-1 - (window.history.state?.depth || 0)); // past what is open on the map
  };

  return (
    <div className="cm-page">
      <header className="cm-page-top">
        <button type="button" className="cm-icon-btn" onClick={back} aria-label="Back"><ArrowLeftIcon size={20} /></button>
        <h1>Campus map</h1>
      </header>
      <main className="cm-page-map">
        <CampusMap items={items} staff={staff} start={start} onOpenItem={(item, place) => { lastPlace = place; navigate(`/item/${encodeURIComponent(item.filename)}`); }} />
      </main>
    </div>
  );
}
