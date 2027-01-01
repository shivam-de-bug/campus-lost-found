import { useMemo, useState } from "react";
import CustomSelect from "../CustomSelect";
import { useToast } from "../ToastContext";
import { drawQr } from "../../utils/pickupQr";
import { MAIN_DESK, mapPlaces } from "../../utils/places";

const BUILDINGS = mapPlaces.filter((p) => p.kind === "building" && p.collection);
const FONT = "'Plus Jakarta Sans', Arial, sans-serif";

// One A4 page, in millimetres. Its code opens the campus map at the place.
function Poster({ place }) {
  const site = window.location.origin;
  const { size, path } = useMemo(() => drawQr(`${site}/campus-map?place=${place.id}`), [site, place.id]);
  return (
    <svg className="poster" viewBox="0 0 210 297" role="img" aria-label={`Poster for ${place.name}`} fontFamily={FONT} textAnchor="middle">
      <rect width="210" height="297" fill="#ffffff" />
      <image href={`${site}/logo.png`} x="55" y="14" width="18" height="18" />
      <text x="78" y="22.5" textAnchor="start" fontSize="9" fontWeight="800" fill="#0f172a">404 Found</text>
      <text x="78" y="29.5" textAnchor="start" fontSize="5" fill="#475569">IIITD Lost &amp; Found</text>
      <text x="105" y="52" fontSize="11" fontWeight="600" fill="#334155">Lost or found something here?</text>
      <text x="105" y="68" fontSize={place.name.length > 16 ? 14 : 17} fontWeight="800" fill="#047857">{place.name}</text>
      <rect x="54" y="77" width="102" height="102" rx="6" fill="#ffffff" stroke="#047857" strokeWidth="1.4" />
      <svg x="57" y="80" width="96" height="96" viewBox={`0 0 ${size} ${size}`} shapeRendering="crispEdges"><path d={path} fill="#000000" /></svg>
      <text x="105" y="191" fontSize="7" fontWeight="700" fill="#0f172a">Scan to open the campus map</text>
      <text x="105" y="200" fontSize="5.2" fill="#334155">See what was lost and found here, and find your way.</text>
      <text x="105" y="208" fontSize="5.2" fill="#334155">Found something? Take it to the {MAIN_DESK}.</text>
      <svg x="0" y="213" width="210" height="84" viewBox="0 0 1280 512" preserveAspectRatio="xMidYMax slice"><image href={`${site}/banners/campus-iiitd.webp`} y="-448" width="1280" height="960" /></svg>
      <linearGradient id="poster-sky" x2="0" y2="1"><stop stopColor="#ffffff" /><stop offset="1" stopColor="#ffffff" stopOpacity="0" /></linearGradient>
      <rect y="212.5" width="210" height="34" fill="url(#poster-sky)" />
    </svg>
  );
}

// Posters for the buildings, to print or to save as a PDF from the print window
export default function Posters() {
  const toast = useToast();
  const [chosen, setChosen] = useState("all");
  const posters = chosen === "all" ? BUILDINGS : BUILDINGS.filter((p) => p.id === chosen);

  const print = async () => {
    const win = window.open("", "_blank", "width=820,height=900");
    if (!win) { toast.warning("Allow pop-ups to print the posters"); return; }
    const { renderToStaticMarkup } = await import("react-dom/server.browser"); // large, and only needed here
    const pages = posters.map((place) => renderToStaticMarkup(<Poster place={place} />)).join("");
    win.document.write(`<!doctype html><html><head><title>404 Found posters</title>${document.querySelector('link[href*="fonts.googleapis"]')?.outerHTML || ""}<style>
      @page { size: A4; margin: 0; }
      body { margin: 0; }
      .poster { display: block; width: 210mm; height: 296.5mm; break-after: page; }
      .poster:last-of-type { break-after: auto; }
    </style></head><body>${pages}<script>window.onload = () => setTimeout(() => window.print(), 300);</script></body></html>`);
    win.document.close();
  };

  return (
    <section className="card panel posters">
      <div className="poster-view"><Poster place={posters[0]} /></div>
      <div>
        <h3>Posters for buildings</h3>
        <p>Put one up in each building. Scanning it opens the campus map there.</p>
        <div className="report-field">
          <span>Building</span>
          <CustomSelect value={chosen} onChange={setChosen} minWidth={0}
            options={[{ value: "all", label: `All buildings (${BUILDINGS.length})` }, ...BUILDINGS.map((p) => ({ value: p.id, label: p.name }))]} />
        </div>
        <button type="button" className="btn-primary" onClick={print}><i className="fas fa-print"></i>{posters.length > 1 ? `Print ${posters.length} posters` : "Print poster"}</button>
      </div>
    </section>
  );
}
