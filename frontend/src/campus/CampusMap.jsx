import { Component, Suspense, lazy, useMemo, useRef, useState } from "react";
import useWide from "../utils/useWide";
import CampusMap2D from "./CampusMap2D";
import { Icon } from "./Icon";
import { findPlaces, placeById, places } from "./places";
import { routeBetween } from "./routes";
import ItemRows from "../components/ItemRows";
import { useBackCloses } from "../utils/back";
import { formatLocation } from "../utils/formatLocation";
import { GROUPS, placeIdOf, placeOf } from "../utils/places";
import "./campus-map.css";

const CampusMap3D = lazy(() => import("./CampusMap3D")); // large, so only when it is used
const PANEL = 332; // the laptop side panel with its gap, in pixels
const SHEET = 250; // about how much of the phone screen the details sheet covers
const CLOSE = "M6 6l12 12M18 6L6 18";

const WALK = 75; // metres a minute, an easy pace
const KINDS = [["all", "All"], ["lost", "Lost"], ["found", "Found"]];

const COLLECT = {
  main: "Main collection point. Students collect their items from security here.",
  building: "Lost items of this building are kept at its own collection point.",
};

let drawable; // whether this device can show 3D, found out once
const can3D = () => {
  if (drawable === undefined) {
    const gl = window.WebGL2RenderingContext && document.createElement("canvas").getContext("webgl2");
    drawable = Boolean(gl);
    gl?.getExtension("WEBGL_lose_context")?.loseContext();
  }
  return drawable;
};

class Guarded extends Component {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  componentDidCatch() { this.props.onFail(); }
  render() { return this.state.failed ? null : this.props.children; }
}

const dayOf = (seconds) => new Date(seconds * 1000).toLocaleDateString("en-GB", { day: "numeric", month: "short" });
const isLost = (item) => item.status === "lost";

// The items of each place: Map of place id to items. "kept" goes by where staff keep them.
function byPlace(items, kind) {
  const all = new Map();
  for (const item of items) {
    if (kind === "kept" ? isLost(item) || !item.kept_at : kind !== "all" && isLost(item) !== (kind === "lost")) continue;
    const id = (kind === "kept" ? placeOf(item.kept_at) : placeIdOf(item)) || "";
    all.set(id, [...(all.get(id) || []), item]);
  }
  return all;
}

// Where the walk starts, and how long it is
function Directions({ place, from, onFrom, route }) {
  return (
    <div className="cm-way">
      <label>Where are you now?
        <select value={from} onChange={(e) => onFrom(e.target.value)}>
          <option value="">Choose, or tap it on the map</option>
          {GROUPS.map(([id, title]) => (
            <optgroup key={id} label={title}>
              {places.filter((p) => p.group === id && p.id !== place.id).map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
            </optgroup>
          ))}
        </select>
      </label>
      {route && <p role="status"><strong>{Math.max(10, Math.round(route.metres / 10) * 10)} m</strong> about {Math.ceil(route.metres / WALK)} min on foot</p>}
    </div>
  );
}

function PlaceInfo({ place, items, kind, way, onWay, onOpenItem, onPick, onClose }) {
  const group = GROUPS.find(([id]) => id === place.group)?.[1];
  return (
    <section className="cm-info" aria-label={place.name}>
      <div className="cm-info-top">
        <div>
          <h2>{place.name}</h2>
          <p>{group}{place.levels && ` · ${place.levels} ${place.levels > 1 ? "floors" : "floor"}`}</p>
        </div>
        <button type="button" className="cm-icon-btn" onClick={onClose} aria-label="Close"><Icon d={CLOSE} /></button>
      </div>
      {onPick ? <button type="button" className="btn-primary cm-go" onClick={() => onPick(place.id)}>Choose this place</button> : (
        <>
          {way ? <Directions place={place} {...way} />
            : <button type="button" className="soft-btn cm-go" onClick={onWay}><Icon d="M3 11 21 3l-8 18-2-8-8-2z" />Show the way here</button>}
          {!way && place.also.length > 0 && <p className="cm-also">Also called {place.also.join(", ")}</p>}
          {place.collection && <p className={`cm-collect is-${place.collection}`}>{COLLECT[place.collection]}</p>}
          {items && <h3>{kind === "kept" ? "Kept here" : kind === "all" ? "Lost and found here" : `${kind === "lost" ? "Lost" : "Found"} here`}</h3>}
          {items && (items.length ? (
            <ItemRows rows={items.map((item) => ({
              id: item.filename, item, title: item.description || item.category || "Unnamed item",
              text: [isLost(item) ? "Lost" : "Found", kind === "kept" ? formatLocation(item.location) : item.kept_at && `kept at ${item.kept_at}`].filter(Boolean).join(" · "),
              side: item.timestamp && dayOf(item.timestamp),
              onOpen: () => onOpenItem(item, place.id),
            }))} />
          ) : <p>Nothing right now.</p>)}
        </>
      )}
    </section>
  );
}

// The campus map, in 3D or flat, with its search and list. Without 3D support it stays flat.
// `items` are counted at their places; `staff` can also see where items are kept. `start` is { place, way }: what is
// open at first. With `onPick` it is for choosing a place, which gets its id.
export default function CampusMap({ items, staff = false, start = {}, onOpenItem, onPick }) {
  const wide = useWide(900);
  const [mode, setMode] = useState(() => (can3D() && !onPick ? "3d" : "2d"));
  const [no3D, setNo3D] = useState(() => !can3D());
  const [selectedId, setSelectedId] = useState(() => (placeById.has(start.place) ? start.place : null));
  const [way, setWay] = useState(() => (start.way && placeById.has(start.place) ? { from: "" } : null));
  const [kind, setKind] = useState("all");
  const [text, setText] = useState("");
  const [listOpen, setListOpen] = useState(Boolean(onPick));
  const searchBox = useRef(null);
  const map = useRef(null);
  const kinds = items ? [...KINDS, ...(staff ? [["kept", "Kept at"]] : [])] : [];
  const top = items ? 164 : 116; // the search box on phones, with or without the filters
  const room = useMemo(() => (wide ? { left: PANEL + 24, right: 72, top: 52, bottom: 44 } : { left: 14, right: 14, top, bottom: 100 }), [wide, top]);
  const selected = placeById.get(selectedId);
  const found = useMemo(() => findPlaces(text), [text]);
  const here = useMemo(() => items && byPlace(items, kind), [items, kind]);
  const counts = useMemo(() => here && new Map([...here].map(([id, own]) => [id, own.length])), [here]);
  const route = useMemo(() => (way?.from && selectedId ? routeBetween(way.from, selectedId) : null), [way, selectedId]);
  const showList = wide ? !selected : listOpen;
  const cover = wide ? { left: PANEL } : { bottom: onPick ? 110 : SHEET };

  const close = () => { setSelectedId(null); setWay(null); };
  useBackCloses(close, Boolean(selected) && !(wide && onPick));
  const goRoute = (from, to) => {
    const { line } = routeBetween(from, to), xs = line.map((p) => p[0]), ys = line.map((p) => p[1]);
    const box = { left: Math.min(...xs), right: Math.max(...xs), bottom: Math.min(...ys), top: Math.max(...ys) };
    map.current?.goTo({ id: "", box, ring: line, at: [(box.left + box.right) / 2, (box.bottom + box.top) / 2], whole: true }, cover);
  };
  const setOut = (from) => { setWay({ from }); if (from) goRoute(from, selectedId); };
  const choose = (id, fromList) => {
    if (fromList && onPick) return onPick(id);
    if (way && !way.from && id && id !== selectedId) return setOut(id);
    setSelectedId(id);
    setWay(null);
    setListOpen(false);
    if (id && fromList) { setText(""); searchBox.current?.blur(); }
    if (id) map.current?.goTo(placeById.get(id), cover);
  };
  const view = {
    ref: map, room, selectedId, counts, route,
    onSelect: (id) => choose(id),
    onReset: () => { close(); map.current?.reset(); },
    onReady: () => { if (route) goRoute(way.from, selectedId); else if (selected) map.current?.goTo(selected, cover); },
  };
  const fail = () => { setNo3D(true); setMode("2d"); };
  const info = selected && (
    <PlaceInfo key={selected.id} place={selected} items={here && (here.get(selected.id) || [])} kind={kind} onPick={onPick} onOpenItem={onOpenItem} onClose={close}
      way={way && { from: way.from, route, onFrom: setOut }} onWay={() => setWay({ from: "" })} />
  );
  const elsewhere = counts?.get("") || 0;

  return (
    <div className={`cm${wide ? " is-wide" : ""}${items ? " has-kinds" : ""}`}>
      {mode === "3d" ? (
        <Guarded onFail={fail}>
          <Suspense fallback={<p className="cm-wait" role="status">Loading the 3D map</p>}>
            {/* On phones the long side of the campus runs up the screen, on laptops across it */}
            <CampusMap3D {...view} key={wide ? "wide" : "narrow"} homeTurn={wide ? -1.15 : -0.3} onFail={fail} />
          </Suspense>
        </Guarded>
      ) : <CampusMap2D {...view} />}

      <div className={`cm-panel${showList ? " has-list" : ""}`}>
        <div className="cm-search">
          <Icon d="M11 19a8 8 0 1 0 0-16 8 8 0 0 0 0 16zM21 21l-4.3-4.3" />
          <input ref={searchBox} type="search" value={text} placeholder="Search places" aria-label="Search a building or place" autoComplete="off"
            onFocus={() => { setListOpen(true); if (wide) close(); }} onChange={(e) => { setText(e.target.value); setListOpen(true); }}
            onKeyDown={(e) => {
              if (e.key === "Enter" && found.length) choose(found[0].id, true);
              if (e.key === "Escape") { setText(""); setListOpen(false); e.currentTarget.blur(); }
            }} />
          {!wide && listOpen
            ? onPick
              ? <button type="button" className="soft-btn" onClick={() => { setText(""); setListOpen(false); }}>Map</button>
              : <button type="button" className="cm-icon-btn" onClick={() => { setText(""); setListOpen(false); }} aria-label="Close the list"><Icon d={CLOSE} /></button>
            : !no3D && (
              <div className="cm-mode" role="group" aria-label="Kind of map">
                {["2d", "3d"].map((m) => <button key={m} type="button" aria-pressed={mode === m} onClick={() => setMode(m)}>{m.toUpperCase()}</button>)}
              </div>
            )}
        </div>
        {items && (
          <div className="cm-kinds" role="group" aria-label="Items on the map">
            {kinds.map(([id, label]) => <button key={id} type="button" aria-pressed={kind === id} onClick={() => setKind(id)}>{label}</button>)}
          </div>
        )}
        {showList && (
          <div className="cm-list">
            {GROUPS.map(([id, title]) => {
              const own = found.filter((p) => p.group === id);
              return own.length > 0 && (
                <section key={id}>
                  <h3>{title}</h3>
                  {own.map((p) => (
                    <button type="button" key={p.id} onClick={() => choose(p.id, true)}>
                      <i className={`cm-dot cm-dot-${p.kind === "building" ? `g-${p.group}` : p.kind}`} />{p.name}
                      {counts?.get(p.id) > 0 && <b>{counts.get(p.id)}</b>}
                    </button>
                  ))}
                </section>
              );
            })}
            {!found.length && <p className="cm-none">No place called “{text}” on the map</p>}
            {elsewhere > 0 && !text && <p className="cm-none">{elsewhere === 1 ? "1 more item has" : `${elsewhere} more items have`} a place that is not on this map.</p>}
          </div>
        )}
        {wide && info}
      </div>

      <p className="cm-credit">Map data <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">© OpenStreetMap contributors</a></p>
      {!wide && !listOpen && info && <div className="cm-sheet">{info}</div>}
    </div>
  );
}
