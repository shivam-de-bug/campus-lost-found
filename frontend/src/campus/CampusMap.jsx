import { Component, Suspense, lazy, useMemo, useRef, useState } from "react";
import useWide from "../utils/useWide";
import CampusMap2D from "./CampusMap2D";
import { Icon } from "./Icon";
import { findPlaces, placeById, places } from "./places";
import { collectionsNear, placeNear, useHere } from "./here";
import { routeBetween } from "./routes";
import ItemRows from "../components/ItemRows";
import { useToast } from "../components/ToastContext";
import { useBackCloses } from "../utils/back";
import { formatLocation } from "../utils/formatLocation";
import { GROUPS, placeIdOf, placeOf } from "../utils/places";
import "./campus-map.css";

const CampusMap3D = lazy(() => import("./CampusMap3D")); // large, so only when it is used
const PANEL = 332; // the laptop side panel with its gap, in pixels
const PART = 332; // the details beside the map, where it is part of a laptop page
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

const ME = "me"; // a walk that starts where the person is
const metresText = (metres) => `${Math.max(10, Math.round(metres / 10) * 10)} m`;
const minutesText = (metres) => `about ${Math.ceil(metres / WALK)} min on foot`;

// Where the walk starts, and how long it is
function Directions({ place, from, onFrom, route }) {
  return (
    <div className="cm-way">
      <button type="button" onClick={() => onFrom(ME)}>Use my location</button>
      <label>Where are you now?
        <select value={from} onChange={(e) => onFrom(e.target.value)}>
          <option value="">Choose, or tap it on the map</option>
          {from === ME && <option value={ME}>My location</option>}
          {GROUPS.map(([id, title]) => (
            <optgroup key={id} label={title}>
              {places.filter((p) => p.group === id && p.id !== place.id).map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
            </optgroup>
          ))}
        </select>
      </label>
      {route && <p role="status"><strong>{metresText(route.metres)}</strong> {minutesText(route.metres)}</p>}
    </div>
  );
}

// Where the person is, and the way to the collection points
function NearYou({ here, onGo, onOpen, onClose }) {
  const place = placeNear(here), near = collectionsNear(here), main = near.find((c) => c.place.collection === "main");
  return (
    <section className="cm-info" aria-label="Near you">
      <div className="cm-info-top">
        <div><h2>You are near {place.name}</h2><p>Your location stays on this device</p></div>
        <button type="button" className="cm-icon-btn" onClick={onClose} aria-label="Close"><Icon d={CLOSE} /></button>
      </div>
      <div className="cm-near">
        {[near[0], ...(main === near[0] ? [] : [main])].map(({ place: p, metres }) => (
          <button key={p.id} type="button" onClick={() => onGo(p.id)}>
            <span>{p === main.place ? "Main collection point" : "Nearest collection point"}<strong>{p.name}</strong>{metresText(metres)}, {minutesText(metres)}</span>
            <Icon d="M3 11 21 3l-8 18-2-8-8-2z" />
          </button>
        ))}
      </div>
      <button type="button" className="soft-btn cm-go" onClick={() => onOpen(place.id)}>Open {place.name}</button>
    </section>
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
// open at first. With `onPick` it is for choosing a place, which gets its id. `part`: a part of a page that has its own
// search and filters, so the map shows none.
export default function CampusMap({ items, staff = false, start = {}, part = false, onOpenItem, onPick }) {
  const laptop = useWide(900);
  const wide = laptop && !part;
  const toast = useToast();
  // In 3D, except for choosing, and among the items on phones, where flat opens faster
  const [mode, setMode] = useState(() => (can3D() && !onPick && (laptop || !part) ? "3d" : "2d"));
  const [no3D, setNo3D] = useState(() => !can3D());
  const [selectedId, setSelectedId] = useState(() => (placeById.has(start.place) ? start.place : null));
  const [way, setWay] = useState(() => (start.way && placeById.has(start.place) ? { from: "" } : null));
  const [kind, setKind] = useState("all");
  const [text, setText] = useState("");
  const [listOpen, setListOpen] = useState(Boolean(onPick));
  const [here, locate] = useHere();
  const [near, setNear] = useState(false); // showing what is near the person
  const searchBox = useRef(null);
  const map = useRef(null);
  const kinds = items && !part ? [...KINDS, ...(staff ? [["kept", "Kept at"]] : [])] : [];
  const top = part ? 62 : items ? 164 : 116; // the search box on phones, with or without the filters
  const room = useMemo(() => (wide ? { left: PANEL + 24, right: 72, top: 52, bottom: 44 } : { left: 14, right: 14, top, bottom: 100 }), [wide, top]);
  const selected = placeById.get(selectedId);
  const found = useMemo(() => findPlaces(text), [text]);
  const byId = useMemo(() => items && byPlace(items, kind), [items, kind]);
  const counts = useMemo(() => byId && new Map([...byId].map(([id, own]) => [id, own.length])), [byId]);
  const from = way?.from === ME ? here : way?.from;
  const route = useMemo(() => (from && selectedId ? routeBetween(from, selectedId) : null), [from, selectedId]);
  const nearby = near && here && !selected;
  const showList = wide ? !selected && !nearby : listOpen;
  const cover = wide ? { left: PANEL } : laptop ? { left: PART } : { bottom: onPick ? 110 : SHEET };

  const close = () => { setSelectedId(null); setWay(null); setNear(false); };
  useBackCloses(close, Boolean(selected || nearby) && !(wide && onPick));
  const goRoute = (start, to) => {
    const { line } = routeBetween(start, to), xs = line.map((p) => p[0]), ys = line.map((p) => p[1]);
    const box = { left: Math.min(...xs), right: Math.max(...xs), bottom: Math.min(...ys), top: Math.max(...ys) };
    map.current?.goTo({ id: "", box, ring: line, at: [(box.left + box.right) / 2, (box.bottom + box.top) / 2], whole: true }, cover);
  };
  const showWay = (start, at, to) => { setSelectedId(to); setWay({ from: start }); goRoute(at, to); };
  const withHere = async (then) => {
    try { then(await locate()); } catch (err) { setNear(false); toast.warning(err.message); }
  };
  const setOut = (start) => {
    if (start === ME) withHere((at) => showWay(ME, at, selectedId));
    else if (start) showWay(start, start, selectedId);
    else setWay({ from: "" });
  };
  const showNear = () => withHere((at) => {
    setListOpen(false);
    if (onPick) { choose(placeNear(at).id); return; }
    close();
    setNear(true);
    const [x, y] = at, box = { left: x - 70, right: x + 70, bottom: y - 70, top: y + 70 };
    map.current?.goTo({ id: "", box, ring: [at, at], at, whole: true }, cover);
  });
  const choose = (id, fromList) => {
    if (fromList && onPick) return onPick(id);
    if (way && !way.from && id && id !== selectedId) return setOut(id);
    setSelectedId(id);
    setWay(null);
    setNear(false);
    setListOpen(false);
    if (id && fromList) { setText(""); searchBox.current?.blur(); }
    if (id) map.current?.goTo(placeById.get(id), cover);
  };
  const view = {
    ref: map, room, selectedId, counts, route, here, onNear: showNear,
    onSelect: (id) => choose(id),
    onReset: () => { close(); map.current?.reset(); },
    onReady: () => { if (route) goRoute(from, selectedId); else if (selected) map.current?.goTo(selected, cover); },
  };
  const fail = () => { setNo3D(true); setMode("2d"); };
  const info = nearby ? <NearYou here={here} onClose={close} onOpen={(id) => choose(id, true)} onGo={(id) => showWay(ME, here, id)} /> : selected && (
    <PlaceInfo key={selected.id} place={selected} items={byId && (byId.get(selected.id) || [])} kind={kind} onPick={onPick} onOpenItem={onOpenItem} onClose={close}
      way={way && { from: way.from, route, onFrom: setOut }} onWay={() => setWay({ from: "" })} />
  );
  const elsewhere = counts?.get("") || 0;

  const modes = !no3D && (
    <div className="cm-mode" role="group" aria-label="Kind of map">
      {["2d", "3d"].map((m) => <button key={m} type="button" aria-pressed={mode === m} onClick={() => setMode(m)}>{m.toUpperCase()}</button>)}
    </div>
  );

  return (
    <div className={`cm${wide ? " is-wide" : ""}${part ? ` is-part${laptop ? " is-beside" : ""}` : items ? " has-kinds" : ""}`}>
      {mode === "3d" ? (
        <Guarded onFail={fail}>
          <Suspense fallback={<p className="cm-wait" role="status">Loading the 3D map</p>}>
            {/* On phones the long side of the campus runs up the screen, on laptops across it */}
            <CampusMap3D {...view} key={laptop ? "wide" : "narrow"} homeTurn={laptop ? -1.15 : -0.3} onFail={fail} />
          </Suspense>
        </Guarded>
      ) : <CampusMap2D {...view} />}

      {part ? modes : <div className={`cm-panel${showList ? " has-list" : ""}`}>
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
            : modes}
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
      </div>}

      <p className="cm-credit">Map data <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">© OpenStreetMap contributors</a></p>
      {!wide && !listOpen && info && <div className="cm-sheet">{info}</div>}
    </div>
  );
}
