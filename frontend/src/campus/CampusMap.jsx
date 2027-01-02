import { Component, Suspense, lazy, useEffect, useMemo, useRef, useState } from "react";
import useWide from "../utils/useWide";
import CampusMap2D from "./CampusMap2D";
import DeskHours from "./DeskHours";
import { isOpen, useDeskHours } from "./openingHours";
import { useEvening } from "./evening";
import ExplorePanel from "./ExplorePanel";
import { newGame } from "./explore";
import { newLive } from "./live";
import { FloorChips } from "./Floors";
import HotspotInfo from "./Hotspots";
import { CloseButton, Icon, Tag } from "./Icon";
import { edge, findPlaces, isIn, metresToSpot, placeById, places, spotToMetres, toEdge } from "./places";
import { collectionsNear, farFrom, placeNear, useHere } from "./here";
import { nextTurn, routeBetween } from "./routes";
import InsideInfo from "./InsideInfo";
import InsidePlan from "./InsidePlan";
import { INSIDE, findRooms, insideOf } from "./rooms";
import JourneyInfo from "./JourneyInfo";
import { journeyStops } from "./journey";
import { foundOnTrail, trailRoute } from "./trail";
import TrailInfo from "./TrailInfo";
import { useReportsByPlace } from "./useReportsByPlace";
import { newWalk } from "./walk";
import WalkPanel from "./WalkPanel";
import WatchPlace from "../components/WatchPlace";
import CustomSelect from "../components/CustomSelect";
import ItemRows from "../components/ItemRows";
import { useToast } from "../components/ToastContext";
import { useBackCloses } from "../utils/back";
import { shortFloor } from "../utils/floors";
import { formatLocation } from "../utils/formatLocation";
import { GROUPS, placeIdOf, placeOf } from "../utils/places";
import "./campus-map.css";

const CampusMap3D = lazy(() => import("./CampusMap3D")); // large, so only when it is used
const InsideView = lazy(() => import("./InsideView"));
const PANEL = 332; // the laptop side panel with its gap, in pixels
// The details beside the map, where it is part of a laptop page, with their gaps: they grow with the map (`--card` in the styles)
const partOf = (width) => Math.min(296, Math.max(232, width * 0.3)) + 24;
const SHEET = 250; // about how much of the phone screen the details sheet covers

const INDOOR = 0.46; // the part of a phone screen that the sheet takes while a building is open, as in the styles

const WALK = 75; // metres a minute, an easy pace
const KINDS = [["all", "All"], ["lost", "Lost"], ["found", "Found"]];
const DESKS = ["desks", "Desks"];
const THERE = 20; // metres to go that count as having arrived

const COLLECT = {
  main: "Main collection point. Students collect their items from security here.",
  building: "Lost items of this building are kept at its own collection point.",
};

// Whether this device can show 3D. Finding out takes a moment, so a yes is kept for the next visit; if it fails then, `fail` shows 2D
const DRAWS = "campus-3d";
const kept3D = (yes) => { try { if (yes === undefined) return localStorage.getItem(DRAWS) === "yes"; if (yes) localStorage.setItem(DRAWS, "yes"); else localStorage.removeItem(DRAWS); } catch { /* found out every time */ } return false; };
let drawable;
const can3D = () => {
  if (drawable === undefined && window.WebGL2RenderingContext && kept3D()) drawable = true;
  if (drawable === undefined) {
    const gl = window.WebGL2RenderingContext && document.createElement("canvas").getContext("webgl2");
    drawable = Boolean(gl);
    kept3D(drawable);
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

const TRAIL = <Icon d="M6 19a2 2 0 1 0 0-4 2 2 0 0 0 0 4zM18 9a2 2 0 1 0 0-4 2 2 0 0 0 0 4zM8 17h7a3.5 3.5 0 0 0 0-7H9a3 3 0 0 1 0-6h7" />;

const ME = "me"; // a walk that starts where the person is
const metresText = (metres) => `${Math.max(10, Math.round(metres / 10) * 10)} m`;
const minutesText = (metres) => `about ${Math.ceil(metres / WALK)} min on foot`;

// Where the walk starts, and how long it is
function Directions({ place, from, here, onFrom, route, onPlay }) {
  const mine = from === ME, there = mine && route && (route.metres <= THERE || farFrom(here, place) <= 8);
  const turn = mine && route && !there ? nextTurn(route.line) : null;
  if (there) return <p className="cm-there" role="status"><strong>You have arrived</strong>{place.name} is right here.</p>;
  return (
    <div className="cm-way">
      <button type="button" onClick={() => onFrom(ME)}>Use my location</button>
      <span>Where are you now?</span>
      <CustomSelect field inline label="Where you are now" placeholder="Choose, or tap it on the map" value={from} onChange={onFrom}
        options={[...(from === ME ? [{ value: ME, label: "My location" }] : []), ...GROUPS.flatMap(([id, title]) => places.filter((p) => p.group === id && p.id !== place.id).map((p) => ({ value: p.id, label: p.name, group: title })))]} />
      {route && <p><strong>{metresText(route.metres)}</strong> {mine && "to go, "}{minutesText(route.metres)}</p>}
      {mine && route && <p className="cm-next" role="status"><Icon d={turn ? (turn.side === "left" ? "M19 20v-7a4 4 0 0 0-4-4H5M9 5 5 9l4 4" : "M5 20v-7a4 4 0 0 1 4-4h10M15 5l4 4-4 4") : "M12 20V4M6 10l6-6 6 6"} />{turn ? (turn.metres < 15 ? `Turn ${turn.side} now` : `In ${metresText(turn.metres)}, turn ${turn.side}`) : `Keep going to ${place.name}`}</p>}
      {route && onPlay && <button type="button" className="soft-btn cm-go" onClick={onPlay}><Icon d="M7 4.500v15l12-7.500z" />Play the walk in 3D</button>}
      {mine && !route && <p role="status">We lost your location. Use it again, or choose where you are.</p>}
    </div>
  );
}

// Where the person is, and the way to the collection points
function NearYou({ here, hours, onGo, onOpen, onClose }) {
  const place = placeNear(here), near = collectionsNear(here), main = near.find((c) => c.place.collection === "main");
  return (
    <section className="cm-info" aria-label="Near you">
      <div className="cm-info-top">
        <div><h2>You are near {place.name}</h2><p>Your location stays on this device</p></div>
        <CloseButton onClick={onClose} />
      </div>
      <div className="cm-near">
        {[near[0], ...(main === near[0] ? [] : [main])].map(({ place: p, metres }) => (
          <button key={p.id} type="button" onClick={() => onGo(p.id)}>
            <span>{p === main.place ? "Main collection point" : "Nearest collection point"}<strong>{p.name}</strong>{metresText(metres)}, {minutesText(metres)}{hours[p.id] && (isOpen(hours[p.id]) ? ", open now" : ", closed now")}</span>
            <Icon d="M3 11 21 3l-8 18-2-8-8-2z" />
          </button>
        ))}
      </div>
      <button type="button" className="soft-btn cm-go" onClick={() => onOpen(place.id)}>Open {place.name}</button>
    </section>
  );
}

// The place for a form, and if the form can hold them the floor and the exact spot
function PickInfo({ place, exact, floor, spot, onFloor, onPick, onClose }) {
  const floors = exact && place.kind === "building" && place.levels > 1;
  return (
    <section className="cm-info" aria-label={place.name}>
      <div className="cm-info-top"><div><h2>{place.name}</h2>{exact && <p>{spot ? "Exact spot marked. Tap again to move it." : "Know the exact spot? Tap it on the map."}</p>}</div><CloseButton onClick={onClose} /></div>
      {floors && <><h3>Which floor, if you know it</h3><FloorChips levels={place.levels} value={floor} onChange={onFloor} /></>}
      <button type="button" className="btn-primary cm-go" onClick={() => onPick(place.id, { floor: floors ? floor : null, spot: spot ? metresToSpot(spot) : "" })}>Choose this place</button>
    </section>
  );
}

// An item as a row of a list
const rowOf = (item, kind, onOpen) => ({
  id: item.filename, item, title: item.description || item.category || "Unnamed item",
  text: [isLost(item) ? "Lost" : "Found", kind === "kept" ? formatLocation(item.location) : item.kept_at && `kept at ${item.kept_at}`].filter(Boolean).join(" · "),
  side: item.timestamp && dayOf(item.timestamp), onOpen,
});

function PlaceInfo({ place, items, kind, way, desk, hot, canWatch, onWay, onEnter, onOpenItem, onClose }) {
  const group = GROUPS.find(([id]) => id === place.group)?.[1];
  const listed = items && !way && kind !== "desks" && kind !== "hot";
  return (
    <section className="cm-info" aria-label={place.name}>
      <div className="cm-info-top">
        <div>
          <h2>{place.name}</h2>
          <p>{group}{place.levels && ` · ${place.levels} ${place.levels > 1 ? "floors" : "floor"}`}</p>
        </div>
        <CloseButton onClick={onClose} />
      </div>
      <>
          {way ? <Directions place={place} {...way} />
            : <button type="button" className="soft-btn cm-go" onClick={onWay}><Icon d="M3 11 21 3l-8 18-2-8-8-2z" />Show the way here</button>}
          {!way && INSIDE[place.id] && <button type="button" className="cm-inside" onClick={onEnter}><Icon d="M12 3 3 8l9 5 9-5-9-5zM3 12.5l9 5 9-5M3 17l9 5 9-5" />Look inside</button>}
          {!way && place.also.length > 0 && <p className="cm-also">Also called {place.also.join(", ")}</p>}
          {place.collection && <p className={`cm-collect is-${place.collection}`}>{COLLECT[place.collection]}</p>}
          {place.collection && !way && <DeskHours place={place} {...desk} />}
          {canWatch && !way && <WatchPlace place={place} />}
          {kind === "hot" && !way && hot && <p className="cm-hot-here"><strong>{hot.all}</strong>{hot.all === 1 ? "report" : "reports"} here: {hot.lost} lost, {hot.found} found</p>}
          {listed && <h3>{kind === "kept" ? "Kept here" : kind === "all" ? "Lost and found here" : `${kind === "lost" ? "Lost" : "Found"} here`}</h3>}
          {listed && (items.length ? <ItemRows rows={items.map((item) => rowOf(item, kind, () => onOpenItem(item, place.id)))} /> : <p>Nothing right now.</p>)}
      </>
    </section>
  );
}

// The floor to open first: the one with the most items, or else the ground floor
function mostItems(place, items = []) {
  const all = new Map();
  for (const item of items) { const { floor } = insideOf(item, place); if (floor !== null) all.set(floor, (all.get(floor) || 0) + 1); }
  return [...all].sort((a, b) => b[1] - a[1])[0]?.[0] ?? 0;
}

const beginGame = () => { const game = newGame(); game.live = newLive(game); return game; };
// The campus map, in 3D or flat, with its search and list. Without 3D support it stays flat.
// `items` are counted at their places; `staff` can also see where items are kept. `start` is { place, way }: what is
// open at first, and `from` the place where the way begins. With `onPick` it is for choosing a place, which gets its id. `part`: a part of a page that has its own
// search and filters, so the map shows none. With `exact` also a floor and a spot can be chosen.
// With `visit`, { ids, onDone }, it is for choosing all the places that somebody went to.
export default function CampusMap({ items, staff = false, admin = false, start = {}, part = false, exact = false, visit, onOpenItem, onPick }) {
  const laptop = useWide("(min-width: 900px) and (min-height: 501px)"); // a phone held sideways is none
  const wide = laptop && !part;
  const toast = useToast();
  // In 3D, except for choosing, and among the items on phones, where flat opens faster
  const [mode, setMode] = useState(() => (can3D() && !onPick && !visit && (laptop || !part) ? "3d" : "2d"));
  const [no3D, setNo3D] = useState(() => !can3D());
  const [selectedId, setSelectedId] = useState(() => (placeById.has(start.place) ? start.place : null));
  const [way, setWay] = useState(() => (start.way && placeById.has(start.place) ? { from: placeById.has(start.from) && start.from !== start.place ? start.from : "" } : null));
  const [kind, setKind] = useState(start.hot && staff ? "hot" : "all");
  const [floor, setFloor] = useState(start.floor ?? null);
  const [spot, setSpot] = useState(() => spotToMetres(start.spot)); // the marked spot, in metres
  const [trail, setTrail] = useState(() => (visit ? { ids: visit.ids.filter((id) => placeById.has(id)), since: "week" } : null)); // "Where did you go?": { ids, since }
  const [game, setGame] = useState(() => (start.play && can3D() && !part && !onPick ? beginGame() : null));
  const [walking, setWalking] = useState(null); // the way played in 3D: { game, before: the kind of map until then }
  const [stops, setStops] = useState(() => journeyStops(start.journey)); // the journey of an item, or null
  const [hours, setHours] = useDeskHours(Boolean(items) && !part);
  const hot = useReportsByPlace(kind === "hot");
  const evening = useEvening() && mode === "3d";
  const [text, setText] = useState("");
  const [listOpen, setListOpen] = useState(Boolean(onPick) && !start.place);
  const [here, locate] = useHere();
  const [inside, setInside] = useState(null); // the building that is open: { id, floor, room }
  const [near, setNear] = useState(false); // showing what is near the person
  const searchBox = useRef(null);
  const map = useRef(null);
  const kinds = items && !part && !visit ? [...KINDS, ...(staff ? [["kept", "Kept at"], DESKS, ["hot", "Hotspots"]] : [DESKS])] : [];
  const top = part ? 62 : items && !visit ? 164 : 116; // the search box on phones, with or without the filters
  const room = useMemo(() => (wide ? { left: PANEL + 24, right: 72, top: 52, bottom: 44 } : { left: 14, right: 14, top, bottom: 100 }), [wide, top]);
  const selected = placeById.get(selectedId);
  const found = useMemo(() => findPlaces(text), [text]);
  const roomsFound = useMemo(() => (visit ? [] : findRooms(text)), [text, visit]);
  const byId = useMemo(() => items && byPlace(items, kind), [items, kind]);
  const trailWay = useMemo(() => trail && trailRoute(trail.ids), [trail]);
  const trailFound = useMemo(() => trail && foundOnTrail(items, trail.ids, trailWay, trail.since), [items, trail, trailWay]);
  const journeyWay = useMemo(() => stops && trailRoute(stops.map((s) => s.id)), [stops]);
  const desks = new Map(places.filter((p) => p.collection).map((p) => [p.id, !hours[p.id] ? "desk" : isOpen(hours[p.id]) ? "open" : "closed"]));
  const desksNow = [...desks.values()].join(); // changes only when one opens or closes
  const counts = useMemo(() => {
    if (visit) return new Map(trail.ids.map((id, i) => [id, i + 1]));
    if (trail) return new Map([...byPlace([...trailFound.there, ...trailFound.along], "all")].map(([id, own]) => [id, own.length]));
    if (stops) return new Map(stops.map((s, i) => [s.id, i + 1]));
    if (kind === "desks" || (!items && !onPick)) return desks;
    if (kind === "hot") return new Map([...(hot.places || [])].map(([id, n]) => [id, n.all]));
    return byId && new Map([...byId].map(([id, own]) => [id, own.length]));
    // eslint-disable-next-line react-hooks/exhaustive-deps -- `desksNow` stands for `desks`
  }, [visit, trail, trailFound, stops, byId, kind, hot.places, desksNow, items, onPick]);
  const heat = useMemo(() => (kind === "hot" && !trail && !stops && hot.places ? new Map([...hot.places].map(([id, n]) => [id, n.all / hot.most])) : undefined), [kind, trail, stops, hot.places, hot.most]);
  const from = way?.from === ME ? here : way?.from;
  const walk = useMemo(() => (from && selectedId ? routeBetween(from, selectedId) : null), [from, selectedId]);
  const route = trail ? trailWay : stops ? journeyWay : walk;
  const nearby = near && here && !selected;
  const overlay = trail || stops || (kind === "hot" && !selected && !nearby); // takes the place of the list until somebody searches
  const showList = wide && !overlay ? !selected && !nearby : listOpen;
  const whole = useRef(null), [mapWidth, setMapWidth] = useState(900), [mapHeight, setMapHeight] = useState(700);
  useEffect(() => {
    const watch = new ResizeObserver(([e]) => { setMapWidth(Math.round(e.contentRect.width)); setMapHeight(Math.round(e.contentRect.height)); });
    watch.observe(whole.current);
    return () => watch.disconnect();
  }, []);
  const cover = wide ? { left: PANEL } : laptop ? { left: partOf(mapWidth) } : { bottom: onPick && !exact ? 110 : SHEET };

  const close = () => { setInside(null); setSelectedId(null); setWay(null); setNear(false); setStops(null); if (!visit) setTrail(null); setSpot(null); setFloor(null); };
  useBackCloses(close, Boolean(selected || nearby || trail) && !visit && !(wide && onPick));
  // Inside a building
  const indoors = useMemo(() => {
    if (!inside) return null;
    const place = placeById.get(inside.id), all = items && !["kept", "desks", "hot"].includes(kind) ? (byId.get(inside.id) || []).map((item) => ({ item, ...insideOf(item, place) })) : null;
    const counts = new Map();
    for (const f of all || []) if (f.floor === inside.floor && f.room) counts.set(f.room.id, (counts.get(f.room.id) || 0) + 1);
    return { place, found: all, counts, dots: (all || []).filter((f) => f.floor === inside.floor && f.item.spot).map((f) => ({ id: f.item.filename, at: spotToMetres(f.item.spot) })).filter((d) => d.at) };
  }, [inside, items, kind, byId]);
  const spaces = useMemo(() => (wide ? { left: PANEL + 20, right: 76, top: 28, bottom: 48 } : laptop ? { left: partOf(mapWidth) + 12, right: 76, top: 28, bottom: 40 } : { left: 14, right: 14, top: part ? 60 : 78, bottom: Math.round(mapHeight * INDOOR) + 62 }), [wide, laptop, part, mapWidth, mapHeight]);
  const enter = (id, at, room = null) => {
    const own = at ?? 0;
    setText(""); setListOpen(false); setWay(null); setNear(false); setStops(null); searchBox.current?.blur();
    if (id !== selectedId) { setSelectedId(id); map.current?.goTo(placeById.get(id), cover, true); }
    setInside({ id, floor: own, room });
  };
  const leave = () => setInside(null);
  useBackCloses(leave, Boolean(inside));
  const openRoom = ({ place: id, room }) => {
    if (trail) { choose(id, true); return; }
    if (!onPick) { enter(id, room.floor, room.id); return; }
    choose(id, true);
    if (exact) setFloor(room.floor);
  };
  const play = () => { close(); showKind("all"); setText(""); setListOpen(false); setMode("3d"); setGame(beginGame()); };
  const stopPlaying = () => { game?.leave(); setGame(null); map.current?.reset(); };
  useBackCloses(stopPlaying, Boolean(game));
  const fitLine = (line, atOnce, beside = cover) => {
    const xs = line.map((p) => p[0]), ys = line.map((p) => p[1]);
    const box = { left: Math.min(...xs), right: Math.max(...xs), bottom: Math.min(...ys), top: Math.max(...ys) };
    map.current?.goTo({ id: "", box, ring: line, at: [(box.left + box.right) / 2, (box.bottom + box.top) / 2], whole: true }, beside, atOnce);
  };
  const playWalk = () => { setWalking({ game: newWalk(route.line), before: mode }); setListOpen(false); setMode("3d"); };
  const stopWalk = () => {
    walking.game.leave(); setWalking(null);
    if (walking.before === "3d") fitLine(route.line); else setMode(walking.before);
  };
  useBackCloses(stopWalk, Boolean(walking));
  const goRoute = (start, to, atOnce) => fitLine(routeBetween(start, to).line, atOnce);
  // On phones the list of hotspots covers the lower part, so the campus goes above it
  const fitCampus = (atOnce) => { if (!wide) fitLine(edge.ring, atOnce, { top: 130, bottom: 340 }); };
  const showKind = (id) => { if (trail || stops || id === "hot") close(); setListOpen(false); setKind(id); if (id === "hot") fitCampus(); };
  const closeHot = () => showKind("all");
  useBackCloses(closeHot, kind === "hot" && !start.hot);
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
  const changeTrail = (next) => {
    setTrail(next);
    if (next.ids.length > 1) fitLine(trailRoute(next.ids).line);
    else if (next.ids.length) map.current?.goTo(placeById.get(next.ids[0]), cover);
  };
  const choose = (id, fromList, point) => {
    setInside(null);
    if (trail) {
      setListOpen(false);
      if (fromList) setText("");
      if (id) changeTrail({ ...trail, ids: trail.ids.includes(id) ? (fromList ? trail.ids : trail.ids.filter((other) => other !== id)) : [...trail.ids, id] });
      return undefined;
    }
    setStops(null);
    if (fromList && onPick && !exact) return onPick(id);
    if (exact && point && !fromList) {
      const onLand = isIn(point, edge.ring), place = placeById.get(id) || (onLand && placeNear(point));
      if (!place) return undefined;
      // The name of a place may stand beside it: then only the place is meant
      const marks = !id || (place.ring && [place.ring, place.wing].some((r) => r && (isIn(point, r) || toEdge(point, r) < 3)));
      setSpot(marks ? point : null);
      if (place.id === selectedId) return undefined;
      id = place.id;
    } else setSpot(null);
    setFloor(null);
    if (way && !way.from && id && id !== selectedId) return setOut(id);
    setSelectedId(id);
    setWay(null);
    setNear(false);
    setListOpen(false);
    if (id && fromList) { setText(""); searchBox.current?.blur(); }
    if (id) map.current?.goTo(placeById.get(id), cover);
  };
  const playing = game || walking?.game;
  const view = {
    ref: map, room, selectedId, counts: playing ? undefined : counts, route, game: playing, here, onNear: trail || stops ? undefined : showNear,
    heat, spot, calm: Boolean(onPick), asleep: Boolean(inside), pointsOut: !onPick && !part && !visit, onSelect: (id, point) => choose(id, false, point),
    onReset: () => { close(); map.current?.reset(); },
    onReady: () => { if (route) fitLine(route.line, true); else if (trail?.ids.length) changeTrail(trail); else if (selected) map.current?.goTo(selected, cover, true); else if (kind === "hot") fitCampus(true); },
  };
  const fail = () => { kept3D(false); playing?.leave(); setGame(null); setWalking(null); setNo3D(true); setMode("2d"); };
  const info = indoors ? (
    <InsideInfo key={inside.id} {...indoors} floor={inside.floor} room={inside.room} rowOf={(item) => rowOf(item, kind, () => onOpenItem(item, inside.id))}
      onFloor={(n) => setInside({ ...inside, floor: n, room: null })} onRoom={(room) => setInside({ ...inside, room })} onBack={leave} onClose={close} />
  ) : trail ? <TrailInfo trail={trail} found={trailFound} onChange={changeTrail} visiting={Boolean(visit)} onDone={visit && (() => visit.onDone(trail.ids))} onOpenItem={onOpenItem} onClose={close} /> : stops ? (
    <JourneyInfo stops={stops} onClose={close} onWay={(id) => { setStops(null); setSelectedId(id); setWay({ from: "" }); map.current?.goTo(placeById.get(id), cover); }} />
  ) : nearby ? <NearYou here={here} hours={hours} onClose={close} onOpen={(id) => choose(id, true)} onGo={(id) => showWay(ME, here, id)} /> : selected && onPick ? (
    <PickInfo key={selected.id} place={selected} exact={exact} floor={floor} spot={spot} onFloor={setFloor} onPick={onPick} onClose={close} />
  ) : selected ? (
    <PlaceInfo key={selected.id} place={selected} items={byId && (byId.get(selected.id) || [])} kind={kind} desk={{ hours, onHours: setHours, admin }} hot={hot.places?.get(selected.id) || { lost: 0, found: 0, all: 0 }} onOpenItem={onOpenItem} onClose={close}
      canWatch={Boolean(items) && !staff && !part}
      onEnter={() => enter(selected.id, mostItems(selected, byId?.get(selected.id)))} way={way && { from: way.from, here, route, onFrom: setOut, onPlay: no3D ? undefined : playWalk }} onWay={() => setWay({ from: "" })} />
  ) : kind === "hot" ? <HotspotInfo hot={hot} onOpen={(id) => choose(id, true)} onClose={closeHot} /> : null;
  const elsewhere = (!trail && !stops && kind !== "desks" && kind !== "hot" && counts?.get("")) || 0;

  const modes = !no3D && (
    <div className="cm-mode" role="group" aria-label="Kind of map">
      {["2d", "3d"].map((m) => <button key={m} type="button" aria-pressed={mode === m} onClick={() => setMode(m)}>{m.toUpperCase()}</button>)}
    </div>
  );

  return (
    <div ref={whole} className={`cm${wide ? " is-wide" : ""}${part ? ` is-part${laptop ? " is-beside" : ""}` : items ? " has-kinds" : ""}${staff && items ? " is-staff" : ""}${evening ? " is-evening" : ""}${playing ? " is-playing" : ""}${inside ? " is-inside" : ""}${walking ? " is-walking" : ""}`}>
      <div className="cm-outdoors" inert={Boolean(inside)}>{mode === "3d" ? (
        <Guarded onFail={fail}>
          <Suspense fallback={<p className="cm-wait" role="status">Loading the 3D map</p>}>
            {/* On phones the long side of the campus runs up the screen, on laptops across it */}
            <CampusMap3D {...view} key={laptop ? "wide" : "narrow"} homeTurn={laptop ? -1.15 : -0.3} onFail={fail} />
          </Suspense>
        </Guarded>
      ) : <CampusMap2D {...view} />}</div>
      {indoors && (mode === "3d" ? (
        <Guarded onFail={fail}><Suspense fallback={<div className="cm-rooms"><p className="cm-wait" role="status">Opening the building</p></div>}>
          <InsideView {...inside} counts={indoors.counts} dots={indoors.dots} spaces={spaces} onRoom={(room) => setInside((now) => now && { ...now, room })} />
        </Suspense></Guarded>
      ) : <InsidePlan key={inside.id} {...inside} counts={indoors.counts} dots={indoors.dots} spaces={spaces} onRoom={(room) => setInside((now) => now && { ...now, room })} />)}

      {walking ? <WalkPanel game={walking.game} to={selected?.name} onLeave={stopWalk} /> : game ? <ExplorePanel game={game} onLeave={stopPlaying} /> : part ? modes : <div className={`cm-panel${showList ? " has-list" : ""}`}>
        <div className="cm-search">
          <Icon d="M11 19a8 8 0 1 0 0-16 8 8 0 0 0 0 16zM21 21l-4.3-4.3" />
          <input ref={searchBox} type="search" value={text} placeholder="Find a place or room" aria-label="Search a building, room or place" autoComplete="off"
            onFocus={() => { setListOpen(true); if (wide && !trail) close(); }} onChange={(e) => { setText(e.target.value); setListOpen(true); }}
            onKeyDown={(e) => {
              if (e.key === "Enter" && found.length) choose(found[0].id, true);
              else if (e.key === "Enter" && roomsFound.length) openRoom(roomsFound[0]);
              if (e.key === "Escape") { setText(""); setListOpen(false); e.currentTarget.blur(); }
            }} />
          {!wide && listOpen
            ? onPick
              ? <button type="button" className="soft-btn" onClick={() => { setText(""); setListOpen(false); }}>Map</button>
              : <button type="button" className="cm-icon-btn" onClick={() => { setText(""); setListOpen(false); }} aria-label="Close the list"><Icon d="M6 6l12 12M18 6L6 18" /></button>
            : modes}
        </div>
        {items && !visit && (wide || !(way || trail || stops || inside)) && (
          <div className="cm-kinds" role="group" aria-label="Items on the map">
            {kinds.map(([id, label]) => <button key={id} type="button" aria-pressed={kind === id} onClick={() => showKind(id)}>{label}</button>)}
          </div>
        )}
        {!trail && !stops && !inside && !text && !onPick && (wide ? !way : !listOpen && !info) && (items && !staff || !no3D) && (
          <div className="cm-asks">
            {items && !staff && <button type="button" className="cm-ask" onClick={() => { close(); showKind("all"); setTrail({ ids: [], since: "week" }); }}>{TRAIL}Lost something?</button>}
            {!no3D && <button type="button" className="cm-ask" onClick={play}><Icon d="M7 8h10a5 5 0 0 1 4.8 6.3l-.6 2.2a2.3 2.3 0 0 1-4 .9L15.5 15h-7l-1.7 2.4a2.3 2.3 0 0 1-4-.9l-.6-2.2A5 5 0 0 1 7 8zM8 10.5v3M6.5 12h3M16 11v.01M17.5 13v.01" />Explore game</button>}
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
                      {counts?.get(p.id) ? <Tag value={counts.get(p.id)} /> : null}
                    </button>
                  ))}
                </section>
              );
            })}
            {roomsFound.length > 0 && (
              <section>
                <h3>Rooms</h3>
                {roomsFound.map((f) => (
                  <button type="button" key={f.place + f.room.id} className="cm-room-found" onClick={() => openRoom(f)}>
                    <i className={`cm-dot cm-dot-g-${placeById.get(f.place).group}`} /><span>{f.room.title}{f.room.code && f.room.name && `, ${f.room.name}`}<small>{placeById.get(f.place).name}, {f.room.floor ? `${shortFloor(f.room.floor)} floor` : "ground floor"}</small></span>
                  </button>
                ))}
              </section>
            )}
            {!found.length && !roomsFound.length && <p className="cm-none">No place called “{text}” on the map</p>}
            {elsewhere > 0 && !text && <p className="cm-none">{elsewhere === 1 ? "1 more item has" : `${elsewhere} more items have`} a place that is not on this map.</p>}
          </div>
        )}
        {wide && !(overlay && listOpen) && info}
      </div>}

      <p className="cm-credit">Map data <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">© OpenStreetMap contributors</a></p>
      {!playing && !wide && !listOpen && info && <div className="cm-sheet">{info}</div>}
    </div>
  );
}
