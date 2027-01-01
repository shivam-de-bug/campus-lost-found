import { memo, useCallback, useEffect, useImperativeHandle, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { MapControls } from "@react-three/drei";
import { AdditiveBlending, Color, DoubleSide, LessDepth, MOUSE, TOUCH, Vector3 } from "three";
import { details } from "./buildings3d";
import { amphitheatre, nameSpot } from "./amphitheatre3d";
import { equipment, litGround, netLines, netSheets } from "./equipment3d";
import { landmark, signSpot } from "./landmark3d";
import { PinMark } from "./Icon";
import MapTools from "./MapTools";
import { LOWEST, MAX_ZOOM, STEADY, TILT, placeView, shiftOf, standAt, wholeView } from "./camera";
import { LAND_DEPTH, buildings, footpaths, ribbon, grounds, isBehind, land, ringAround, roadEdges, roads } from "./geometry3d";
import { COUNT_WIDE, inOrder, isClear, labels } from "./labels";
import { greenery, groundDetails, paintGround, paintUnder, standing, top3d, under } from "./landscape3d";
import { heightOf, placeById, wall } from "./places";

const COLOURS = ["land", "road", "road-edge", "foot", "garden", "pitch", "court", "sand", "paved", "stone", "sandstone", "brown", "blush", "coral", "cream", "concrete", "glass", "window", "opening", "frame", "trim", "step", "line", "accent", "sail", "solar", "cell", "entry", "lit", "glow", "lawn", "shade", "side", "mown", "mark", "joint", "redstone", "sign", "ink", "brand", "fence", "tree", "trunk", "shrub", "sun", "sky", "bounce", "teaching", "life", "living", "sports", "services", "pick", "name", "roof", "ring", "route", "bloom", "lamp"];
const GROUP_COLOUR = { "student-life": "life" };
const readColours = (el) => {
  const css = getComputedStyle(el);
  return Object.fromEntries(COLOURS.map((c) => [c, css.getPropertyValue(`--map-${c}`).trim()]));
};
const weak = navigator.hardwareConcurrency <= 4 || navigator.deviceMemory <= 4;
const height3d = (place) => (place.levels ? heightOf(place) : 0);
// Where a name is written: on top of the place, but in the amphitheatre on the open floor
const nameOf = (place) => ({ amphitheatre: nameSpot, "iiitd-sign": signSpot }[place.id] || { at: place.at, high: height3d(place) });
const TAP = 8; // px; a press that moves further is a drag

// How far something has come between off (0) and on (1). `draw` is called while it changes, and the map keeps drawing.
const FADE = 0.45; // seconds
function useFade(on, draw) {
  const at = useRef(0), invalidate = useThree((s) => s.invalidate);
  useLayoutEffect(() => { draw(at.current); invalidate(); });
  useFrame((_, delta) => {
    const to = on ? 1 : 0;
    if (at.current === to) return;
    const step = Math.min(delta, 0.05) / FADE;
    at.current = on ? Math.min(1, at.current + step) : Math.max(0, at.current - step);
    draw(at.current * at.current * (3 - 2 * at.current));
    invalidate();
  });
}

// A surface that turns to the selected colour and back
function Surface({ colour, pick, on, part = 0.85, ...more }) {
  const material = useRef(null);
  useFade(on, (k) => material.current.color.set(colour).lerp(new Color(pick), k * part));
  return <meshLambertMaterial ref={material} {...more} />;
}

// A golden band on the ground around the selected place
function Ring({ id, colour, on }) {
  const place = placeById.get(id), geometry = useMemo(() => ringAround(place), [place]), material = useRef(null), mesh = useRef(null);
  useEffect(() => () => geometry.dispose(), [geometry]);
  useFade(on, (k) => { material.current.opacity = k * 0.85; mesh.current.visible = k > 0; });
  return (
    <mesh ref={mesh} geometry={geometry} position-y={place.kind === "building" ? 0.6 : 0.06} raycast={() => null}>
      <meshBasicMaterial ref={material} color={colour} transparent depthFunc={LessDepth} />
    </mesh>
  );
}
function Rings({ colour, selectedId }) {
  const [recent, setRecent] = useState([]); // the last one is still fading when the next appears
  if (selectedId && placeById.get(selectedId).ring && recent[0] !== selectedId) setRecent([selectedId, ...recent.slice(0, 1)]);
  return recent.map((id) => <Ring key={id} id={id} colour={colour} on={id === selectedId} />);
}

const Ground = memo(function Ground({ colours, selectedId, onPick }) {
  const flat = (geometry, name, y) => (
    <mesh geometry={geometry} position-y={y} receiveShadow><meshLambertMaterial color={colours[name]} /></mesh>
  );
  const soil = useMemo(() => paintGround(colours, weak ? 2 : 3.2), [colours]), shade = useMemo(() => paintUnder(colours), [colours]);
  useEffect(() => () => { soil.dispose(); shade.dispose(); }, [soil, shade]);
  return (
    <>
      <mesh position={[under.at[0], -LAND_DEPTH - 0.5, under.at[1]]} rotation-x={-Math.PI / 2} raycast={() => null}>
        <planeGeometry args={under.size} /><meshBasicMaterial map={shade} transparent depthWrite={false} />
      </mesh>
      <mesh geometry={land}><meshLambertMaterial color={colours.side} /></mesh>
      <mesh geometry={top3d} receiveShadow><meshLambertMaterial map={soil} /></mesh>
      {groundDetails.map(({ colour, geometry }) => (
        <mesh key={colour} geometry={geometry} receiveShadow raycast={() => null}><meshLambertMaterial color={colours[colour]} /></mesh>
      ))}
      {standing.map(({ colour, geometry }) => (
        <mesh key={colour} geometry={geometry} castShadow receiveShadow raycast={() => null}><meshLambertMaterial color={colours[colour]} /></mesh>
      ))}
      {grounds.map(({ place, geometry }) => (
        <mesh key={place.id} geometry={geometry} receiveShadow onClick={(e) => onPick(e, place.id)}>
          <Surface colour={colours[place.kind]} pick={colours.pick} on={place.id === selectedId} part={0.55} />
        </mesh>
      ))}
      {flat(roadEdges, "road-edge", 0.3)}
      {flat(roads, "road", 0.4)}
      {flat(footpaths, "foot", 0.5)}
    </>
  );
});

// Many copies of one plant, drawn in one go
const Plants = memo(function Plants({ geometry, at, tints, colour, glow }) {
  const mesh = useRef(null);
  useLayoutEffect(() => {
    at.forEach((m, i) => { mesh.current.setMatrixAt(i, m); if (tints) mesh.current.setColorAt(i, tints[i]); });
    mesh.current.instanceMatrix.needsUpdate = true;
  }, [at, tints]);
  return (
    <instancedMesh ref={mesh} args={[geometry, undefined, at.length]} castShadow receiveShadow frustumCulled={false} raycast={() => null}>
      <meshLambertMaterial color={colour} emissive={glow} />
    </instancedMesh>
  );
});

const Buildings = memo(function Buildings({ colours, selectedId, onPick }) {
  const canvas = useThree((s) => s.gl.domElement);
  return buildings.map(({ place, walls, roofs, edges, colour }) => {
    const own = colours[colour || GROUP_COLOUR[place.group] || place.group], look = { pick: colours.pick, on: place.id === selectedId, vertexColors: true, part: 1 };
    return (
      <group key={place.id} onClick={(e) => onPick(e, place.id)}
        onPointerOver={() => canvas.classList.add("is-over")} onPointerOut={() => canvas.classList.remove("is-over")}>
        <mesh geometry={walls} castShadow receiveShadow><Surface colour={own} {...look} /></mesh>
        <mesh geometry={roofs} castShadow receiveShadow><Surface colour={`#${new Color(own).lerp(new Color(colours.roof), 0.5).getHexString()}`} {...look} part={0.82} /></mesh>
        <lineSegments geometry={edges} raycast={() => null}><lineBasicMaterial color={colours.name} transparent opacity={0.28} /></lineSegments>
      </group>
    );
  });
});

// Not clickable themselves: a click goes through to the building behind
const Details = memo(({ colours }) => details.map(({ colour, geometry }) => (
  <mesh key={colour} geometry={geometry} castShadow={colour === "entry"} receiveShadow raycast={() => null}><meshLambertMaterial color={colours[colour]} emissive={colour === "lit" ? colours.glow : "#000000"} /></mesh>
)));

// The walking route: seen through buildings too, but faintly
function Route({ line, colours }) {
  const [edge, middle] = useMemo(() => [ribbon(line, 3.6, 0.66), ribbon(line, 2.1, 0.7)], [line]);
  useEffect(() => () => { edge.dispose(); middle.dispose(); }, [edge, middle]);
  return (
    <>
      <mesh geometry={edge} raycast={() => null}><meshBasicMaterial color={colours.trim} /></mesh>
      <mesh geometry={middle} raycast={() => null}><meshBasicMaterial color={colours.route} /></mesh>
      <mesh geometry={middle} raycast={() => null} renderOrder={5}><meshBasicMaterial color={colours.route} transparent opacity={0.6} depthTest={false} depthWrite={false} /></mesh>
    </>
  );
}

const Equipment = memo(({ colours }) => (
  <>
    {equipment.map(({ colour, geometry }) => (
      <mesh key={colour} geometry={geometry} castShadow receiveShadow raycast={() => null}><meshLambertMaterial color={colours[colour]} emissive={colour === "lamp" ? colours.glow : "#000000"} /></mesh>
    ))}
    {/* `glow` is black in the light theme, so this shows only in the dark one */}
    <mesh geometry={litGround} raycast={() => null}><meshBasicMaterial color={colours.glow} vertexColors transparent opacity={0.45} blending={AdditiveBlending} depthWrite={false} /></mesh>
    <mesh geometry={netSheets} raycast={() => null}><meshBasicMaterial color={colours.mark} transparent opacity={0.22} side={DoubleSide} depthWrite={false} /></mesh>
    <lineSegments geometry={netLines} raycast={() => null}><lineBasicMaterial color={colours.mark} transparent opacity={0.8} /></lineSegments>
  </>
));

// The amphitheatre and the IIITD sign. `turns` is the colour that shows that it is selected.
function Model({ id, parts, turns, colours, selected, onPick }) {
  return parts.map(({ colour, geometry, edges }) => (
    <group key={colour}>
      <mesh geometry={geometry} castShadow receiveShadow onClick={(e) => onPick(e, id)}>
        <Surface colour={colours[colour]} pick={colours.pick} on={selected && colour === turns} part={0.7} vertexColors={Boolean(geometry.attributes.color)} />
      </mesh>
      {edges && <lineSegments geometry={edges}><lineBasicMaterial color={colours.name} transparent opacity={0.3} /></lineSegments>}
    </group>
  ));
}

// The smallest turn of the map from which no building hides the place
function openTurn(place, { turn, tilt }) {
  if (nameOf(place).turn) return nameOf(place).turn;
  const sides = [0, 1, -1, 2, -2, 3, -3, 4].map((n) => turn + (n * Math.PI) / 4);
  const clear = sides.find((t) => !isBehind(place.at, height3d(place), standAt({ x: 0, z: 0, turn: t, tilt: Math.min(tilt, STEADY) }).normalize().negate()));
  return clear ?? turn;
}

// The turn of the map from which buildings hide the least of a route, the smallest such turn
function clearestTurn(line, { turn, tilt }) {
  const points = line.slice(1).flatMap((b, i) => [0.25, 0.5, 0.75].map((t) => [line[i][0] + (b[0] - line[i][0]) * t, line[i][1] + (b[1] - line[i][1]) * t, Math.hypot(b[0] - line[i][0], b[1] - line[i][1])]));
  const hidden = (t) => {
    const looking = standAt({ x: 0, z: 0, turn: t, tilt: Math.min(tilt, STEADY) }).normalize().negate();
    return points.reduce((sum, [x, y, metres]) => sum + (isBehind([x, y], 1, looking) ? metres : 0), 0);
  };
  const sides = [0, 1, -1, 2, -2, 3, -3, 4].map((n) => turn + (n * Math.PI) / 4).map((t) => [t, hidden(t)]);
  const least = Math.min(...sides.map(([, h]) => h));
  return sides.find(([, h]) => h <= least + 30)[0];
}

// Moves the camera, and after each drawn picture puts the names where their places are
function Director({ control, room, homeTurn, selectedId, counts, here, names, onView, onMoved, onReady, onShown }) {
  const get = useThree((s) => s.get);
  const width = useThree((s) => s.size.width), height = useThree((s) => s.size.height);
  const ready = useThree((s) => Boolean(s.controls));
  const glide = useRef(null);
  const moved = useRef(false);
  const entered = useRef(false); // the camera stands where it should
  const seen = useRef(false);
  const shown = useRef("");
  const spotsNow = useRef(new Map()); // where each name is now, from its place
  const behindNow = useRef(new Set());
  const fresh = useRef(false); // once the map has come to rest, every name may take its best spot again
  const covers = useRef({ time: -1, boxes: [] });

  const home = useCallback(() => wholeView(homeTurn, { width, height }, room), [homeTurn, width, height, room]);
  const now = () => {
    const { controls } = get();
    return { x: controls.target.x, z: controls.target.z, turn: controls.getAzimuthalAngle(), tilt: controls.getPolarAngle(), zoom: controls.object.zoom };
  };
  const put = (v) => {
    const { controls, invalidate } = get(), camera = controls.object;
    controls.target.set(v.x, 0, v.z);
    camera.position.copy(standAt(v));
    camera.zoom = v.zoom;
    camera.updateProjectionMatrix();
    controls.enableDamping = false; // or the rest of an earlier drag would shake the picture
    controls.update();
    controls.enableDamping = true;
    invalidate();
  };
  // `turn` may go more than half way round; without it the short way is taken
  // Moving to a place is what the person asked for and shows where it is, so it also glides with reduced motion
  const go = (to, turn, time) => {
    const from = now();
    const short = from.turn + Math.atan2(Math.sin(to.turn - from.turn), Math.cos(to.turn - from.turn));
    glide.current = { from, to: { ...to, turn: turn ?? short }, t: 0, time: time ?? 0.8 + Math.min(0.8, Math.hypot(to.x - from.x, to.z - from.z) / 400 + Math.abs((turn ?? short) - from.turn) * 0.15) };
    get().invalidate();
  };
  const goTarget = () => glide.current?.to || now();

  // The whole campus, at first and when the screen changes, until somebody moves the map
  useEffect(() => {
    if (!ready) return;
    const view = home(), [right, down] = shiftOf(room);
    get().controls.object.setViewOffset(width, height, -right, -down, width, height);
    get().controls.minZoom = view.zoom * 0.7;
    get().invalidate();
    if (moved.current) return;
    glide.current = null;
    put(view);
    if (!entered.current) { entered.current = true; onReady?.(); }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- `put` only uses what is listed
  }, [ready, home, room, width, height]);

  useEffect(() => {
    if (!ready) return undefined;
    const { controls } = get();
    const start = () => { glide.current = null; moved.current = true; onMoved(true); };
    const inside = () => { // the campus cannot be dragged away
      const { target, object } = controls, { left, right, bottom, top } = wall.box;
      const x = Math.min(right, Math.max(left, target.x)) - target.x, z = Math.min(-bottom, Math.max(-top, target.z)) - target.z;
      if (glide.current || !moved.current || (!x && !z)) return;
      target.x += x; target.z += z; object.position.x += x; object.position.z += z;
    };
    const rest = () => { fresh.current = true; get().invalidate(); };
    controls.addEventListener("start", start);
    controls.addEventListener("end", rest);
    controls.addEventListener("change", inside);
    return () => { controls.removeEventListener("start", start); controls.removeEventListener("end", rest); controls.removeEventListener("change", inside); };
  }, [ready, get, onMoved]);

  useEffect(() => { fresh.current = true; get().invalidate(); }, [counts, here, get]);

  useImperativeHandle(control, () => ({
    goTo: (place, cover = {}, atOnce) => { moved.current = true; onMoved(true); (atOnce ? put : go)(placeView(place, { ...goTarget(), turn: place.whole ? clearestTurn(place.ring, goTarget()) : openTurn(place, goTarget()) }, { width, height }, room, cover, home().zoom)); },
    reset: () => { moved.current = false; onMoved(false); go(home()); },
    zoomBy: (by) => { moved.current = true; onMoved(true); const v = goTarget(); go({ ...v, zoom: Math.min(MAX_ZOOM, Math.max(home().zoom * 0.7, v.zoom * by)) }); },
    turnBy: (by) => {
      const v = goTarget(), turn = v.turn + by;
      // Turning the whole campus keeps all of it in view
      go(moved.current ? { ...v, turn } : wholeView(turn, { width, height }, room, v.tilt), turn);
      onMoved(true);
    },
  }));

  useFrame((state, delta) => {
    const g = glide.current;
    if (g && ready) {
      g.t = Math.min(1, g.t + Math.min(delta, 0.05) / g.time);
      const e = g.t ** 3 * (g.t * (6 * g.t - 15) + 10), mix = (k) => g.from[k] + (g.to[k] - g.from[k]) * e;
      const view = { x: mix("x"), z: mix("z"), turn: mix("turn"), tilt: mix("tilt"), zoom: g.from.zoom * (g.to.zoom / g.from.zoom) ** e };
      if (g.t === 1) { glide.current = null; fresh.current = true; }
      put(view);
    }
    if (!ready) return;
    const { camera, size } = state, point = new Vector3();
    camera.updateMatrixWorld();
    const looking = camera.getWorldDirection(new Vector3());
    const onScreen = (x, h, y) => { point.set(x, h, -y).project(camera); return [((point.x + 1) / 2) * size.width, ((1 - point.y) / 2) * size.height]; };
    // Names keep clear of the panel and buttons that lie on the map; where those are is looked up now and then
    if (state.clock.elapsedTime - covers.current.time > 0.25) {
      const own = state.gl.domElement.getBoundingClientRect();
      covers.current = { time: state.clock.elapsedTime, boxes: [...state.gl.domElement.closest(".cm").querySelectorAll(".cm-panel, .cm-controls, .cm-sheet, .cm-credit, .cm-scale")].map((el) => {
        const b = el.getBoundingClientRect();
        return [b.left - own.left - 3, b.top - own.top - 3, b.right - own.left + 3, b.bottom - own.top + 3];
      }) };
    }
    const taken = [...covers.current.boxes];
    const spots = new Map(labels.map((l) => {
      const { at: [east, north], high } = nameOf(l.place), at = onScreen(east, high, north);
      if (l.pin) taken.push([at[0] - 11, at[1] - 11, at[0] + 11, at[1] + 11]);
      return [l.place.id, at];
    }));
    // A name is not written on the building that hides its place; the signs of gates and parking stay, but faded
    // Looked up again when a glide has ended, so that names do not come and go on the way
    if (!glide.current) behindNow.current = new Set(labels.filter((l) => isBehind(l.place.at, height3d(l.place), looking)).map((l) => l.place.id));
    const hidden = behindNow.current, ease = 1 - Math.exp(-Math.min(delta, 0.05) * 11);
    let settling = false;
    const stems = []; // the lines from raised names down to their roofs
    for (const l of inOrder(selectedId, counts)) {
      const el = names.current.get(l.place.id);
      if (!el) continue;
      const [x, y] = spots.get(l.place.id), tag = l.place.kind === "building" ? 6 : 0, wide = l.wide + tag + (counts?.get(l.place.id) ? COUNT_WIDE : 0), tall = l.tall + tag;
      const boxes = l.pin
        ? [[x, y + 12 + tall / 2], [x + 12 + wide / 2, y], [x - 12 - wide / 2, y], [x, y - 12 - tall / 2]]
        : [...(tag ? [-22, -34, -46] : []).map((d) => [x, y + d - tall / 2]), ...(nameOf(l.place).turn ? [-12, -20] : [0, 12, -12]).map((d) => [x, y + d]), ...[0.5, 0].flatMap((part) => {
            const { at: [east, north], high } = nameOf(l.place), [lx, ly] = onScreen(east, part * high, north); // lower on the same building
            return [[lx, ly], [lx - 16, ly], [lx + 16, ly]];
          })];
      const behind = l.place.id !== selectedId && hidden.has(l.place.id), last = spotsNow.current.get(l.place.id);
      const fits = ([cx, cy]) => cx - wide / 2 > 2 && cx + wide / 2 < size.width - 2 && cy - tall / 2 > 2 && cy + tall / 2 < size.height - 2 && isClear([cx - wide / 2, cy - tall / 2, cx + wide / 2, cy + tall / 2], taken);
      // A name stays where it is as long as it fits there, and otherwise slides to its next spot
      const order = last?.seen && !fresh.current && last.spot < boxes.length ? [last.spot, ...boxes.keys()] : [...boxes.keys()];
      const chosen = !behind ? order.find((i) => fits(boxes[i])) : undefined, spot = boxes[chosen];
      const want = spot ? [spot[0] - x, spot[1] - y] : last?.off || [0, 0];
      const off = last?.seen ? last.off.map((v, i) => (Math.abs(want[i] - v) < 0.4 ? want[i] : v + (want[i] - v) * ease)) : want;
      if (off[0] !== want[0] || off[1] !== want[1]) settling = true;
      spotsNow.current.set(l.place.id, { off, spot: chosen ?? last?.spot ?? 0, seen: Boolean(spot) });
      const cx = x + off[0], cy = y + off[1];
      const own = spot && [spot[0] - wide / 2, spot[1] - tall / 2, spot[0] + wide / 2, spot[1] + tall / 2];
      if (own) taken.push(own);
      if (tag) {
        const stem = -off[1] - tall / 2;
        el.name.style.setProperty("--stem", `${Math.max(0, stem)}px`);
        stems.push({ el: el.name, own, line: stem > 6 && Math.abs(off[0]) < 2 && [x - 2, cy + tall / 2 + 1, x + 2, y] });
      }
      el.name.style.opacity = spot ? 1 : 0;
      el.name.style.transform = `translate(${cx}px, ${cy}px) translate(-50%, -50%)`;
      if (el.pin) {
        el.pin.style.opacity = behind ? 0.5 : 1; // it is there, but at the back of the building
        el.pin.style.transform = `translate(${x}px, ${y}px) translate(-50%, -50%)`;
      }
    }
    const dot = state.gl.domElement.closest(".cm").querySelector(".cm-here3d");
    if (here && dot) { const [x, y] = onScreen(here[0], 1, here[1]); dot.style.transform = `translate(${x}px, ${y}px) translate(-50%, -50%)`; }
    // A line that would cross another name is left out
    for (const { el, own, line } of stems) el.style.setProperty("--held", line && isClear(line, taken.filter((t) => t !== own)) ? 1 : 0);
    fresh.current = false;
    if (settling) state.invalidate();
    const turn = state.controls.getAzimuthalAngle(), key = `${camera.zoom.toFixed(3)} ${turn.toFixed(3)}`;
    if (key !== shown.current) { shown.current = key; onView({ k: camera.zoom, turn }); }
    if (entered.current && !seen.current) { seen.current = true; requestAnimationFrame(onShown); } // after this picture is drawn
  });
  return null;
}

// The buttons and the scale, on their own so that moving the map does not redraw the rest of the page
function LiveTools({ ref, homeTurn, ...more }) {
  const [view, setView] = useState({ k: 1, turn: homeTurn });
  useImperativeHandle(ref, () => ({ show: setView }), []);
  return <MapTools k={view.k} turn={view.turn} {...more} />;
}

// The campus in 3D. It is only drawn again when something moves or changes.
export default function CampusMap3D({ ref: control, room, homeTurn, selectedId, counts, route, here, onSelect, onReset, onReady, onNear, onFail }) {
  const box = useRef(null);
  const names = useRef(new Map());
  const stage = useRef(null);
  const open = useRef(true);
  const [colours, setColours] = useState(null);
  const tools = useRef(null);
  const [moved, setMoved] = useState(false);
  const [shown, setShown] = useState(false);

  useEffect(() => {
    open.current = true;
    return () => { open.current = false; };
  }, []);

  useEffect(() => {
    const read = () => setColours(readColours(box.current));
    read();
    const watch = new MutationObserver(read);
    watch.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    return () => watch.disconnect();
  }, []);

  useImperativeHandle(control, () => ({ goTo: (...a) => stage.current?.goTo(...a), reset: () => stage.current?.reset() }));
  const choose = useRef(onSelect);
  useEffect(() => { choose.current = onSelect; });
  const pick = useCallback((e, id) => {
    if (e.delta > TAP) return;
    e.stopPropagation();
    choose.current(id);
  }, []);
  const show = useCallback(() => setShown(true), []);
  const showView = useCallback((v) => tools.current?.show(v), []);
  const keep = (id, part) => (el) => {
    const own = names.current.get(id) || {};
    if (el) names.current.set(id, { ...own, [part]: el }); else names.current.delete(id);
  };

  return (
    <div ref={box} className={`cm-canvas cm-stage${shown ? " is-shown" : ""}`}>
      {!shown && <p className="cm-wait" role="status">Loading the 3D map</p>}
      {colours && (
        <Canvas orthographic flat shadows={weak ? "basic" : "percentage"} frameloop="demand" dpr={[1, weak ? 1.5 : 2]}
          camera={{ near: 1, far: 2400, zoom: 1, position: standAt({ x: 0, z: 0, turn: homeTurn, tilt: TILT }) }}
          onPointerMissed={(e) => { if (e.type === "click") onSelect(null); }}
          onCreated={({ gl }) => {
            gl.shadowMap.autoUpdate = false; // nothing on the campus moves, so the shadows are made once
            gl.shadowMap.needsUpdate = true;
            // Closing the 3D map ends its drawing too, which is no failure
            gl.domElement.addEventListener("webglcontextlost", () => { if (open.current) onFail(); });
          }}>
          <hemisphereLight color={colours.sky} groundColor={colours.bounce} intensity={1.6} />
          <directionalLight position={[-260, 380, 250]} color={colours.sun} intensity={1.95} castShadow shadow-mapSize={weak ? [1024, 1024] : [4096, 4096]} shadow-normalBias={0.5} shadow-radius={4}>
            <orthographicCamera attach="shadow-camera" args={[-380, 380, 380, -380, 1, 1200]} />
          </directionalLight>
          <directionalLight position={[260, 120, -250]} color={colours.sky} intensity={0.8} /> {/* keeps the shaded walls readable */}
          <Ground colours={colours} selectedId={selectedId} onPick={pick} />
          <Rings colour={colours.ring} selectedId={selectedId} />
          {greenery.map((g) => <Plants key={g.colour} {...g} colour={colours[g.colour]} glow={g.colour === "lamp" ? colours.glow : undefined} />)}
          <Model id="amphitheatre" parts={amphitheatre} turns="step" colours={colours} selected={selectedId === "amphitheatre"} onPick={pick} />
          <Model id="iiitd-sign" parts={landmark} turns="redstone" colours={colours} selected={selectedId === "iiitd-sign"} onPick={pick} />
          <Equipment colours={colours} />
          {route && <Route line={route.line} colours={colours} />}
          <Details colours={colours} />
          <Buildings colours={colours} selectedId={selectedId} onPick={pick} />
          <MapControls makeDefault rotateSpeed={0.7} enableDamping dampingFactor={0.12} zoomToCursor maxZoom={MAX_ZOOM} minPolarAngle={0.02} maxPolarAngle={LOWEST}
            mouseButtons={{ LEFT: MOUSE.ROTATE, MIDDLE: MOUSE.PAN, RIGHT: MOUSE.PAN }} touches={{ ONE: TOUCH.ROTATE, TWO: TOUCH.DOLLY_PAN }} />
          <Director control={stage} room={room} homeTurn={homeTurn} selectedId={selectedId} counts={counts} here={here} names={names} onView={showView} onMoved={setMoved} onReady={onReady} onShown={show} />
        </Canvas>
      )}
      <div className="cm-names" aria-hidden="true">
        {here && <i className="cm-here3d" />}
        {labels.map(({ place, lines, pin }) => (
          <div key={place.id}>
            {pin && (
              <span ref={keep(place.id, "pin")} className={`cm-pin3d${place.id === selectedId ? " is-selected" : ""}`} onClick={() => onSelect(place.id)}>
                <svg viewBox="-11 -11 22 22" width="22" height="22" className={`cm-pin cm-pin-${place.kind}`}><circle r="9" /><PinMark kind={place.kind} /></svg>
              </span>
            )}
            <span ref={keep(place.id, "name")} className={`cm-name3d is-${place.kind}${place.id === selectedId ? " is-selected" : ""}`}><span>{lines.map((t) => <span key={t}>{t}</span>)}</span>{counts?.get(place.id) > 0 && <b>{counts.get(place.id)}</b>}</span>
          </div>
        ))}
      </div>
      <LiveTools ref={tools} homeTurn={homeTurn} onNear={onNear} onZoom={(by) => stage.current?.zoomBy(by)} onTurn={(by) => stage.current?.turnBy(by)} onReset={onReset} resetOff={!moved && !selectedId} />
    </div>
  );
}
