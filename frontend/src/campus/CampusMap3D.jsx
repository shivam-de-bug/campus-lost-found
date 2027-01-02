import { memo, useCallback, useEffect, useImperativeHandle, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { MapControls } from "@react-three/drei";
import { Color, CustomBlending, DoubleSide, DstColorFactor, FrontSide, MOUSE, OneFactor, TOUCH, Vector3, ZeroFactor } from "three";
import { details } from "./buildings3d";
import { amphitheatre, nameSpot } from "./amphitheatre3d";
import { equipment, litGround, netLines, netSheets } from "./equipment3d";
import { bankParts } from "./banks3d";
import { gateParts } from "./gates3d";
import { extras, guards, paintPlates, plates } from "./extras3d";
import { fencePanes, fenceWire, sportsParts } from "./sports3d";
import { landmark, signSpot } from "./landmark3d";
import { PinMark, Tag } from "./Icon";
import { baseOf, levelAt } from "./levels";
import MapTools from "./MapTools";
import { toggleMoves, useMoves } from "./moving";
import { LOWEST, MAX_ZOOM, STEADY, TILT, followView, placeView, shiftOf, standAt, wholeView, zoomView } from "./camera";
import { LAND_DEPTH, apronShapes, buildings, footpaths, ribbon, grounds, isBehind, land, roadEdges, roads } from "./geometry3d";
import { COUNT_WIDE, inOrder, isClear, labels } from "./labels";
import { greenery, groundDetails, paintGround, paintUnder, standing, top3d, under } from "./landscape3d";
import Animals from "./Animals";
import { leafy, wind } from "./foliage";
import { lampsOn, tintWhite, watched, watches } from "./gait";
import Explorer from "./Explorer";
import Others from "./Others";
import Street from "./Street";
import { SEES } from "./streetCamera";
import MistDrops from "./MistDrops";
import Movers from "./Movers";
import RailScene from "./RailScene";
import StationTag from "./StationTag";
import { boxOfTag, range, stations, tagSpots } from "./railways";
import { DECK } from "./trains";
import { holdBeat, playBeat } from "./beat";
import { onDetail } from "./detail";
import Painter from "./Painter";
import Glows from "./Glow";
import { useFade } from "./fade";
import { isChanged, stillness } from "./stillness";
import { keepNear, nearCopies, nearTriangles } from "./near";
import { cutHole } from "./seeThrough";
import { brick, glazed, hollow, slabs } from "./facade";
import { kiosks } from "./kiosks";
import { kioskParts, kioskPeople, paintSigns } from "./kiosks3d";
import { parkedVehicles } from "./vehicles3d";
import { heightOf, isIn, placeById, places } from "./places";

const COLOURS = ["air", "zenith", "land", "road", "road-edge", "foot", "garden", "pitch", "court", "apron", "strip", "tank", "mist", "parking", "charging", "rock", "boulder", "tuft", "sand", "paved", "stone", "sandstone", "brown", "blush", "coral", "redstone", "cream", "concrete", "glass", "window", "opening", "frame", "trim", "step", "line", "accent", "sail", "solar", "cell", "entry", "lit", "glow", "flood", "rail", "lawn", "shade", "side", "mown", "mark", "joint", "redstone", "sign", "ink", "brand", "fence", "tree", "trunk", "shrub", "sun", "sky", "bounce", "teaching", "life", "living", "sports", "services", "pick", "name", "roof", "ring", "route", "bloom", "flower", "lamp", "gravel", "sleeper", "track", "mast", "violet", "canopy", "heat-low", "heat-high", "cold"];
const GROUP_COLOUR = { "student-life": "life" };
const readColours = (el) => {
  const css = getComputedStyle(el);
  return Object.fromEntries(COLOURS.map((c) => [c, css.getPropertyValue(`--map-${c}`).trim()]));
};
const heatColour = (colours, k) => `#${new Color(colours["heat-low"]).lerp(new Color(colours["heat-high"]), k).getHexString()}`;
const weak = navigator.hardwareConcurrency <= 4 || navigator.deviceMemory <= 4;
const height3d = (place) => baseOf(place) + (place.levels ? heightOf(place) : 0);
// Where a name is written: on top of the place, but in the amphitheatre on the open floor
const nameOf = (place) => {
  const own = { amphitheatre: nameSpot, "iiitd-sign": signSpot }[place.id];
  return own ? { ...own, high: own.high + baseOf(place) } : { at: place.at, high: height3d(place) };
};
// A marked spot in a building is shown on its roof
const heightAt = (at) => { const place = places.find((p) => p.kind === "building" && (isIn(at, p.ring) || (p.wing && isIn(at, p.wing)))); return place ? height3d(place) : levelAt(at) + 0.5; };
const sharpAt = (v) => Math.round(v * 4) / 4; // letters between two pixels look soft
const STEM = 50; // px; as long as the line below a name is before it is stretched
const TAP = 8; // px; a press that moves further is a drag

// A surface that gets a little lighter while it is selected
function Surface({ colour, pick, on, part = 0.25, ...more }) {
  const material = useRef(null);
  useFade(on, (k) => material.current.color.set(colour).lerp(new Color(pick), k * part));
  return <meshLambertMaterial ref={material} onBeforeCompile={cutHole} {...more} />;
}

// A large surface, of which the game draws only what is near
function Part({ geometry, children, ...more }) {
  useLayoutEffect(() => keepNear(nearTriangles(geometry)), [geometry]);
  return <mesh geometry={geometry} {...more}>{children}</mesh>;
}

const Ground = memo(function Ground({ colours, heat, selectedId, onPick }) {
  const flat = (geometry, name, y) => (
    <Part geometry={geometry} position-y={y} receiveShadow><meshLambertMaterial color={colours[name]} /></Part>
  );
  const soil = useMemo(() => paintGround(colours, weak ? 2 : 3.2), [colours]), shade = useMemo(() => paintUnder(colours), [colours]);
  useEffect(() => () => { soil.dispose(); shade.dispose(); }, [soil, shade]);
  return (
    <>
      <mesh position={[under.at[0], -LAND_DEPTH - 0.5, under.at[1]]} rotation-x={-Math.PI / 2} raycast={() => null}>
        <planeGeometry args={under.size} /><meshBasicMaterial map={shade} transparent depthWrite={false} />
      </mesh>
      <mesh geometry={land}><meshLambertMaterial color={colours.side} /></mesh>
      <Part geometry={top3d} receiveShadow><meshLambertMaterial map={soil} /></Part>
      {groundDetails.map(({ colour, geometry }) => (
        <Part key={colour} geometry={geometry} receiveShadow raycast={() => null}><meshLambertMaterial color={colours[colour]} /></Part>
      ))}
      {standing.map(({ colour, geometry }) => (
        <Part key={colour} geometry={geometry} castShadow receiveShadow raycast={() => null}><meshLambertMaterial color={colours[colour]} /></Part>
      ))}
      {apronShapes.map(({ colour, geometry }) => (
        <mesh key={geometry.uuid} geometry={geometry} receiveShadow raycast={() => null}><meshLambertMaterial color={colours[colour]} /></mesh>
      ))}
      {grounds.map(({ place, geometry }) => (
        <mesh key={place.id} geometry={geometry} receiveShadow onClick={(e) => onPick(e, place.id)}>
          <Surface colour={heat?.has(place.id) ? heatColour(colours, heat.get(place.id)) : colours[place.kind]} pick="#ffffff" on={place.id === selectedId} part={0} />
        </mesh>
      ))}
      {flat(roadEdges, "road-edge", 0.3)}
      {flat(roads, "road", 0.5)}
      {flat(footpaths, "foot", 0.4)}
    </>
  );
});

// The wind in the leaves. It does not draw the map again by itself: it blows while something else moves, and waits while the
// campus is shown from its kept picture.
function Wind() {
  useFrame((_, delta) => { const much = Math.min(delta, 0.05); watched.value += much; if (!stillness.isKept) wind.value += much; });
  return null;
}

// Many copies of one plant, drawn in one go
const Plants = memo(function Plants({ name, geometry, at, tints, colour, glow, meshes, small, painted, leaves, isAwake }) {
  const mesh = useRef(null);
  useEffect(() => { const all = meshes?.current; all?.set(name, mesh.current); return () => { all?.delete(name); }; }, [meshes, name]);
  useLayoutEffect(() => {
    at.forEach((m, i) => { mesh.current.setMatrixAt(i, m); if (tints) mesh.current.setColorAt(i, tints[i]); });
    mesh.current.instanceMatrix.needsUpdate = true;
    return keepNear(nearCopies(mesh.current));
  }, [at, tints]);
  useLayoutEffect(() => { const { far } = geometry.userData; return far && onDetail((isFar) => { mesh.current.geometry = isFar ? far : geometry; isChanged(); }); }, [geometry]);
  return (
    <instancedMesh ref={mesh} args={[geometry, undefined, at.length]} castShadow={!small} receiveShadow frustumCulled={false} raycast={() => null}>
      {leaves ? <meshLambertMaterial color={colour} {...leafy()} /> : <meshLambertMaterial color={colour} emissive={glow} vertexColors={Boolean(painted)} {...(painted && { onBeforeCompile: isAwake ? watches : tintWhite })} side={small ? DoubleSide : FrontSide} />}
    </instancedMesh>
  );
});

const BRICKS = new Set(["brown", "blush", "coral", "redstone"]);
const Buildings = memo(function Buildings({ colours, heat, selectedId, onPick }) {
  const canvas = useThree((s) => s.gl.domElement);
  return buildings.filter((b) => !b.isKiosk).map(({ place, walls, roofs, edges, colour }) => {
    const own = !heat ? colours[colour || GROUP_COLOUR[place.group] || place.group] : heat.has(place.id) ? heatColour(colours, heat.get(place.id)) : colours.cold, look = { pick: "#ffffff", on: place.id === selectedId, vertexColors: true, onBeforeCompile: BRICKS.has(colour) ? brick : slabs };
    return (
      <group key={place.id} onClick={(e) => onPick(e, place.id)}
        onPointerOver={() => canvas.classList.add("is-over")} onPointerOut={() => canvas.classList.remove("is-over")}>
        <mesh geometry={walls} castShadow receiveShadow><Surface colour={own} {...look} /></mesh>
        <mesh geometry={roofs} castShadow receiveShadow><Surface colour={`#${new Color(own).lerp(new Color(colours.roof), 0.5).getHexString()}`} {...look} /></mesh>
        <lineSegments geometry={edges} raycast={() => null}><lineBasicMaterial onBeforeCompile={cutHole} color={colours.name} transparent opacity={0.28} /></lineSegments>
      </group>
    );
  });
});

// The Nescafe kiosks and the tapri, whose lamps and shelves shine in the dark look
const shines = (shader) => {
  cutHole(shader);
  shader.uniforms.lampsOn = lampsOn;
  shader.fragmentShader = shader.fragmentShader.replace("void main() {", "uniform float lampsOn;\nvoid main() {").replace("#include <emissivemap_fragment>", "#include <emissivemap_fragment>\n  totalEmissiveRadiance += diffuseColor.rgb * lampsOn * 0.7;");
};
const Kiosks = memo(function Kiosks({ colours, heat, onPick }) {
  const words = useMemo(() => paintSigns(), []), canvas = useThree((s) => s.gl.domElement);
  useEffect(() => () => words.dispose(), [words]);
  const own = { castShadow: true, receiveShadow: true, onPointerOver: () => canvas.classList.add("is-over"), onPointerOut: () => canvas.classList.remove("is-over") };
  const colourOf = (id) => (!heat ? colours.flower : heat.has(id) ? heatColour(colours, heat.get(id)) : colours.cold);
  return (
    <>
      {kioskParts.solid.map(({ id, geometry }) => <Part key={id} geometry={geometry} {...own} onClick={(e) => onPick(e, id)}><meshLambertMaterial color={colourOf(id)} vertexColors onBeforeCompile={cutHole} /></Part>)}
      {kioskParts.lit.map(({ id, geometry }) => <Part key={id} geometry={geometry} {...own} castShadow={false} onClick={(e) => onPick(e, id)}><meshLambertMaterial color={colourOf(id)} vertexColors onBeforeCompile={shines} /></Part>)}
      {kioskParts.signs.map(({ id, geometry }) => <Part key={id} geometry={geometry} {...own} castShadow={false} onClick={(e) => onPick(e, id)}><meshLambertMaterial color={colours.flower} map={words} onBeforeCompile={shines} /></Part>)}
    </>
  );
});

// Not clickable themselves: a click goes through to the building behind
const MADE_OF = { window: glazed, lit: glazed, glass: glazed, opening: hollow }, FLAT = new Set(["window", "lit", "glass", "opening", "solar", "cell", "line"]);
const Details = memo(({ colours }) => details.map(({ colour, geometry }) => (
  <Part key={colour} geometry={geometry} castShadow={!FLAT.has(colour)} receiveShadow raycast={() => null}><meshLambertMaterial onBeforeCompile={MADE_OF[colour] || cutHole} color={colours[colour]} emissive={colour === "lit" ? colours.glow : "#000000"} /></Part>
)));

// The walking route: seen through buildings too, but faintly. While it is walked, a narrow line on the ground
function Route({ line, colours, isWalked }) {
  const [edge, middle] = useMemo(() => (isWalked ? [ribbon(line, 0.9, 0.62), ribbon(line, 0.6, 0.64)] : [ribbon(line, 3.6, 0.66), ribbon(line, 2.1, 0.7)]), [line, isWalked]);
  useEffect(() => () => { edge.dispose(); middle.dispose(); }, [edge, middle]);
  return (
    <>
      <mesh geometry={edge} raycast={() => null}><meshBasicMaterial color={colours.trim} /></mesh>
      <mesh geometry={middle} raycast={() => null}><meshBasicMaterial color={colours.route} /></mesh>
      {!isWalked && <mesh geometry={middle} raycast={() => null} renderOrder={5}><meshBasicMaterial color={colours.route} transparent opacity={0.6} depthTest={false} depthWrite={false} /></mesh>}
    </>
  );
}

// The hostel's entry and the bronze plates of the batches
const Extras = memo(function Extras({ colours }) {
  const words = useMemo(() => paintPlates(), []);
  useEffect(() => () => words.dispose(), [words]);
  return (
    <>
      {extras.map(({ colour, geometry }) => <Part key={colour} geometry={geometry} castShadow receiveShadow raycast={() => null}><meshLambertMaterial onBeforeCompile={cutHole} color={colours[colour]} /></Part>)}
      {gateParts.map(({ colour, geometry }) => <Part key={colour} geometry={geometry} castShadow receiveShadow raycast={() => null}><meshLambertMaterial onBeforeCompile={cutHole} color={colours[colour]} emissive={colour === "lamp" ? colours.glow : "#000000"} /></Part>)}
      {bankParts.map(({ colour, geometry }) => <Part key={colour} geometry={geometry} castShadow receiveShadow raycast={() => null}><meshLambertMaterial side={DoubleSide} onBeforeCompile={cutHole} color={colours[colour]} /></Part>)}
      {plates && <mesh geometry={plates.face} receiveShadow raycast={() => null}><meshLambertMaterial map={words} side={DoubleSide} /></mesh>}
      {plates && <mesh geometry={plates.side} raycast={() => null}><meshLambertMaterial color="#5a3a1c" side={DoubleSide} /></mesh>}
    </>
  );
});

const Equipment = memo(({ colours }) => (
  <>
    {equipment.map(({ colour, geometry }) => (
      <Part key={colour} geometry={geometry} castShadow receiveShadow raycast={() => null}><meshLambertMaterial onBeforeCompile={cutHole} color={colours[colour]} emissive={colour === "lamp" ? colours.glow : "#000000"} /></Part>
    ))}
    {/* `flood` is black in the light theme, so the floodlights show only in the dark one. They make the ground itself brighter. */}
    {sportsParts.map(({ colour, geometry }) => (
      <Part key={colour} geometry={geometry} castShadow receiveShadow raycast={() => null}><meshLambertMaterial side={DoubleSide} onBeforeCompile={cutHole} color={colours[colour]} emissive={new Color(colours.flood).multiply(new Color(colours[colour])).multiplyScalar(0.45)} /></Part>
    ))}
    <mesh geometry={litGround} raycast={() => null}><meshBasicMaterial color={colours.flood} side={DoubleSide} vertexColors transparent blending={CustomBlending} blendSrc={DstColorFactor} blendDst={OneFactor} blendSrcAlpha={ZeroFactor} blendDstAlpha={OneFactor} depthWrite={false} /></mesh>
    <mesh geometry={fencePanes} raycast={() => null}><meshBasicMaterial color={colours.rail} transparent opacity={0.14} side={DoubleSide} depthWrite={false} /></mesh>
    <lineSegments geometry={fenceWire} raycast={() => null}><lineBasicMaterial color={colours.rail} transparent opacity={0.6} /></lineSegments>
    <mesh geometry={netSheets} raycast={() => null}><meshBasicMaterial color={colours.mark} transparent opacity={0.22} side={DoubleSide} depthWrite={false} /></mesh>
    <lineSegments geometry={netLines} raycast={() => null}><lineBasicMaterial color={colours.mark} transparent opacity={0.8} /></lineSegments>
  </>
));

// The amphitheatre and the IIITD sign. `turns` is the part that gets lighter while it is selected.
function Model({ id, parts, turns, colours, selected, onPick }) {
  return parts.map(({ colour, geometry, edges }) => (
    <group key={colour} position-y={baseOf(placeById.get(id))}>
      <mesh geometry={geometry} castShadow receiveShadow onClick={(e) => onPick(e, id)}>
        <Surface colour={colours[colour]} pick="#ffffff" on={selected && colour === turns} part={0.15} vertexColors={Boolean(geometry.attributes.color)} />
      </mesh>
      {edges && <lineSegments geometry={edges}><lineBasicMaterial color={colours.name} transparent opacity={0.3} /></lineSegments>}
    </group>
  ));
}

// The smallest turn of the map from which no building hides the place
function openTurn(place, { turn, tilt }) {
  const looking = (t) => standAt({ x: 0, z: 0, turn: t, tilt: Math.min(tilt, STEADY) }).normalize().negate();
  const kiosk = kiosks.find((k) => k.id === place.id);
  if (kiosk) { // its counter is the thing to see
    const [a, b] = kiosk.at(0, 0), [x, y] = kiosk.at(0, 1), front = Math.atan2(x - a, b - y), spots = [-0.7, -0.35, 0, 0.35, 0.7].map((n) => kiosk.at(kiosk.half * n, 1)).concat([kiosk.at(0, 3.5)]);
    const hidden = [0.5, -0.5, 0.25, -0.25, 0.8, -0.8, 1.05, -1.05].map((n) => [front + n, spots.filter((p) => isBehind(p, levelAt(p) - 0.4, looking(front + n))).length]);
    return hidden.reduce((best, now) => (now[1] < best[1] ? now : best))[0];
  }
  if (nameOf(place).turn) return nameOf(place).turn;
  const sides = [0, 1, -1, 2, -2, 3, -3, 4].map((n) => turn + (n * Math.PI) / 4);
  const clear = sides.find((t) => !isBehind(place.at, height3d(place), looking(t)));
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

// The map turns around what is seen in its middle, and not around a point below it: how high that lies
const seenHigh = ({ x, z, turn, tilt }) => {
  const far = Math.tan(tilt);
  for (let h = 40; h > 0; h -= 0.5) if (heightAt([x + h * far * Math.sin(turn), -z - h * far * Math.cos(turn)]) >= h) return h;
  return 0;
};
// Where the camera looks at the ground level 0. Its target may be higher up on the same line
const viewOf = (controls) => {
  const { target, object } = controls, turn = controls.getAzimuthalAngle(), tilt = controls.getPolarAngle(), far = target.y * Math.tan(tilt);
  return { x: target.x - far * Math.sin(turn), z: target.z - far * Math.cos(turn), turn, tilt, zoom: object.zoom };
};
function liftTarget(controls) {
  const v = viewOf(controls), high = seenHigh(v), far = high * Math.tan(v.tilt), to = new Vector3(v.x + far * Math.sin(v.turn), high, v.z + far * Math.cos(v.turn));
  controls.object.position.add(to).sub(controls.target);
  controls.target.copy(to);
}

const lift = (e) => liftTarget(e.target); // always the same function: with a new one the controls begin anew, and a drag would stop
// They belong to the camera of the map, also while the game looks through another one
function Controls(more) {
  const get = useThree((s) => s.get), [camera] = useState(() => get().camera);
  return <MapControls camera={camera} onStart={lift} {...more} />;
}

// Moves the camera, and after each drawn picture puts the names where their places are
function Director({ control, game, room, homeTurn, selectedId, counts, here, spot, names, pointsOut, onView, onMoved, onReady, onShown }) {
  const get = useThree((s) => s.get);
  const width = useThree((s) => s.size.width), height = useThree((s) => s.size.height);
  const ready = useThree((s) => Boolean(s.controls));
  const glide = useRef(null);
  const follows = useRef(null); // the game, and the view that it began from
  const moved = useRef(false);
  const covered = useRef(null); // what the panels beside the chosen place cover
  const entered = useRef(false); // the camera stands where it should
  const seen = useRef(false);
  const shown = useRef("");
  const spotsNow = useRef(new Map()); // where each name is now, from its place
  const behindNow = useRef(new Set());
  const lookedAt = useRef(-1);
  const fresh = useRef(false); // once the map has come to rest, every name may take its best spot again
  const isBehindOld = useRef(false); // the camera has moved since it was looked up what is behind a building
  const covers = useRef({ time: -1, boxes: [] });
  const settled = useRef({ key: "", time: 0 }); // nothing to do for the names while only animals move
  useLayoutEffect(() => { settled.current.key = ""; });

  const home = useCallback(() => wholeView(homeTurn, { width, height }, room), [homeTurn, width, height, room]);
  const now = () => {
    return viewOf(get().controls);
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
    get().controls.minZoom = view.zoom * 0.45;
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
      const { target, object } = controls, { left, right, bottom, top } = range, v = viewOf(controls);
      const x = Math.min(right, Math.max(left, v.x)) - v.x, z = Math.min(-bottom, Math.max(-top, v.z)) - v.z;
      if (follows.current || glide.current || !moved.current || (!x && !z)) return;
      target.x += x; target.z += z; object.position.x += x; object.position.z += z;
    };
    const rest = () => { fresh.current = true; get().invalidate(); };
    controls.addEventListener("start", start);
    controls.addEventListener("end", rest);
    controls.addEventListener("change", inside);
    return () => { controls.removeEventListener("start", start); controls.removeEventListener("end", rest); controls.removeEventListener("change", inside); };
  }, [ready, get, onMoved]);

  useEffect(() => {
    if (!game || !ready) return undefined;
    glide.current = null; moved.current = true;
    follows.current = { game, t: 0 };
    return () => { follows.current = null; };
  }, [game, ready]);

  useEffect(() => { fresh.current = true; get().invalidate(); }, [counts, here, spot, get]);

  useImperativeHandle(control, () => ({
    goTo: (place, cover = {}, atOnce) => { covered.current = cover; moved.current = true; onMoved(true); (atOnce ? put : go)(placeView(place, { ...goTarget(), turn: place.whole ? clearestTurn(place.ring, goTarget()) : openTurn(place, goTarget()) }, { width, height }, room, cover, home().zoom)); },
    reset: () => { covered.current = null; moved.current = false; onMoved(false); go(home()); },
    zoomBy: (by) => { moved.current = true; onMoved(true); const v = goTarget(), zoom = Math.min(MAX_ZOOM, Math.max(home().zoom * 0.7, v.zoom * by)); go(covered.current ? zoomView(v, zoom, room, covered.current) : { ...v, zoom }); },
    turnBy: (by) => {
      const v = goTarget(), turn = v.turn + by, far = seenHigh(v) * Math.tan(v.tilt);
      // Turning the whole campus keeps all of it in view
      go(moved.current ? { ...v, turn, x: v.x + far * (Math.sin(v.turn) - Math.sin(turn)), z: v.z + far * (Math.cos(v.turn) - Math.cos(turn)) } : wholeView(turn, { width, height }, room, v.tilt), turn);
      onMoved(true);
    },
  }));

  useFrame((state, delta) => {
    const g = glide.current, f = follows.current;
    if (f && ready && entered.current) { // from where the map was down to the player, and then with them
      f.from ??= now();
      f.t = Math.min(1, f.t + Math.min(delta, 0.05) / 1.5);
      const to = followView(f.game.cam, f.game.cam.tilt), e = f.t * f.t * (3 - 2 * f.t), mix = (a, b) => a + (b - a) * e;
      if (f.t < 1) to.turn = f.from.turn + Math.atan2(Math.sin(to.turn - f.from.turn), Math.cos(to.turn - f.from.turn));
      put(f.t === 1 ? to : { x: mix(f.from.x, to.x), z: mix(f.from.z, to.z), turn: mix(f.from.turn, to.turn), tilt: mix(f.from.tilt, to.tilt), zoom: f.from.zoom * (to.zoom / f.from.zoom) ** e });
    } else if (g && ready) {
      g.t = Math.min(1, g.t + Math.min(delta, 0.05) / g.time);
      const e = g.t ** 3 * (g.t * (6 * g.t - 15) + 10), mix = (k) => g.from[k] + (g.to[k] - g.from[k]) * e;
      const view = { x: mix("x"), z: mix("z"), turn: mix("turn"), tilt: mix("tilt"), zoom: g.from.zoom * (g.to.zoom / g.from.zoom) ** e };
      if (g.t === 1) { glide.current = null; fresh.current = true; }
      put(view);
    }
    if (!ready) return;
    const { camera, size } = state, point = new Vector3();
    camera.updateMatrixWorld();
    const stands = `${camera.matrixWorld.elements.map((n) => n.toFixed(4))} ${camera.zoom} ${size.width} ${size.height}`, time = state.clock.elapsedTime;
    if (!g && !fresh.current && seen.current && stands === settled.current.key && time - settled.current.time < 1) return;
    const looking = camera.getWorldDirection(new Vector3());
    const isStreet = Boolean(camera.isPerspectiveCamera);
    const onScreen = (x, h, y) => { point.set(x, h, -y).project(camera); return isStreet && point.z > 1 ? [-9999, -9999] : [((point.x + 1) / 2) * size.width, ((1 - point.y) / 2) * size.height]; };
    // Names keep clear of the panel and buttons that lie on the map; where those are is looked up now and then
    if (state.clock.elapsedTime - covers.current.time > 0.25) {
      const own = state.gl.domElement.getBoundingClientRect();
      covers.current = { time: state.clock.elapsedTime, boxes: [...state.gl.domElement.closest(".cm").querySelectorAll(".cm-panel, .cm-controls, .cm-sheet, .cm-credit, .cm-scale, .cm-game-card, .cm-game-tools")].map((el) => {
        const b = el.getBoundingClientRect();
        return [b.left - own.left - 3, b.top - own.top - 3, b.right - own.left + 3, b.bottom - own.top + 3];
      }) };
    }
    const taken = [...covers.current.boxes];
    const stationEls = state.gl.domElement.closest(".cm").querySelectorAll(".cm-station");
    if (stationEls.length) { // at the metro stations, or from the whole campus the way to them
      const signs = labels.filter((l) => l.pin).map((l) => { const [x, y] = onScreen(l.place.at[0], nameOf(l.place).high, l.place.at[1]); return [x - 14, y - 14, x + 14, y + 14]; });
      const tags = game ? [] : tagSpots(([x, y]) => onScreen(x, 0, y), [room.left, room.top, size.width - room.right, size.height - room.bottom], [...taken, ...signs], pointsOut && camera.zoom < home().zoom * 1.6);
      stationEls.forEach((el, i) => {
        const tag = tags[i];
        el.style.opacity = tag ? 1 : 0;
        if (!tag) return;
        if (tag.turn === null) { const [x, y] = onScreen(stations[i].at[0], DECK + 9, stations[i].at[1]); tag.at = [x, y - 16]; }
        el.style.transform = `translate(${tag.at[0]}px, ${tag.at[1]}px) translate(-50%, -50%)`; el.lastElementChild.style.transform = `rotate(${(tag.turn || 0).toFixed(3)}rad)`; el.classList.toggle("is-away", tag.turn !== null); taken.push(boxOfTag(tag, i));
      });
    }
    const spots = new Map(labels.map((l) => {
      const { at: [east, north], high } = nameOf(l.place), isNear = !isStreet || Math.hypot(east - camera.position.x, north + camera.position.z) < SEES * 0.75, at = isNear ? onScreen(east, isStreet ? Math.min(high, levelAt([east, north]) + 5) : high, north) : [-9999, -9999]; // from the street a name is not up on the roof
      if (l.pin) taken.push([at[0] - 11, at[1] - 11, at[0] + 11, at[1] + 11]);
      return [l.place.id, at];
    }));
    // A name is not written on the building that hides its place; the signs of gates and parking stay, but faded
    // Looked up again when a glide has ended, so that names do not come and go on the way
    // and only now and then while the map is turned or follows the player
    isBehindOld.current = !glide.current && !fresh.current && stands !== settled.current.stands && time - lookedAt.current < 0.3;
    if (!glide.current && !isBehindOld.current) { lookedAt.current = time; behindNow.current = new Set(isStreet ? [] : labels.filter((l) => isBehind(l.place.at, height3d(l.place), looking)).map((l) => l.place.id)); }
    const hidden = behindNow.current, ease = 1 - Math.exp(-Math.min(delta, 0.05) * 11);
    let settling = isBehindOld.current;
    const stems = []; // the lines from raised names down to their roofs
    for (const l of inOrder(selectedId, counts)) {
      const el = names.current.get(l.place.id);
      if (!el?.name) continue;
      const [x, y] = spots.get(l.place.id), isFar = Boolean(f) && (x < -400 || y < -400 || x > size.width + 400 || y > size.height + 400);
      if (isFar) { // in the game most places are nowhere near the screen
        if (!spotsNow.current.get(l.place.id)?.isFar) { el.name.style.opacity = 0; if (el.pin) el.pin.style.opacity = 0; spotsNow.current.set(l.place.id, { off: [0, 0], spot: 0, seen: false, isFar }); }
        continue;
      }
      const tag = l.place.kind === "building" ? 6 : 0, wide = l.wide + tag + (counts?.get(l.place.id) ? COUNT_WIDE : 0), tall = l.tall + tag;
      const boxes = l.pin
        ? [[x, y + 12 + tall / 2], [x + 12 + wide / 2, y], [x - 12 - wide / 2, y], [x, y - 12 - tall / 2]]
        : [...(tag ? [-22, -34, -46] : []).map((d) => [x, y + d - tall / 2]), ...(nameOf(l.place).turn ? [-12, -20] : [0, 12, -12]).map((d) => [x, y + d]), ...[0.5, 0].flatMap((part) => {
            const { at: [east, north], high } = nameOf(l.place), [lx, ly] = onScreen(east, high - (1 - part) * (high - baseOf(l.place)), north); // lower on the same building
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
        if (el.stem) el.stem.style.transform = `scaleY(${(Math.max(0, stem) / STEM).toFixed(3)})`; // not as a value of its own for the style sheet: that made the browser work out all names anew
        stems.push({ el: el.stem, dot: el.dot, high: Math.max(0, stem), own, line: stem > 6 && Math.abs(off[0]) < 2 && [x - 2, cy + tall / 2 + 1, x + 2, y] });
      }
      el.name.style.opacity = spot ? 1 : 0;
      const out = x < -200 || y < -200 || x > size.width + 200 || y > size.height + 200 ? "hidden" : ""; // nothing to draw for those far off the screen
      if (el.name.style.visibility !== out) { el.name.style.visibility = out; if (el.pin) el.pin.style.visibility = out; }
      if (out) continue;
      el.name.style.transform = `translate(${sharpAt(cx)}px, ${sharpAt(cy)}px) translate(-50%, -50%)`;
      if (el.pin) {
        el.pin.style.opacity = behind ? 0.5 : 1; // it is there, but at the back of the building
        el.pin.style.transform = `translate(${sharpAt(x)}px, ${sharpAt(y)}px) translate(-50%, -50%)`;
      }
    }
    for (const [name, at, high, part] of [["here", here, here && levelAt(here) + 1, 50], ["spot", spot, spot && heightAt(spot), 94]]) {
      const mark = at && state.gl.domElement.closest(".cm").querySelector(`.cm-${name}3d`);
      if (mark) { const [x, y] = onScreen(at[0], high, at[1]); mark.style.transform = `translate(${x}px, ${y}px) translate(-50%, -${part}%)`; }
    }
    // A line that would cross another name is left out
    for (const { el, dot, high, own, line } of stems) {
      if (!el || !dot) continue;
      el.style.opacity = dot.style.opacity = line && isClear(line, taken.filter((t) => t !== own)) ? 1 : 0;
      dot.style.transform = `translateY(${sharpAt(high)}px)`;
    }
    fresh.current = false;
    settled.current = { key: settling ? "" : stands, stands: isBehindOld.current ? "" : stands, time };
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

// How sharp the picture is: as the screen can show it, but less where the device cannot keep up
const SHARP = Math.min(window.devicePixelRatio || 1, weak ? 1.5 : 2), GAME_SHARP = window.matchMedia("(pointer: coarse)").matches ? 1.5 : 2, LEAST = Math.min(1, SHARP * 0.8);
const PICTURES = 50; // looked at together
function Pace({ sharp, least, onSharp }) {
  const seen = useRef({ n: -20, time: 0 }), tried = useRef(null); // the first pictures load things and do not count
  useFrame((_, delta) => {
    const now = seen.current;
    if (stillness.isKept) return; // little is drawn then
    now.n += 1;
    if (now.n <= 0 || delta > 0.25) return; // the page was away
    now.time += delta;
    if (now.n < PICTURES) return;
    const each = now.time / now.n, last = tried.current;
    seen.current = { n: -5, time: 0 };
    if (last?.ends) return;
    if (last && each > last.each * 0.93) { tried.current = { ends: true }; onSharp(last.sharp); return; } // it did not help, so that is not the reason
    if (each < 1 / least || sharp <= LEAST) { tried.current = null; return; }
    tried.current = { each, sharp };
    onSharp(Math.max(LEAST, sharp * 0.78));
  });
  return null;
}

// Draws the map again when it comes back into view
function Wake({ isOn }) {
  const get = useThree((s) => s.get);
  useEffect(() => { if (isOn) { isChanged(); get().invalidate(); } }, [isOn, get]);
  return null;
}

// The campus in 3D. It is only drawn again when something moves or changes.
export default function CampusMap3D({ ref: control, room, homeTurn, selectedId, counts, heat, route, here, spot, calm, asleep, pointsOut, game, onSelect, onReset, onReady, onNear, onFail }) {
  const moves = useMoves(); // in the game everybody always moves
  const box = useRef(null);
  const names = useRef(new Map());
  const stage = useRef(null);
  const treeMeshes = useRef(new Map());
  const open = useRef(true);
  const [isSeen, setIsSeen] = useState(true); // false while the page is scrolled past the map
  const sleeps = Boolean(asleep) || !isSeen;
  const [colours, setColours] = useState(null);
  useEffect(() => { lampsOn.value = colours && colours.glow !== "#000000" ? 0.9 : 0; }, [colours]); // the lamps of the vehicles
  const tools = useRef(null);
  const [moved, setMoved] = useState(false);
  const [shown, setShown] = useState(false);
  const [sharp, setSharp] = useState(SHARP);

  useEffect(() => {
    open.current = true;
    return () => { open.current = false; };
  }, []);

  useEffect(() => {
    const read = () => setColours((last) => { const now = readColours(box.current); return last && COLOURS.every((c) => last[c] === now[c]) ? last : now; });
    read();
    const watch = new MutationObserver(read);
    watch.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    watch.observe(box.current.closest(".cm"), { attributes: true, attributeFilter: ["class"] }); // the evening look
    return () => watch.disconnect();
  }, []);

  useEffect(() => {
    const watch = new IntersectionObserver(([e]) => setIsSeen(e.isIntersecting));
    watch.observe(box.current);
    return () => watch.disconnect();
  }, []);
  useEffect(() => { holdBeat(sleeps); return () => holdBeat(false); }, [sleeps]);
  useEffect(() => { playBeat(Boolean(game)); return () => playBeat(false); }, [game]);

  useImperativeHandle(control, () => ({ goTo: (...a) => stage.current?.goTo(...a), reset: () => stage.current?.reset() }));
  const choose = useRef(onSelect);
  useEffect(() => { choose.current = onSelect; });
  const pick = useCallback((e, id) => {
    if (e.delta > TAP) return;
    e.stopPropagation();
    choose.current(id, [e.point.x, -e.point.z]);
  }, []);
  const show = useCallback(() => setShown(true), []);
  const showView = useCallback((v) => tools.current?.show(v), []);
  const keep = (id, part) => (el) => {
    const own = names.current.get(id) || {};
    names.current.set(id, { ...own, [part]: el });
  };

  return (
    <div ref={box} className={`cm-canvas cm-stage${shown ? " is-shown" : ""}`}>
      {!shown && <p className="cm-wait" role="status">Loading the 3D map</p>}
      {colours && (
        <Canvas orthographic flat shadows={weak ? "basic" : "percentage"} frameloop={sleeps ? "never" : "demand"} dpr={game ? Math.min(sharp, GAME_SHARP) : sharp}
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
          <Painter isGame={Boolean(game)} look={colours} heat={heat} selectedId={selectedId} route={route} moving={(
            <>
              {guards.map((g) => <Plants key={g.geometry.uuid} {...g} painted isAwake colour={colours.flower} />)}
              {kioskPeople.map((g) => <Plants key={g.geometry.uuid} {...g} painted isAwake colour={colours.flower} />)}
              {!calm && (moves || game) && <MistDrops colour={colours.mist} />}
              {!calm && <Movers colours={colours} moves={moves || Boolean(game)} />}
              {!calm && <RailScene colours={colours} />}
              {!calm && <Animals colours={colours} treeMeshes={treeMeshes} moves={moves || Boolean(game)} />}
              {game && <Explorer game={game} colours={colours} />}
              {game?.live && <Others game={game} />}
              {game && <Street game={game} colours={colours} />}
            </>
          )}>
            <Ground colours={colours} heat={heat} selectedId={selectedId} onPick={pick} />
            {(moves || game) && !calm && <Wind />}
            <Glows colour={colours.ring} selectedId={selectedId} />
            {greenery.filter((g) => !weak || !g.small || g.leaves).map(({ shaken, ...g }) => <Plants key={g.geometry.uuid} {...g} meshes={shaken ? treeMeshes : undefined} colour={colours[g.colour]} glow={g.colour === "lamp" ? colours.glow : undefined} />)}
            <Model id="amphitheatre" parts={amphitheatre} turns="step" colours={colours} selected={selectedId === "amphitheatre"} onPick={pick} />
            <Model id="iiitd-sign" parts={landmark} turns="redstone" colours={colours} selected={selectedId === "iiitd-sign"} onPick={pick} />
            <Equipment colours={colours} />
            <Extras colours={colours} />
            <Kiosks colours={colours} heat={heat} onPick={pick} />
            {parkedVehicles.map((g) => <Plants key={g.geometry.uuid} {...g} colour={colours.flower} />)}
            {route && <Route line={route.line} colours={colours} isWalked={Boolean(game)} />}
            <Details colours={colours} />
            <Buildings colours={colours} heat={heat} selectedId={selectedId} onPick={pick} />
          </Painter>
          <Pace key={game ? "game" : "map"} least={game ? 48 : 25} sharp={sharp} onSharp={setSharp} />
          <Wake isOn={!sleeps} />
          <Controls makeDefault enabled={!game} rotateSpeed={0.7} enableDamping dampingFactor={0.12} zoomToCursor maxZoom={game ? 40 : MAX_ZOOM} minPolarAngle={0.02} maxPolarAngle={LOWEST}
            mouseButtons={{ LEFT: MOUSE.ROTATE, MIDDLE: MOUSE.PAN, RIGHT: MOUSE.PAN }} touches={{ ONE: TOUCH.ROTATE, TWO: TOUCH.DOLLY_PAN }} />
          <Director control={stage} game={game} room={room} homeTurn={homeTurn} selectedId={selectedId} counts={counts} here={here} spot={spot} names={names} pointsOut={pointsOut && !route && !selectedId} onView={showView} onMoved={setMoved} onReady={onReady} onShown={show} />
        </Canvas>
      )}
      <div className="cm-names" aria-hidden="true">
        {here && <i className="cm-here3d" />}
        {!calm && stations.map((s) => <StationTag key={s.name} station={s} />)}
        {spot && <svg className="cm-mini-pin cm-spot3d" viewBox="0 0 24 24"><path d="M12 1.5A7.5 7.5 0 0 0 4.5 9c0 5.5 7.5 13.5 7.5 13.5S19.5 14.5 19.5 9A7.5 7.5 0 0 0 12 1.5Z" /><circle cx="12" cy="9" r="2.8" /></svg>}
        {labels.map(({ place, lines, pin }) => (
          <div key={place.id}>
            {pin && (
              <span ref={keep(place.id, "pin")} className={`cm-pin3d${place.id === selectedId ? " is-selected" : ""}`} onClick={() => onSelect(place.id)}>
                <svg viewBox="-11 -11 22 22" width="22" height="22" className={`cm-pin cm-pin-${place.kind}`}><circle r="9" /><PinMark kind={place.kind} /></svg>
              </span>
            )}
            <span ref={keep(place.id, "name")} className={`cm-name3d is-${place.kind}${place.id === selectedId ? " is-selected" : ""}`}><span>{lines.map((t) => <span key={t}>{t}</span>)}</span>{counts?.get(place.id) ? <Tag value={counts.get(place.id)} /> : null}{place.kind === "building" && <><i ref={keep(place.id, "stem")} className="cm-stem" /><i ref={keep(place.id, "dot")} className="cm-dot" /></>}</span>
          </div>
        ))}
      </div>
      {!game && <LiveTools ref={tools} moves={moves} onMoves={calm ? undefined : toggleMoves} homeTurn={homeTurn} onNear={onNear} onZoom={(by) => stage.current?.zoomBy(by)} onTurn={(by) => stage.current?.turnBy(by)} onReset={onReset} resetOff={!moved && !selectedId} />}
    </div>
  );
}
