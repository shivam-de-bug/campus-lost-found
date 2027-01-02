import { useCallback, useEffect, useImperativeHandle, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { MapControls } from "@react-three/drei";
import { BoxGeometry, Color, CylinderGeometry, ExtrudeGeometry, Float32BufferAttribute, MOUSE, Matrix4, Object3D, Shape, ShapeGeometry, SphereGeometry, TOUCH, Vector3 } from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { COLOURS, HIGH, STOREY, floorPieces } from "./cutaway";
import { freeOnes, insideLabels, roomAt } from "./insideLabels";
import MapTools from "./MapTools";
import { isIn, placeById } from "./places";
import { planOf, toneOf } from "./plans";
import { lowestOf } from "./rooms";

const TONES = ["class", "lab", "office", "open", "study", "food", "play", "water", "living", "health", "service", "blank"], SHELL = ["wall", "outer", "floor", "under", "band", "glass"];
const weak = navigator.hardwareConcurrency <= 4 || navigator.deviceMemory <= 4;
const still = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const readColours = (el) => {
  const css = getComputedStyle(el), own = (name) => css.getPropertyValue(name).trim();
  return { ...Object.fromEntries([...TONES, ...SHELL].map((t) => [t, own(`--in-${t}`)])), pick: own("--map-ring"), dim: Number(own("--in-dim")) };
};
const TILT = 0.78, DEEP = 1.25, FAR = 300; // how steeply one looks down, the flattest view, and how far away the camera stands
const MOST = 60; // pixels for a metre

const BOX = new BoxGeometry(1, 1, 1), ROUND = new CylinderGeometry(0.5, 0.5, 1, weak ? 10 : 18), BALL = new SphereGeometry(0.5, weak ? 10 : 16, weak ? 8 : 12);
function Pieces({ geometry, list, centre, colours, glass }) {
  const mesh = useRef(null), invalidate = useThree((s) => s.invalidate);
  useLayoutEffect(() => {
    if (!mesh.current) return; // a floor without such pieces
    const o = new Object3D(), c = new Color();
    list.forEach((p, i) => {
      o.position.set(p.at[0] - centre[0], p.high, centre[1] - p.at[1]); o.rotation.y = p.turn; o.scale.set(...p.size); o.updateMatrix();
      mesh.current.setMatrixAt(i, o.matrix);
      if (glass) c.set(colours.glass); else if (colours[p.colour] && !COLOURS[p.colour]) c.set(colours[p.colour]); else c.set(COLOURS[p.colour]).multiplyScalar(colours.dim);
      mesh.current.setColorAt(i, c);
    });
    mesh.current.instanceMatrix.needsUpdate = true; mesh.current.instanceColor.needsUpdate = true;
    mesh.current.computeBoundingSphere();
    invalidate();
  }, [list, centre, colours, glass, invalidate]);
  return list.length > 0 && (
    <instancedMesh ref={mesh} args={[geometry, undefined, list.length]} castShadow={!glass} receiveShadow={!glass}>
      <meshLambertMaterial transparent={glass} opacity={glass ? 0.42 : 1} depthWrite={!glass} />
    </instancedMesh>
  );
}

const shapeOf = (ring, [x, y]) => new Shape(ring.map((p) => ({ x: p[0] - x, y: p[1] - y })));
const flat = (rings, centre, high) => mergeGeometries(rings.map((r) => new ShapeGeometry(shapeOf(r, centre)))).rotateX(-Math.PI / 2).translate(0, high, 0);
const solid = (rings, centre, low, high) => mergeGeometries(rings.map((r) => new ExtrudeGeometry(shapeOf(r, centre), { depth: high - low, bevelEnabled: false }))).rotateX(-Math.PI / 2).translate(0, low, 0);

// One floor, and up to three of the floors below it. A new floor comes down from above.
function Floor({ id, floor, room, centre, colours, onRoom }) {
  const plan = planOf(id, floor), pieces = useMemo(() => floorPieces(id, floor), [id, floor]), group = useRef(null), came = useRef(0);
  const get = useThree((t) => t.get), invalidate = useThree((t) => t.invalidate);
  const ground = useMemo(() => mergeGeometries([...plan.cells.filter((c) => !plan.holes.includes(c)).map((c) => [c, 0]), ...plan.seen.map((c) => [c, -STOREY * c.down])].map(([c, high]) => {
    const g = new ShapeGeometry(shapeOf(c.ring, centre)).translate(0, 0, high), colour = new Color(colours[toneOf(c.room.kind)]);
    return g.setAttribute("color", new Float32BufferAttribute(Array.from({ length: g.attributes.position.count }, () => colour.toArray()).flat(), 3));
  })).rotateX(-Math.PI / 2).translate(0, 0.012, 0), [plan, centre, colours]);
  const base = useMemo(() => solid(plan.slabs, centre, -0.35, 0), [plan, centre]);
  const below = useMemo(() => Array.from({ length: Math.min(3, floor - lowestOf(id)) }, (_, i) => {
    const whole = planOf(id, Math.max(0, floor - i - 1)).rings, deep = Math.max(0, ...plan.seen.map((c) => c.down)), own = i < deep ? plan.mass : whole, top = -0.35 - i * STOREY;
    return { body: solid(own, centre, top - STOREY + 0.3, top), band: solid(i < deep - 1 ? own : whole, centre, top - STOREY, top - STOREY + 0.3) };
  }), [plan, id, floor, centre]);
  const chosen = useMemo(() => { const own = plan.cells.filter((c) => c.room.id === room); return own.length ? flat(own.map((c) => c.ring), centre, 0.03) : null; }, [plan, room, centre]);
  useEffect(() => () => { ground.dispose(); base.dispose(); below.forEach((b) => { b.body.dispose(); b.band.dispose(); }); }, [ground, base, below]);
  useLayoutEffect(() => { came.current = still() ? 1 : 0; invalidate(); }, [id, floor, invalidate]);
  useLayoutEffect(() => { get().gl.shadowMap.needsUpdate = true; invalidate(); }, [colours, chosen, get, invalidate]);
  useFrame(({ gl }, dt) => {
    if (came.current > 1) return;
    came.current = came.current === 1 ? 2 : Math.min(1, came.current + Math.min(dt, 0.04) / 0.45);
    const k = 1 - (1 - Math.min(1, came.current)) ** 3;
    group.current.position.y = (1 - k) * 7;
    gl.shadowMap.needsUpdate = true;
    invalidate();
  });
  return (
    <>
      <group ref={group}>
        <mesh geometry={base} receiveShadow><meshLambertMaterial color={colours.floor} /></mesh>
        <mesh geometry={ground} receiveShadow
          onClick={(e) => { if (e.delta > 6) return; e.stopPropagation(); const p = [e.point.x + centre[0], centre[1] - e.point.z]; onRoom(roomAt(id, floor, (r) => isIn(p, [...r, r[0]]))); }}>
          <meshLambertMaterial vertexColors />
        </mesh>
        {chosen && <mesh geometry={chosen} receiveShadow><meshLambertMaterial color={colours.pick} transparent opacity={0.6} /></mesh>}
        <Pieces key={`b${id}${floor}`} geometry={BOX} list={pieces.box} centre={centre} colours={colours} />
        <Pieces key={`r${id}${floor}`} geometry={ROUND} list={pieces.round} centre={centre} colours={colours} />
        <Pieces key={`s${id}${floor}`} geometry={BALL} list={pieces.ball} centre={centre} colours={colours} />
        <Pieces key={`p${id}${floor}`} geometry={BOX} list={pieces.panes} centre={centre} colours={colours} glass />
      </group>
      {below.map((b, i) => (
        <group key={i}>
          <mesh geometry={b.body}><meshLambertMaterial color={colours.under} /></mesh>
          <mesh geometry={b.band}><meshLambertMaterial color={colours.band} /></mesh>
        </group>
      ))}
    </>
  );
}

const axes = ({ turn, tilt }) => {
  const right = new Vector3(Math.cos(turn), 0, -Math.sin(turn)), away = new Vector3(Math.sin(turn) * Math.sin(tilt), Math.cos(tilt), Math.cos(turn) * Math.sin(tilt));
  return { right, away, up: new Vector3().crossVectors(away, right) };
};
// The view in which all the points fit into the part of the picture that nothing covers
function fit(points, turn, tilt, size, room, most = MOST) {
  const { right, up } = axes({ turn, tilt }), us = points.map((p) => p.dot(right)), vs = points.map((p) => p.dot(up));
  const [l, r, b, t] = [Math.min(...us), Math.max(...us), Math.min(...vs), Math.max(...vs)];
  const k = Math.min(most, Math.max(0.5, Math.min((size.width - room.left - room.right) / (r - l), (size.height - room.top - room.bottom) / (t - b))));
  const u = (l + r) / 2 - (room.left - room.right) / 2 / k, v = (b + t) / 2 - (room.bottom - room.top) / 2 / k, go = v / Math.cos(tilt);
  return { x: right.x * u - Math.sin(turn) * go, z: right.z * u - Math.cos(turn) * go, turn, tilt, k };
}
const corners = (ring, centre, high) => ring.flatMap(([x, y]) => [0, high].map((h) => new Vector3(x - centre[0], h, centre[1] - y)));

// Moves the camera, and puts the names where their rooms are
function Director({ id, floor, room, centre, labels, dots, spaces, names, control, onView }) {
  const size = useThree((s) => s.size), controls = useThree((s) => s.controls), get = useThree((s) => s.get), invalidate = useThree((s) => s.invalidate), glide = useRef(null), whole = useRef(null), last = useRef("");
  const now = useCallback(() => { const { controls: c, camera } = get(); return { x: c.target.x, z: c.target.z, turn: c.getAzimuthalAngle(), tilt: c.getPolarAngle(), k: camera.zoom }; }, [get]);
  const put = useCallback((v) => {
    const { away } = axes(v), { controls: c, camera } = get();
    c.target.set(v.x, 0, v.z); camera.position.set(v.x, 0, v.z).addScaledVector(away, FAR); camera.zoom = v.k; camera.updateProjectionMatrix(); c.update();
  }, [get]);
  const go = useCallback((to, atOnce) => {
    if (atOnce || still()) { glide.current = null; put(to); } else { const from = now(); glide.current = { from, to: { ...to, turn: from.turn + Math.atan2(Math.sin(to.turn - from.turn), Math.cos(to.turn - from.turn)) }, t: 0 }; }
    invalidate();
  }, [now, put, invalidate]);

  // The turn in which the building is largest, a little askew so that one sees its depth
  useLayoutEffect(() => {
    if (!controls) return;
    const points = planOf(id, 0).rings.flatMap((r) => corners(r, centre, HIGH));
    const turns = Array.from({ length: 24 }, (_, i) => (i * Math.PI) / 12 - Math.PI), best = turns.reduce((a, b) => (fit(points, b, TILT, size, spaces).k > fit(points, a, TILT, size, spaces).k + 0.001 || (Math.abs(b) < Math.abs(a) && fit(points, b, TILT, size, spaces).k > fit(points, a, TILT, size, spaces).k - 0.001) ? b : a));
    whole.current = fit(points, best + 0.2, TILT, size, spaces);
    go(whole.current, true);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- another floor keeps the view
  }, [controls, id, centre, size.width, size.height, spaces, go]);
  useEffect(() => {
    const own = room && controls && planOf(id, floor).cells.filter((c) => c.room.id === room);
    if (!own?.length) return;
    const v = now(), to = fit(own.flatMap((c) => corners(c.ring, centre, HIGH)), v.turn, v.tilt, size, spaces, Math.max(whole.current.k * 1.1, Math.min(22, whole.current.k * 3)));
    go({ ...to, k: Math.max(whole.current.k, to.k * 0.8) });
    // eslint-disable-next-line react-hooks/exhaustive-deps -- only when a room is chosen
  }, [room, id, floor, controls]);
  useImperativeHandle(control, () => ({
    zoom: (by) => { const v = glide.current?.to || now(); go({ ...v, k: Math.min(MOST, Math.max(whole.current.k * 0.6, v.k * by)) }); },
    turn: (by) => { const v = glide.current?.to || now(); go({ ...v, turn: v.turn + by }); },
    reset: () => go(whole.current),
  }), [now, go]);
  useEffect(() => { last.current = ""; invalidate(); }, [labels, dots, invalidate]);

  const m = useMemo(() => new Matrix4(), []), at = useMemo(() => new Vector3(), []);
  useFrame(({ camera }, dt) => {
    const g = glide.current;
    if (g) {
      g.t = Math.min(1, g.t + Math.min(dt, 0.04) / 0.55);
      const e = 1 - (1 - g.t) ** 3, mix = (key) => g.from[key] + (g.to[key] - g.from[key]) * e;
      put({ x: mix("x"), z: mix("z"), turn: mix("turn"), tilt: mix("tilt"), k: g.from.k * (g.to.k / g.from.k) ** e });
      if (g.t === 1) glide.current = null;
      invalidate();
    }
    camera.updateMatrixWorld();
    const key = [...camera.position.toArray(), camera.zoom, size.width, size.height].map((n) => n.toFixed(2)).join();
    if (key === last.current) return;
    last.current = key;
    m.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    const spot = (p, high) => { at.set(p[0] - centre[0], high, centre[1] - p[1]).applyMatrix4(m); return [((at.x + 1) / 2) * size.width, ((1 - at.y) / 2) * size.height]; };
    const tags = [...names.current.querySelectorAll(".cm-room-name")], boxes = tags.map((el, i) => { const [x, y] = labels[i] ? spot(labels[i].at, HIGH) : [-99, -99]; return { x, y, w: el.offsetWidth, h: el.offsetHeight }; });
    freeOnes(boxes, size).forEach((isFree, i) => { const b = boxes[i]; tags[i].style.transform = `translate(${(b.x - b.w / 2).toFixed(1)}px, ${(b.y - b.h / 2).toFixed(1)}px)`; tags[i].style.opacity = isFree ? 1 : 0; });
    [...names.current.querySelectorAll(".cm-room-dot")].forEach((el, i) => { const [x, y] = spot(dots[i].at, 0.4); el.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px)`; });
    onView({ k: camera.zoom, turn: controls?.getAzimuthalAngle() || 0 });
  });
  return null;
}

// The chosen floor of a building, cut open. `spaces`: the margins that the panels cover. `onRoom` gets the id of a room, or null.
export default function InsideView({ id, floor, room, counts, dots, spaces, onRoom }) {
  const box = useRef(null), names = useRef(null), control = useRef(null), [colours, setColours] = useState(null), [view, setView] = useState({ k: 1, turn: 0 });
  const centre = useMemo(() => { const b = placeById.get(id).box; return [(b.left + b.right) / 2, (b.bottom + b.top) / 2]; }, [id]);
  const labels = useMemo(() => insideLabels(id, floor, room, counts), [id, floor, room, counts]);
  useEffect(() => {
    const read = () => setColours((last) => { const now = readColours(box.current); return last && Object.keys(now).every((c) => last[c] === now[c]) ? last : now; });
    read();
    const watch = new MutationObserver(read);
    watch.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    watch.observe(box.current.closest(".cm"), { attributes: true, attributeFilter: ["class"] });
    return () => watch.disconnect();
  }, []);
  return (
    <div ref={box} className="cm-rooms">
      {colours && (
        <Canvas orthographic flat shadows="percentage" frameloop="demand" dpr={[1, weak ? 1.5 : 2]} camera={{ near: 1, far: 900, zoom: 4, position: [0, FAR, 1] }} onPointerMissed={(e) => { if (e.type === "click") onRoom(null); }}
          onCreated={({ gl }) => { gl.shadowMap.autoUpdate = false; gl.shadowMap.needsUpdate = true; }}>
          <hemisphereLight args={["#ffffff", "#b9b2a6", 2.1]} />
          <directionalLight position={[-45, 90, 35]} intensity={1.5} castShadow={!weak} shadow-mapSize={[2048, 2048]} shadow-bias={-0.0006} shadow-normalBias={0.05} shadow-camera-left={-85} shadow-camera-right={85} shadow-camera-top={85} shadow-camera-bottom={-85} shadow-camera-far={260} />
          <Floor id={id} floor={floor} room={room} centre={centre} colours={colours} onRoom={onRoom} />
          <MapControls makeDefault enableDamping dampingFactor={0.12} rotateSpeed={0.7} zoomToCursor maxZoom={MOST} minZoom={1} minPolarAngle={0.02} maxPolarAngle={DEEP}
            mouseButtons={{ LEFT: MOUSE.ROTATE, MIDDLE: MOUSE.PAN, RIGHT: MOUSE.PAN }} touches={{ ONE: TOUCH.ROTATE, TWO: TOUCH.DOLLY_PAN }} />
          <Director id={id} floor={floor} room={room} centre={centre} labels={labels} dots={dots} spaces={spaces} names={names} control={control} onView={setView} />
        </Canvas>
      )}
      <div ref={names} className="cm-names" aria-hidden="true">
        {labels.map((l) => <span key={`${floor}${l.key}`} className={`cm-room-name${l.key === room ? " is-selected" : ""}`}>{l.text}{l.count > 0 && <b>{l.count}</b>}</span>)}
        {dots.map((d) => <i key={d.id} className="cm-room-dot" />)}
      </div>
      <MapTools k={view.k} turn={view.turn} whole="building" onZoom={(by) => control.current?.zoom(by)} onTurn={(by) => control.current?.turn(by)} onReset={() => { onRoom(null); control.current?.reset(); }} />
    </div>
  );
}
