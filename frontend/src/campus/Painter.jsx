import { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import { DepthTexture, FramebufferTexture, GLSL3, Mesh, NoBlending, OrthographicCamera, PlaneGeometry, SRGBColorSpace, Scene, ShaderMaterial, UnsignedIntType, WebGLRenderTarget, AlwaysDepth } from "three";
import { goesOn } from "./beat";
import { seeFrom } from "./detail";
import { groundSeen, showNear } from "./near";
import { isChanged, stillness } from "./stillness";

// Draws the map. Most of the campus stands still: once the camera rests, the campus is kept as a picture with its depth, and
// only what moves is drawn over it. While the camera moves, and in the game, everything is drawn.
const REST = 0.12; // seconds without a change before the picture is kept
const WIDE = 170; // metres; a view wider than this shows most of the campus anyway

function newPicture() {
  const material = new ShaderMaterial({
    glslVersion: GLSL3, blending: NoBlending, depthFunc: AlwaysDepth, toneMapped: false, uniforms: { colours: { value: null }, depths: { value: null } },
    vertexShader: "void main() { gl_Position = vec4(position.xy, 0.0, 1.0); }",
    // The kept depth is that of the middle of a pixel. It goes back by half a pixel, or the shadows on the ground would flicker.
    fragmentShader: `uniform sampler2D colours; uniform highp sampler2D depths; out highp vec4 colour;
void main() {
  ivec2 at = ivec2(gl_FragCoord.xy); highp float d = texelFetch(depths, at, 0).r;
  colour = texelFetch(colours, at, 0);
  gl_FragDepth = min(1.0, d + min(0.0003, 0.5 * (abs(dFdx(d)) + abs(dFdy(d)))));
}`,
  });
  const scene = new Scene(), sheet = new Mesh(new PlaneGeometry(2, 2), material), camera = new OrthographicCamera();
  sheet.frustumCulled = false; scene.add(sheet);
  let colours = null, target = null;
  const clear = () => { colours?.dispose(); target?.depthTexture.dispose(); target?.dispose(); colours = target = null; };
  return {
    // Draws what is in the scene now to the screen, and keeps it
    take(gl, from, by) {
      const { width, height } = gl.domElement;
      if (target?.width !== width || target?.height !== height) {
        clear();
        colours = new FramebufferTexture(width, height);
        target = new WebGLRenderTarget(width, height, { colorSpace: SRGBColorSpace, generateMipmaps: false, depthTexture: new DepthTexture(width, height, UnsignedIntType) });
        target.isXRRenderTarget = true; // so that the colours are made as for the screen, and no shader has to be built anew
        material.uniforms.colours.value = colours; material.uniforms.depths.value = target.depthTexture;
      }
      gl.setRenderTarget(target); gl.render(from, by); gl.setRenderTarget(null);
      gl.render(from, by);
      gl.copyFramebufferToTexture(colours);
    },
    show(gl) { gl.render(scene, camera); },
    clear() { clear(); sheet.geometry.dispose(); material.dispose(); },
  };
}

// `children` stand still, `moving` is what moves. A change of the other values changes how the campus looks.
export default function Painter({ isGame, look, heat, selectedId, route, moving, children }) {
  const stays = useRef(null), moves = useRef(null), picture = useMemo(() => newPicture(), []), last = useRef({ key: "", time: 0, isKept: false, area: null });
  useEffect(() => () => picture.clear(), [picture]);
  useLayoutEffect(() => { isChanged(); }, [look, heat, selectedId, route]);
  useEffect(() => { last.current.area = null; if (!isGame) showNear(null); }, [isGame]);

  useFrame(({ scene, camera }) => { // before anything looks at the camera's place
    seeFrom(camera);
    if (isGame || camera.isPerspectiveCamera) return;
    camera.updateMatrixWorld();
    const now = groundSeen(camera, 0), { area } = last.current, up = camera.matrixWorld.elements[9]; // zoomed in, only what is on the screen is given to the graphics chip
    now.r += 20 * Math.sqrt(1 - up * up) / Math.max(0.1, up); // tall things below the edge reach into the picture
    if (now.r > WIDE) { if (area) { last.current.area = null; showNear(null); isChanged(); } return; }
    if (area && Math.hypot(now.at[0] - area.at[0], now.at[1] - area.at[1]) + now.r <= area.r && area.r < now.r * 2.2) return;
    last.current.area = { at: now.at, r: now.r * 1.4 };
    showNear(last.current.area); isChanged();
    scene.updateMatrixWorld();
  }, -0.2);

  useFrame(({ gl, scene, camera, clock, invalidate }) => {
    if (goesOn()) invalidate();
    const own = last.current, time = clock.elapsedTime;
    const key = isGame || camera.isPerspectiveCamera ? "" : `${camera.matrixWorld.elements.map((n) => n.toFixed(4))} ${camera.projectionMatrix.elements.map((n) => n.toFixed(7))} ${gl.domElement.width} ${gl.domElement.height}`;
    if (key !== own.key || stillness.changes !== own.changes) { Object.assign(own, { key, changes: stillness.changes, time, isKept: false }); }
    stillness.isKept = Boolean(key) && time - own.time >= REST;
    if (!stillness.isKept) { gl.render(scene, camera); return; }
    if (!own.isKept) {
      moves.current.visible = false;
      picture.take(gl, scene, camera);
      moves.current.visible = true; own.isKept = true;
    } else picture.show(gl);
    stays.current.visible = false; gl.autoClear = false;
    gl.render(scene, camera);
    stays.current.visible = true; gl.autoClear = true;
  }, 1);
  return <><group ref={stays}>{children}</group><group ref={moves}>{moving}</group></>;
}
