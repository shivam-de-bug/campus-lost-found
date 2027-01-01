import { useRef, useSyncExternalStore } from "react";
import { CloseButton, Icon } from "./Icon";

const LEFT = "M19 20v-7a4 4 0 0 0-4-4H5M9 5 5 9l4 4", RIGHT = "M5 20v-7a4 4 0 0 1 4-4h10M15 5l4 4-4 4", AHEAD = "M12 20V4M6 10l6-6 6 6", THERE = "M5 12.500l4.500 4.500L19 7.500";

// What lies on the map while a walk is played: the next turn, how far it still is, and a bar to go back and forth on
export default function WalkPanel({ game, to, onLeave }) {
  const { isOn, done, there, left, turn, turns } = useSyncExternalStore(game.subscribe, () => game.view);
  const finger = useRef(null);
  const move = (e) => {
    if (finger.current?.id !== e.pointerId) return;
    game.lookBy((e.clientX - finger.current.x) * 0.006, (e.clientY - finger.current.y) * 0.006);
    Object.assign(finger.current, { x: e.clientX, y: e.clientY });
  };
  const isNow = turn && turn.metres < 10;
  return (
    <>
      <div className="cm-game-pad" onPointerDown={(e) => { finger.current = { id: e.pointerId, x: e.clientX, y: e.clientY }; e.currentTarget.setPointerCapture(e.pointerId); }}
        onPointerMove={move} onPointerUp={() => { finger.current = null; }} onPointerCancel={() => { finger.current = null; }} />
      <section className="cm-game-card cm-walk" aria-label="The walk in 3D">
        <div className="cm-walk-now" role="status">
          <i><Icon d={there ? THERE : turn ? (turn.side === "left" ? LEFT : RIGHT) : AHEAD} /></i>
          <div>
            <strong>{there ? "You have arrived" : isNow ? `Turn ${turn.side} now` : turn ? `In ${turn.metres} m, turn ${turn.side}` : "Keep going"}</strong>
            <p>{there ? to : [turn && `${turn.number} of ${turns} ${turns === 1 ? "turn" : "turns"}`, `${left} m to go`].filter(Boolean).join(", ")}</p>
          </div>
          <CloseButton onClick={onLeave} />
        </div>
        <div className="cm-walk-bar">
          <button type="button" aria-label={there ? "Play again" : isOn ? "Pause" : "Play"} onClick={() => game.play(!isOn)}><Icon d={there ? "M4 12a8 8 0 1 0 2.600-5.900M4 4v5h5" : isOn ? "M8 5v14M16 5v14" : "M7 4.500v15l12-7.500z"} /></button>
          <input type="range" min="0" max="1" step="0.002" value={done} aria-label="Where on the way" style={{ "--full": `${done * 100}%` }} onChange={(e) => game.moveTo(Number(e.target.value))} />
        </div>
      </section>
    </>
  );
}
