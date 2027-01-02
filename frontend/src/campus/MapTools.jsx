import { Icon } from "./Icon";

// The buttons, north arrow and scale on top of a map. `k` is pixels per metre, `turn` the map's turn in radians.
export default function MapTools({ k, turn = 0, onNear, onZoom, onTurn, onReset, resetOff, moves, onMoves, whole = "campus" }) {
  const metres = [1, 2, 5, 10, 20, 50, 100].find((m) => m * k >= 48) || 100;
  return (
    <>
      <div className="cm-controls">
        {onNear && <button type="button" className="cm-near-btn" onClick={onNear} aria-label="Show what is near me" title="Near you"><Icon d="M12 2v4M12 18v4M2 12h4M18 12h4M12 6a6 6 0 1 0 0 12 6 6 0 0 0 0-12zM12 11.5v1" /></button>}
        <button type="button" onClick={() => onZoom(1.6)} aria-label="Zoom in"><Icon d="M12 5v14M5 12h14" /></button>
        <button type="button" onClick={() => onZoom(1 / 1.6)} aria-label="Zoom out"><Icon d="M5 12h14" /></button>
        {onTurn && <button type="button" onClick={() => onTurn(Math.PI / 4)} aria-label="Turn the map right"><Icon d="M20 11a8 8 0 1 0-2.3 6.3M20 4v7h-7" /></button>}
        {onTurn && <button type="button" onClick={() => onTurn(-Math.PI / 4)} aria-label="Turn the map left"><Icon d="M4 11a8 8 0 1 1 2.3 6.3M4 4v7h7" /></button>}
        {onMoves && <button type="button" className={moves ? "" : "cm-resume"} onClick={onMoves} aria-label={moves ? "Stop people, vehicles and animals" : "Let people, vehicles and animals move"} title={moves ? "Pause movement" : "Play movement"}><Icon d={moves ? "M9 6v12M15 6v12" : "M8 5.5v13l10.5-6.5z"} /></button>}
        <button type="button" onClick={onReset} disabled={resetOff} aria-label={`Show the whole ${whole}`}><Icon d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5" /></button>
      </div>
      <div className="cm-north" aria-hidden="true">
        <svg viewBox="-13 -13 26 26" width="30" height="30"><g transform={`rotate(${(turn * 180) / Math.PI})`}><path d="M0 -12l4.6 10L0 -4.4L-4.6 -2z" /><text y="9" textAnchor="middle">N</text></g></svg>
      </div>
      <div className="cm-scale"><span style={{ width: metres * k }} />{metres} m</div>
    </>
  );
}
