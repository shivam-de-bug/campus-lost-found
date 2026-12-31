import { PinIcon } from "./Icons";

// The code that the owner of an approved item shows the guard, and where to go.
export default function PickupCode({ pickup, compact = false, onChat }) {
  if (compact) return <p className="pickup-line">Your code <strong>{pickup.code}</strong><span>{pickup.place}</span></p>;
  return (
    <div className="pickup">
      <p>Show this code to the guard</p>
      <div className="code-boxes" role="img" aria-label={`Code ${pickup.code.split("").join(" ")}`}>
        {pickup.code.split("").map((digit, i) => <span key={i}>{digit}</span>)}
      </div>
      <p className="pickup-place"><PinIcon size={15} />Collect from {pickup.place}</p>
      <p>Bring your college ID</p>
      {onChat && <button type="button" className="case-link" onClick={onChat}>Chat with security</button>}
    </div>
  );
}
