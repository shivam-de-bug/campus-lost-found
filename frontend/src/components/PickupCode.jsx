import { useMemo } from "react";
import { PinIcon } from "./Icons";
import { drawQr, pickupText } from "../utils/pickupQr";

function PickupQr({ filename, code }) {
  const { size, path } = useMemo(() => drawQr(pickupText(filename, code)), [filename, code]);
  return (
    <svg className="pickup-qr" viewBox={`0 0 ${size} ${size}`} role="img" aria-label="QR code for the guard" shapeRendering="crispEdges">
      <rect width={size} height={size} fill="white" /><path d={path} fill="black" />
    </svg>
  );
}

// What the owner of an approved item shows the guard (a QR code to scan, or four digits), and where to go.
export default function PickupCode({ pickup, filename, compact = false, onChat }) {
  if (compact) return <p className="pickup-line">Your code <strong>{pickup.code}</strong><span>{pickup.place}</span></p>;
  return (
    <div className="pickup">
      <div className="pickup-show">
        <PickupQr filename={filename} code={pickup.code} />
        <div>
          <p>Let the guard scan this, or say the code</p>
          <div className="code-boxes" role="img" aria-label={`Code ${pickup.code.split("").join(" ")}`}>
            {pickup.code.split("").map((digit, i) => <span key={i}>{digit}</span>)}
          </div>
        </div>
      </div>
      <p className="pickup-place"><PinIcon size={15} />Collect from {pickup.place}</p>
      <p>Bring your college ID</p>
      {onChat && <button type="button" className="case-link" onClick={onChat}>Chat with security</button>}
    </div>
  );
}
