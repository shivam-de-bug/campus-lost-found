import { useMemo } from "react";
import { useNavigate } from "react-router-dom";
import { MapIcon, PinIcon } from "./Icons";
import { drawQr, pickupText } from "../utils/pickupQr";
import { placeOf } from "../utils/places";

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
  const navigate = useNavigate();
  const placeId = pickup.place === "Security Desk" ? "student-centre" : placeOf(pickup.place); // the first is from an older server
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
      {placeId && <button type="button" className="soft-btn pickup-way" onClick={() => navigate(`/campus-map?to=${placeId}`)}><MapIcon size={17} />Show the way</button>}
      <p>Bring your college ID</p>
      {onChat && <button type="button" className="case-link" onClick={onChat}>Chat with security</button>}
    </div>
  );
}
