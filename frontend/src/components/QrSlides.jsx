import { useEffect, useRef, useState } from "react";

const STAY = 3500; // how long each QR stays before the next one slides in from the right
const AFTER_TOUCH = 6000;

// One slide per registered item, moving right to left without end. A copy of the first slide
// sits after the last one, so the loop never runs backwards. It can also be swiped.
export default function QrSlides({ items, paused, children }) {
  const track = useRef(null);
  const touched = useRef(0);
  const [shown, setShown] = useState(0);
  const loops = items.length > 1;

  const goTo = (index) => {
    const smooth = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    track.current.scrollTo({ left: index * track.current.clientWidth, behavior: smooth ? "smooth" : "auto" });
  };

  useEffect(() => {
    if (!loops || paused) return undefined;
    const timer = setInterval(() => {
      const el = track.current;
      const inUse = Date.now() - touched.current < AFTER_TOUCH
        || (window.matchMedia("(hover: hover)").matches && el.matches(":hover")) || el.querySelector(":focus-visible");
      if (!inUse && !document.hidden) goTo(Math.round(el.scrollLeft / el.clientWidth) + 1);
    }, STAY);
    return () => clearInterval(timer);
  }, [loops, paused, items.length]);

  const onScroll = () => {
    const el = track.current;
    if (loops && el.scrollLeft >= items.length * el.clientWidth - 1) el.scrollTo({ left: 0, behavior: "instant" }); // the copy: carry on from the real first slide
    setShown(Math.round(el.scrollLeft / el.clientWidth) % items.length);
  };
  const touch = () => { touched.current = Date.now(); };

  return (
    <div className="card qr-slides">
      <div className="qr-track" ref={track} onScroll={onScroll} onTouchStart={touch} onTouchEnd={touch}>
        {items.map((item) => <div className="qr-card" key={item.qr_token}>{children(item)}</div>)}
        {loops && <div className="qr-card" aria-hidden="true" inert>{children(items[0])}</div>}
      </div>
      {loops && (items.length <= 8 ? (
        <div className="qr-dots">
          {items.map((item, i) => (
            <button key={item.qr_token} type="button" aria-label={`Show the QR for ${item.item_name}`} aria-current={i === shown} onClick={() => { touch(); goTo(i); }}></button>
          ))}
        </div>
      ) : <p className="qr-count">{shown + 1} of {items.length}</p>)}
    </div>
  );
}
