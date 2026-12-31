import { useRef, useState } from "react";

const AT_ONCE = 3; // on a phone; laptops show all of them in one row

// Key numbers in one row. On a phone, swipe for the next three.
export default function Numbers({ numbers }) {
  const track = useRef(null);
  const [page, setPage] = useState(0);
  const pages = Math.ceil(numbers.length / AT_ONCE);
  const farthest = () => track.current.scrollWidth - track.current.clientWidth;

  const onScroll = () => setPage(farthest() > 0 ? Math.round((track.current.scrollLeft / farthest()) * (pages - 1)) : 0);
  const goTo = (i) => {
    const smooth = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    track.current.scrollTo({ left: (i * farthest()) / (pages - 1), behavior: smooth ? "smooth" : "auto" });
  };

  return (
    <section className="card numbers-card" aria-label="Key numbers">
      <dl className="numbers" ref={track} onScroll={onScroll}>
        {numbers.map(([value, label]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
      </dl>
      <div className="qr-dots">
        {Array.from({ length: pages }, (_, i) => (
          <button key={i} type="button" aria-label={`Show ${numbers.slice(i * AT_ONCE, (i + 1) * AT_ONCE).map(([, label]) => label).join(", ")}`} aria-current={i === page} onClick={() => goTo(i)}></button>
        ))}
      </div>
    </section>
  );
}
