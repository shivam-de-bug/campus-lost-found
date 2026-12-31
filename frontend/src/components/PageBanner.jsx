/* The pale header at the top of every student page, with the page's own illustration.
   The pictures are in public/banners, cropped to the drawing and 340px high. */

const PICTURES = { // file name, width
  browse: ["browse", 630],
  search: ["search", 647],
  lost: ["report", 483],
  found: ["report", 483],
  chat: ["chat", 553],
  registry: ["registry", 644],
  scan: ["registry", 644],
  reports: ["reports", 585],
  profile: ["profile", 483],
};

const Tree = ({ x, r = 13, h = 30 }) => (
  <>
    <circle cx={x} cy={90 - h} r={r} />
    <path className="line" d={`M${x} 90V${90 - h}m0 9l-6-6m6 1l5-5`} />
  </>
);

// Alerts has no picture yet, so its bell is drawn here
const Bell = () => (
  <svg className="page-banner-art" viewBox="0 0 200 91" aria-hidden="true">
    <Tree x={24} r={12} h={27} />
    <path d="M54 90V24h8v66zM138 90V24h8v66zM44 24l56-18 56 18z" />
    <path d="M78 66q7-5 7-20 0-14 15-14t15 14q0 15 7 20z" />
    <path className="tint" d="M76 66h48v5H76z" />
    <circle cx="100" cy="76" r="4" />
    <path className="line" d="M100 24v8M72 42q-5 7 0 15M128 42q5 7 0 15" />
    <Tree x={174} r={15} h={33} />
  </svg>
);

export default function PageBanner({ scene, title, beside, children, as: Heading = "h2" }) {
  const [file, width] = PICTURES[scene] || [];
  return (
    <div className="page-banner">
      <div className="page-banner-row">
        <div className="page-banner-text">
          <Heading className="page-title">{title}</Heading>
          {beside}
        </div>
        {file
          ? <img className="page-banner-art" src={`/banners/${file}.webp`} alt="" width={width} height={340} />
          : <Bell />}
      </div>
      {children}
    </div>
  );
}
