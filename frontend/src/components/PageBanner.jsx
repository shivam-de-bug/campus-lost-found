/* The pale header at the top of every student page. Each page has its own drawing:
   white shapes with green lines, standing on the bottom edge of the banner (y = 90). */

const Tree = ({ x, r = 13, h = 30 }) => (
  <>
    <circle cx={x} cy={90 - h} r={r} />
    <path className="line" d={`M${x} 90V${90 - h}m0 9l-6-6m6 1l5-5`} />
  </>
);

const SCENES = {
  // The academic block
  browse: (
    <>
      <Tree x={22} r={15} h={34} />
      <path d="M50 90V28l26-14v76z" />
      <path d="M76 14l84 24v52H76z" />
      <path className="tint" d="M58 38l9-4v44l-9 2zM86 28l11 3v12l-11-2zM105 34l11 3v11l-11-2zM124 39l11 3v10l-11-2zM143 45l9 2v9l-9-1zM86 54h11v12H86zM143 65h9v10h-9z" />
      <path d="M104 62h32v6h-32zM108 68h24v22h-24z" />
      <path className="line" d="M120 68v22" />
      <Tree x={178} r={12} h={27} />
    </>
  ),
  // A shelf of belongings under a magnifying glass
  search: (
    <>
      <path d="M18 84h150v6H18z" />
      <path d="M28 84V46h9v38zM37 84V52h8v32z" />
      <path className="tint" d="M45 84l7-34 8 2-7 32z" />
      <path d="M142 84V52q0-5 4-7v-7h10v7q4 2 4 7v32z" />
      <path className="tint" d="M142 60h18v12h-18z" />
      <path d="M76 84V56q0-14 16-14t16 14v28z" />
      <path className="line" d="M85 43v-4q0-5 7-5t7 5v4" />
      <path className="tint" d="M82 66h20v12H82z" />
      <circle className="glass" cx="100" cy="42" r="27" />
      <path className="thick" d="M120 62l18 18" />
    </>
  ),
  // A backpack forgotten on a bench
  lost: (
    <>
      <Tree x={168} r={20} h={48} />
      <path d="M24 44h104v7H24zM24 55h104v7H24zM18 70h116v6H18z" />
      <path className="line" d="M32 76v14M120 76v14M32 44v26M120 44v26" />
      <path d="M56 70V46q0-15 16-15t16 15v24z" />
      <path className="line" d="M66 32v-4q0-4 6-4t6 4v4" />
      <path className="tint" d="M62 54h20v12H62z" />
      <path className="line" d="M68 59h8M104 70q6-14 10 0" />
    </>
  ),
  // Things handed in at the desk
  found: (
    <>
      <path d="M58 48h74v42H58z" />
      <path d="M58 48L44 36h36l15 12zM132 48l14-12h-36l-15 12z" />
      <path d="M80 48V26q0-4 3-5v-6h8v6q3 1 3 5v22z" />
      <path className="tint" d="M80 32h14v8H80z" />
      <path className="line" d="M106 48V28q0-9 8-9t8 9v5" />
      <path className="tint" d="M82 62h26v14H82z" />
      <path className="line" d="M88 69h14" />
      <path d="M150 74h30v16h-30z" />
      <path className="line" d="M157 74v-5q0-4 8-4t8 4v5M10 90V72h26v18M17 78h12" />
    </>
  ),
  // A bottle and keys wearing QR tags
  registry: (
    <>
      <path d="M22 90h92l-8-8H30zM32 82V34q0-4 4-4h64q4 0 4 4v48z" />
      <path className="tint" d="M54 42h28v28H54z" />
      <path className="line" d="M58 46h7v7h-7zM71 46h7v7h-7zM58 59h7v7h-7zM71 59h3v3M78 59v7h-7" />
      <path d="M130 90V46q0-6 5-8v-9h14v9q5 2 5 8v44z" />
      <path className="tint" d="M130 56h24v16h-24z" />
      <circle cx="175" cy="58" r="9" />
      <path className="line" d="M175 67v20m0-6h6m-6-6h5" />
      <circle className="tint" cx="175" cy="57" r="3" />
    </>
  ),
  // The campus bell
  alerts: (
    <>
      <Tree x={24} r={12} h={27} />
      <path d="M54 90V24h8v66zM138 90V24h8v66zM44 24l56-18 56 18z" />
      <path d="M78 66q7-5 7-20 0-14 15-14t15 14q0 15 7 20z" />
      <path className="tint" d="M76 66h48v5H76z" />
      <circle cx="100" cy="76" r="4" />
      <path className="line" d="M100 24v8M72 42q-5 7 0 15M128 42q5 7 0 15" />
      <Tree x={174} r={15} h={33} />
    </>
  ),
  // A notice board
  reports: (
    <>
      <path d="M40 90V14h6v76zM148 90V14h6v76z" />
      <path d="M32 16h130v54H32z" />
      <path className="tint" d="M42 25h30v36H42z" />
      <path d="M82 22h30v26H82zM122 27h30v34h-30zM84 53h26v11H84z" />
      <path className="line" d="M48 34h18M48 41h18M48 48h11M88 30h18M88 37h11M128 47h18M128 54h11M131 36l4 4 8-7" />
      <circle className="dot" cx="57" cy="25" r="2" />
      <circle className="dot" cx="97" cy="22" r="2" />
      <circle className="dot" cx="137" cy="27" r="2" />
      <Tree x={180} r={11} h={24} />
    </>
  ),
  // The guard's booth, talking
  chat: (
    <>
      <path d="M26 90V42h54v48zM18 42l8-14h54l8 14z" />
      <path className="tint" d="M34 50h26v18H34z" />
      <path d="M66 52h9v38h-9z" />
      <circle cx="47" cy="59" r="5" />
      <path d="M38 68q1-5 9-5t9 5z" />
      <path className="line" d="M30 68h34" />
      <path d="M104 12h52q6 0 6 6v18q0 6-6 6h-40l-10 9v-9h-2q-6 0-6-6V18q0-6 6-6z" />
      <path className="line" d="M109 23h40M109 31h26" />
      <path className="tint" d="M130 56h42q5 0 5 5v12q0 5-5 5h-2v8l-9-8h-31q-5 0-5-5V61q0-5 5-5z" />
      <path className="line" d="M137 67h.1M151 67h.1M165 67h.1" />
    </>
  ),
  // A campus ID card on its strap
  profile: (
    <>
      <path className="line" d="M84 0l12 22M116 0l-12 22" />
      <path className="tint" d="M94 20h12v9H94z" />
      <path d="M52 29h96q5 0 5 5v46q0 5-5 5H52q-5 0-5-5V34q0-5 5-5z" />
      <path className="tint" d="M57 40h30v34H57z" />
      <circle cx="72" cy="52" r="6" />
      <path d="M61 74q0-12 11-12t11 12z" />
      <path className="line" d="M98 44h42M98 54h30M98 69v7M103 69v7M109 69v7M113 69v7M119 69v7M125 69v7M129 69v7" />
    </>
  ),
  // A phone reading a QR tag
  scan: (
    <>
      <path d="M116 90V40q0-6 6-8v-9h18v9q6 2 6 8v50z" />
      <path className="tint" d="M120 48h22v22h-22z" />
      <path className="line" d="M124 52h5v5h-5zM133 52h5v5h-5zM124 61h5v5h-5zM133 61h5v5" />
      <path d="M36 18h32q5 0 5 5v62q0 5-5 5H36q-5 0-5-5V23q0-5 5-5z" />
      <path className="tint" d="M37 28h30v46H37z" />
      <path className="line" d="M48 82h8M44 42v-5h5M60 42v-5h-5M44 58v5h5M60 58v5h-5M80 44l28 6M80 62l28 4" />
      <Tree x={174} r={13} h={29} />
    </>
  ),
};

export default function PageBanner({ scene, title, beside, children, as: Heading = "h2" }) {
  return (
    <div className="page-banner">
      <div className="page-banner-row">
        <div className="page-banner-text">
          <Heading className="page-title">{title}</Heading>
          {beside}
        </div>
        <svg className="page-banner-art" viewBox="0 0 200 91" aria-hidden="true">{SCENES[scene]}</svg>
      </div>
      {children}
    </div>
  );
}
