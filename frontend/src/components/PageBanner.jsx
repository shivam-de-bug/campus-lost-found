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
  alerts: ["alerts", 647],
  reports: ["reports", 585],
  profile: ["profile", 483],
};

export default function PageBanner({ scene, title, beside, children, as: Heading = "h2" }) {
  const [file, width] = PICTURES[scene];
  return (
    <div className="page-banner">
      <div className="page-banner-row">
        <div className="page-banner-text">
          <Heading className="page-title">{title}</Heading>
          {beside}
        </div>
        <img className="page-banner-art" src={`/banners/${file}.webp`} alt="" width={width} height={340} />
      </div>
      {children}
    </div>
  );
}
