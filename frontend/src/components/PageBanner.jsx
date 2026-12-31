/* The pale header at the top of every student page, with the page's own illustration.
   The pictures are in public/banners, cropped to the drawing and 340px high. */

const PICTURES = { // file name, width, line under the title
  browse: ["browse", 630, "Explore lost and found items on campus"],
  search: ["search", 647, "Find matching items using images and text"],
  report: ["report", 483, "Report a lost item or a found item on campus"],
  lost: ["report", 483, "Tell us what you lost"],
  found: ["report", 483, "Help it get back to its owner"],
  chat: ["chat", 553, "Message security, admin or get help with your reports"],
  registry: ["registry", 644, "Register your belongings with a unique QR for faster recovery"],
  scan: ["registry", 644, "Let its owner know"],
  alerts: ["alerts", 647, "Stay updated on your reports, matches and messages"],
  reports: ["reports", 585, "Track and manage your reported items"],
  profile: ["profile", 483, "Your account and activity"],
};

export default function PageBanner({ scene, title, beside, children, as: Heading = "h2" }) {
  const [file, width, line] = PICTURES[scene];
  return (
    <div className="page-banner">
      <div className="page-banner-row">
        <div className="page-banner-text">
          <div className="page-banner-title">
            <Heading className="page-title">{title}</Heading>
            {beside}
          </div>
          <p>{line}</p>
        </div>
        <img className="page-banner-art" src={`/banners/${file}.webp`} alt="" width={width} height={340} />
      </div>
      {children}
    </div>
  );
}
