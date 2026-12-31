import { ArrowLeftIcon } from "./Icons";

/* The pale header at the top of every page, with the page's own illustration.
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
  "guard-desk": ["guard-desk", 598],
  "guard-add": ["guard-add", 571],
  "guard-claims": ["guard-claims", 633],
  "guard-handover": ["guard-handover", 590],
  "guard-given": ["guard-given", 535],
  "guard-chat": ["guard-chat", 626],
  "admin-dashboard": ["admin-dashboard", 738, "Lost and found activity across campus"],
  "admin-items": ["admin-items", 596, "Every lost and found item, in one place"],
  "admin-claims": ["admin-disputes", 704, "Claims and disputed items"],
  "admin-trends": ["admin-trends", 529, "What gets lost, where, and how much comes back"],
  "admin-reports": ["admin-reports", 529, "Create and download reports"],
  "admin-chat": ["admin-chat", 559, "Messages with students and guards"],
  "admin-staff": ["admin-staff", 552, "Add or remove guards and admins"],
};

// Guard pages give their own line, in the chosen language. Buttons (action) go on the right, before the picture.
// Pages opened from another one give onBack, for the arrow before the title.
export default function PageBanner({ scene, title, line: ownLine, action, beside, onBack, backLabel = "Back", children, as: Heading = "h2" }) {
  const [file, width, usualLine] = PICTURES[scene];
  return (
    <div className={`page-banner ${onBack ? "has-back" : ""}`}>
      <div className="page-banner-row">
        <div className="page-banner-text">
          <div className="page-banner-title">
            {onBack && <button type="button" className="page-back" aria-label={backLabel} onClick={onBack}><ArrowLeftIcon size={20} /></button>}
            <Heading className="page-title">{title}</Heading>
            {beside}
          </div>
          <p>{ownLine || usualLine}</p>
        </div>
        {action && <div className="page-banner-action">{action}</div>}
        <img className="page-banner-art" src={`/banners/${file}.webp`} alt="" width={width} height={340} />
      </div>
      {children}
    </div>
  );
}
