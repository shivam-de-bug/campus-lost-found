import { useEffect, useMemo, useState } from "react";
import { createPortal } from "react-dom";
import API from "../api/apiClient";
import { useBackCloses } from "../utils/back";
import { closeSmoothly } from "../utils/motion";
import { drawSheets } from "../utils/tagSheet";
import { useToast } from "./ToastContext";

// All tags of a student on A4 paper, to print or save in one go. What is shown is what is printed.
export default function TagSheetModal({ items, sizes, onClose }) {
  const toast = useToast();
  const [mm, setMm] = useState(25);
  const [withNames, setWithNames] = useState(true);
  const [tags, setTags] = useState(null);
  const [problem, setProblem] = useState(false);
  const close = () => closeSmoothly(".modal-overlay", onClose);
  useBackCloses(close);

  useEffect(() => {
    let left = false;
    Promise.all([
      document.fonts.load("600 20px Inter").catch(() => {}),
      ...items.map(async (reg) => ({ name: reg.item_name || "404 Found", picture: await API.getQrPicture(reg.qr_token) })),
    ]).then(([, ...all]) => { if (!left) setTags(all); }, () => { if (!left) setProblem(true); });
    return () => { left = true; };
  }, [items]);
  // One address of a picture for each page
  const sheets = useMemo(() => (tags ? drawSheets(tags, mm, withNames).map((page) => page.toDataURL("image/png")) : []), [tags, mm, withNames]);

  const print = () => {
    const win = window.open("", "_blank", "width=720,height=900");
    if (!win) { toast.warning("Allow pop-ups to print the tags"); return; }
    win.document.write(`<!doctype html><html><head><title>404 Found QR tags</title><style>
      @page { size: A4; margin: 0; }
      html, body { margin: 0; }
      img { display: block; width: 210mm; height: 296.9mm; break-after: page; }
      img:last-of-type { break-after: auto; }
    </style></head><body>${sheets.map((src) => `<img src="${src}" alt="">`).join("")}
      <script>window.onload = () => { setTimeout(() => window.print(), 250); };</script></body></html>`);
    win.document.close();
    close();
  };

  const download = () => {
    sheets.forEach((src, i) => {
      const link = document.createElement("a");
      link.download = `404-found-qr-tags${sheets.length > 1 ? `-${i + 1}` : ""}.png`;
      link.href = src;
      link.click();
    });
    toast.success(sheets.length > 1 ? `${sheets.length} pages downloaded` : "Sheet downloaded");
    close();
  };

  return createPortal(
    <div className="modal-overlay" onClick={close}>
      <div className="sticker-modal sheet-modal" role="dialog" aria-modal="true" aria-label="Print all tags" onClick={(e) => e.stopPropagation()}>
        <div className="edit-report-top">
          <h3>Print All Tags</h3>
          <button type="button" className="details-close" onClick={close} aria-label="Close"><i className="fas fa-times"></i></button>
        </div>

        <div className="sticker-preview sheet-preview">
          {problem ? <p role="alert">The tags could not be loaded. Check your connection and try again.</p>
            : sheets.length ? <img src={sheets[0]} alt="The first page as it will be printed" /> : <p role="status">Loading your tags...</p>}
          {!problem && <p><strong>{items.length} {items.length === 1 ? "tag" : "tags"}</strong>{sheets.length > 1 ? `On ${sheets.length} A4 pages` : "On one A4 page"}</p>}
        </div>

        <div className="sticker-options">
          <div className="sticker-sizes">
            {sizes.map(([size, use, icon]) => (
              <button key={size} type="button" aria-pressed={mm === size} onClick={() => setMm(size)}>
                <i className={`fas ${icon}`}></i>
                <strong>{size} mm</strong>
                <span>{use}</span>
              </button>
            ))}
          </div>
          <div className="sticker-label">
            <span id="sheet-label">Item names below the QR</span>
            <button type="button" role="switch" aria-checked={withNames} aria-labelledby="sheet-label" onClick={() => setWithNames((v) => !v)}></button>
          </div>
          <p className="sheet-tip">Print at 100% size. To keep it as a PDF, choose Save as PDF in the print window.</p>
          <div className="edit-report-buttons">
            <button type="button" className="btn-secondary" disabled={!sheets.length} onClick={download}><i className="fas fa-download mr-1"></i> Download</button>
            <button type="button" className="btn-primary" disabled={!sheets.length} onClick={print}><i className="fas fa-print mr-1"></i> Print</button>
          </div>
        </div>
      </div>
    </div>,
    document.body
  );
}
