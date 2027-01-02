import { useState, useEffect, useRef } from "react";
import CustomSelect from "./CustomSelect";
import { createPortal } from "react-dom";
import { useNavigate } from "react-router-dom";
import API from "../api/apiClient";
import { useToast } from "./ToastContext";
import Form, { FieldNote, SubmitButton } from "./Form";
import PageBanner from "./PageBanner";
import ConfirmModal from "./ConfirmModal";
import PhotoChoice from "./PhotoChoice";
import PhotoWays from "./PhotoWays";
import QrSlides from "./QrSlides";
import TagSheetModal from "./TagSheetModal";
import { useBackCloses, useBackSteps } from "../utils/back";
import useWide from "../utils/useWide";
import {
  ArrowRightIcon, ChevronRightIcon, DownloadIcon, LayersIcon, QrIcon, ScanIcon, ShareIcon, TagIcon, TrashIcon,
} from "./Icons";
import { readQr, watchQr } from "../utils/readQr";
import { closeSmoothly } from "../utils/motion";

const STICKER_SIZES = [[20, "Keys / Buds", "fa-key"], [25, "Bottle / Card", "fa-bottle-water"], [40, "Laptop / Bag", "fa-laptop"]];

// The item's QR code, the same as on the sticker that is saved.
function QrPicture({ reg }) {
  const [failed, setFailed] = useState(false);
  if (failed) return <span className="qr-picture empty"><QrIcon size={64} /></span>;
  return (
    <span className="qr-picture">
      <img src={API.getQrPngUrl(reg.qr_token)} alt={`QR code for ${reg.item_name}`} onError={() => setFailed(true)} />
    </span>
  );
}

const LinkRow = ({ Icon, title, text, onOpen }) => (
  <button type="button" className="card link-row" onClick={onOpen}>
    <span className="icon-tile"><Icon size={22} /></span>
    <span><strong>{title}</strong>{text}</span>
    <ChevronRightIcon />
  </button>
);

export default function RegistryPanel() {
  const toast = useToast();
  const navigate = useNavigate();
  const [items, setItems] = useState([]);
  const [allScans, setAllScans] = useState([]);
  const [view, setView] = useState("home"); // home | new | items
  const [loading, setLoading] = useState(false);
  const [itemName, setItemName] = useState("");
  const [category, setCategory] = useState("Electronics");
  const [notes, setNotes] = useState("");
  const [file, setFile] = useState(null);
  const [submitting, setSubmitting] = useState(false);

  // Download / Print QR Sticker Modal
  const [stickerItem, setStickerItem] = useState(null);
  const [sheetOpen, setSheetOpen] = useState(false); // all tags on one sheet
  const [stickerMm, setStickerMm] = useState(25);
  const [stickerHeightMm, setStickerHeightMm] = useState(25);
  const [lockAspect, setLockAspect] = useState(true);
  const [includeLabel, setIncludeLabel] = useState(true);


  const closeSticker = () => closeSmoothly(".modal-overlay", () => setStickerItem(null));

  // Checked when leaving the box, not while the number is still being typed
  const inRange = (val) => Math.max(15, Math.min(120, Number(val) || 25));
  const updateWidthMm = (val) => {
    setStickerMm(val);
    if (lockAspect) setStickerHeightMm(val);
  };

  const updateHeightMm = (val) => {
    setStickerHeightMm(val);
    if (lockAspect) setStickerMm(val);
  };

  // In-Site QR Scanner Modal
  const [scannerOpen, setScannerOpen] = useState(false);
  const [manualToken, setManualToken] = useState("");
  const [cameraError, setCameraError] = useState("");
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const scanningRef = useRef(false); // the camera may only be ready after the window was closed
  const stopReading = useRef(() => {});
  const [removing, setRemoving] = useState(null);
  const laptop = useWide(1000);

  const loadRegistry = async () => {
    setLoading(true);
    try {
      const data = await API.getRegistry();
      const regItems = data.items || [];
      setItems(regItems);
      if (regItems.length > 0) {
        const scansArrays = await Promise.all(
          regItems.map(async (reg) => {
            try {
              const r = await API.getRegistryScans(reg.qr_token);
              return (r.scans || []).map((s) => ({ ...s, item_name: reg.item_name }));
            } catch {
              return [];
            }
          })
        );
        const merged = scansArrays.flat().sort((a, b) => (b.created_at || 0) - (a.created_at || 0));
        setAllScans(merged);
      } else {
        setAllScans([]);
      }
    } catch (err) {
      toast.failed("Could not load your items", err, loadRegistry);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadRegistry();
    return () => stopCamera();
  }, []);

  const stopCamera = () => {
    scanningRef.current = false;
    stopReading.current();
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
  };

  const extractToken = (raw) => {
    const trimmed = (raw || "").trim();
    if (!trimmed) return "";
    const match = trimmed.match(/\/qr\/([\w-]+)/) || trimmed.match(/^([\w-]+)$/);
    return match ? match[1] : "";
  };

  // Any other QR code, such as a payment one, is ignored
  const openTag = (texts) => {
    const raw = texts.find((v) => v.includes("/qr/"));
    const token = raw && extractToken(raw);
    if (!token) return false;
    stopCamera();
    setScannerOpen(false);
    navigate(`/qr/${token}`);
    return true;
  };

  const scanPicture = async (picture) => {
    setCameraError("");
    try {
      const image = await createImageBitmap(picture);
      const texts = await readQr(image);
      image.close();
      if (!openTag(texts)) setCameraError("No 404 Found tag in that picture. Try a closer, sharper one.");
    } catch {
      setCameraError("That picture could not be read. Try another one.");
    }
  };

  const openScanner = async () => {
    setScannerOpen(true);
    setCameraError("");
    setManualToken("");
    scanningRef.current = true;
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        setCameraError("No camera here. Choose a picture of the tag, or paste its link.");
        return;
      }
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
      if (!scanningRef.current) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      stopReading.current = watchQr(videoRef.current, openTag, () => setCameraError("The scanner could not be loaded. Paste the tag's link instead."));
    } catch {
      setCameraError("The camera is blocked or not available. Allow it in your browser, choose a picture from your gallery, or paste the tag's link.");
    }
  };

  const handleRegister = async (e) => {
    e.preventDefault();
    toast.clear();
    setSubmitting(true);
    try {
      const fd = new FormData();
      fd.append("item_name", itemName.trim());
      fd.append("category", category);
      fd.append("notes", notes.trim());
      if (file) fd.append("file", file);
      const res = await API.registerBelonging(fd);
      const registeredName = itemName.trim();
      setItemName("");
      setNotes("");
      setFile(null);
      loadRegistry();
      if (res?.qr_token) {
        goTo("home");
        setStickerItem({ qr_token: res.qr_token, item_name: registeredName, category });
      }
    } catch (err) {
      toast.failed("Could not register the item", err);
    } finally {
      setSubmitting(false);
    }
  };

  const downloadSizedSticker = async () => {
    if (!stickerItem) return;
    const wMm = inRange(stickerMm);
    const hMm = lockAspect ? wMm : inRange(stickerHeightMm);
    const dpi = 300;
    const widthPx = Math.round((wMm / 25.4) * dpi);
    const heightPx = Math.round((hMm / 25.4) * dpi);
    const labelH = includeLabel ? Math.round(Math.min(widthPx, heightPx) * 0.2) : 0;
    const canvas = document.createElement("canvas");
    canvas.width = widthPx;
    canvas.height = heightPx + labelH;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // Subtle cut border
    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = Math.max(2, Math.round(Math.min(widthPx, heightPx) * 0.01));
    ctx.setLineDash([6, 4]);
    ctx.strokeRect(2, 2, canvas.width - 4, canvas.height - 4);
    ctx.setLineDash([]);

    try {
      const img = new Image();
      img.crossOrigin = "anonymous";
      await new Promise((resolve, reject) => {
        img.onload = resolve;
        img.onerror = reject;
        img.src = API.getQrPngUrl(stickerItem.qr_token);
      });
      const qrBox = Math.min(widthPx, heightPx);
      const pad = Math.round(qrBox * 0.07);
      const drawSize = qrBox - pad * 2;
      const offsetX = Math.round((widthPx - drawSize) / 2);
      const offsetY = Math.round((heightPx - drawSize) / 2);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(img, offsetX, offsetY, drawSize, drawSize);

      if (includeLabel) {
        ctx.fillStyle = "#0f172a";
        const font = (size) => `700 ${size}px Inter, sans-serif`;
        const size = Math.max(16, Math.round(labelH * 0.45));
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        const label = `${stickerItem.item_name || "404 Found"}`.slice(0, 28);
        ctx.font = font(size);
        const room = (canvas.width * 0.92) / ctx.measureText(label).width; // a long name gets smaller letters
        if (room < 1) ctx.font = font(Math.floor(size * room));
        ctx.fillText(label, canvas.width / 2, heightPx + labelH * 0.45);
      }

      const link = document.createElement("a");
      link.download = `qr-sticker-${stickerItem.qr_token}-${wMm}x${hMm}mm.png`;
      link.href = canvas.toDataURL("image/png");
      link.click();
      toast.success("Sticker downloaded");
    } catch {
      window.open(API.getQrPngUrl(stickerItem.qr_token), "_blank");
    }
    closeSticker();
  };

  const printSizedSticker = () => {
    if (!stickerItem) return;
    const wMm = inRange(stickerMm);
    const hMm = lockAspect ? wMm : inRange(stickerHeightMm);
    const qrUrl = API.getQrPngUrl(stickerItem.qr_token);
    const name = (stickerItem.item_name || "404 Found").replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`);
    const win = window.open("", "_blank", "width=460,height=520");
    if (!win) {
      toast.warning("Allow pop-ups to print the sticker");
      return;
    }
    win.document.write(`
      <!doctype html>
      <html>
        <head>
          <title>QR Sticker - ${name}</title>
          <style>
            @page { margin: 8mm; }
            body { margin: 0; font-family: Arial, sans-serif; display: flex; flex-direction: column; align-items: center; padding: 12mm; }
            .sticker {
              width: ${wMm}mm;
              min-height: ${hMm}mm;
              border: 1px dashed #94a3b8;
              border-radius: 2mm;
              padding: 1.5mm;
              box-sizing: border-box;
              text-align: center;
              background: #fff;
              display: flex;
              flex-direction: column;
              align-items: center;
              justify-content: center;
            }
            .sticker img { width: 100%; max-height: ${Math.max(12, hMm - 3)}mm; object-fit: contain; display: block; image-rendering: pixelated; }
            .label { font-size: ${Math.max(6, Math.round(Math.min(wMm, hMm) * 0.22))}pt; font-weight: 700; color: #0f172a; margin-top: 1mm; overflow-wrap: anywhere; max-width: 100%; }
          </style>
        </head>
        <body>
          <div class="sticker">
            <img src="${qrUrl}" alt="QR Sticker" />
            ${includeLabel ? `<div class="label">${name}</div>` : ""}
          </div>
          <script>window.onload = () => { setTimeout(() => window.print(), 250); };</script>
        </body>
      </html>
    `);
    win.document.close();
    closeSticker();
  };

  const handleDelete = async (qrToken) => {
    setRemoving(null);
    try {
      await API.deleteRegistryItem(qrToken);
      toast.success("Item removed");
      loadRegistry();
    } catch (err) {
      toast.failed("Could not remove the item", err, () => handleDelete(qrToken));
    }
  };

  const scansOf = (token) => allScans.filter((s) => s.qr_token === token);
  const goTo = (next) => { setView(next); window.scrollTo(0, 0); };
  useBackSteps(view, goTo);
  useBackCloses(closeSticker, Boolean(stickerItem));
  useBackCloses(() => { stopCamera(); setScannerOpen(false); }, scannerOpen);

  const shareQr = async (reg) => {
    const url = `${window.location.origin}/qr/${reg.qr_token}`;
    try {
      if (navigator.share) {
        await navigator.share({ title: `QR tag for ${reg.item_name}`, url });
      } else {
        await navigator.clipboard.writeText(url);
        toast.success("Link copied");
      }
    } catch (err) {
      if (err.name !== "AbortError") toast.error("Could not share the link");
    }
  };

  return (
    <div className="animate-slide-up">
      <PageBanner scene="registry" title="QR Registry" onBack={view !== "home" && (() => goTo("home"))} backLabel="Back to QR Registry" />

      {view === "home" && (
        <>
          <div className="registry-top">
            {items.length > 0 ? (
              <QrSlides items={items} paused={Boolean(stickerItem) || scannerOpen}>
                {(reg) => (
                  <>
                    <QrPicture reg={reg} />
                    <div>
                      <h3>Your Registration QR</h3>
                      <strong>{reg.item_name}</strong>
                      <p>Whoever finds it can scan this to message you.</p>
                      <div className="qr-buttons">
                        <button type="button" className="btn-primary" onClick={() => setStickerItem(reg)}><DownloadIcon />Download QR</button>
                        <button type="button" className="share-btn" aria-label="Share the link to this tag" onClick={() => shareQr(reg)}><ShareIcon size={18} /></button>
                      </div>
                    </div>
                  </>
                )}
              </QrSlides>
            ) : (
              <div className="card qr-card">
                <span className="qr-picture empty"><QrIcon size={64} /></span>
                <div>
                  <h3>Your Registration QR</h3>
                  <p>{loading ? "Loading..." : "Register your first item to get a QR tag for it."}</p>
                  {!loading && <div className="qr-buttons"><button type="button" className="btn-primary" onClick={() => goTo("new")}>Register an item</button></div>}
                </div>
              </div>
            )}

            <div className="link-rows">
              <LinkRow Icon={QrIcon} title="Register a New Item" text="Add an item and generate a QR tag" onOpen={() => goTo("new")} />
              <LinkRow Icon={LayersIcon} title={`My Registered Items${items.length ? ` (${items.length})` : ""}`} text="View scans, print all tags or remove items" onOpen={() => goTo("items")} />
              <LinkRow Icon={ScanIcon} title="Scan a QR Tag" text="Found something with a tag? Tell its owner" onOpen={openScanner} />
            </div>
          </div>

          <div className={laptop && items.length > 0 ? "registry-more" : undefined}>
          {laptop && items.length > 0 && (
            <section>
              <div className="section-line">
                <h3>Latest scans</h3>
                {allScans.length > 0 && <button type="button" onClick={() => goTo("items")}>View All <ArrowRightIcon size={15} /></button>}
              </div>
              {allScans.length > 0 ? (
                <div className="card panel">
                  <ul className="item-rows">
                    {allScans.slice(0, 3).map((scan) => (
                      <li key={scan.id}>
                        <button type="button" onClick={() => goTo("items")}>
                          <span className="row-photo"><ScanIcon size={20} /></span>
                          <span><strong>{scan.item_name}</strong><span>{scan.scanner_name || "Someone"}{scan.finder_message ? `: ${scan.finder_message}` : " scanned the tag"}</span></span>
                          <time>{new Date(scan.created_at * 1000).toLocaleDateString("en-GB", { day: "numeric", month: "short" })}</time>
                        </button>
                      </li>
                    ))}
                  </ul>
                </div>
              ) : (
                <p className="registry-none">{loading ? "Loading..." : "No scans yet. Stick the QR on your item, and messages from whoever finds it show up here."}</p>
              )}
            </section>
          )}
          <section>
          <div className="section-line"><h3>How it works</h3></div>
          <ol className="how-steps">
            {[
              [QrIcon, "1. Register", "Add your item details"],
              [TagIcon, "2. Tag", "Attach the QR to your item"],
              [ScanIcon, "3. Recover", "Anyone who signs in can scan it and message you"],
            ].map(([Icon, title, text], i) => (
              <li key={title}>
                {i > 0 && <ArrowRightIcon className="how-arrow" size={16} />}
                <span className="icon-tile"><Icon size={26} /></span>
                <strong>{title}</strong>
                <span>{text}</span>
              </li>
            ))}
          </ol>
          </section>
          </div>
        </>
      )}

      {view === "new" && (
        <Form onSubmit={handleRegister} className="card registry-form">
          <h3>Register a New Item</h3>
          <label>Item name
            <input type="text" placeholder="E.g., Laptop, Water Bottle" value={itemName} onChange={(e) => setItemName(e.target.value)} name="item_name" required />
            <FieldNote name="item_name">Enter the item's name</FieldNote>
          </label>
          <label>Category
            <CustomSelect field label="Category" value={category} onChange={setCategory} options={["Electronics", "Bottles", "ID Cards", "Bags", "Books", "Accessories", "Others"]} />
          </label>
          <label>Notes (optional)
            <input type="text" placeholder="Model, colour or sticker" value={notes} onChange={(e) => setNotes(e.target.value)} />
          </label>
          <PhotoChoice file={file} onChange={setFile} />
          <SubmitButton disabled={submitting} className="btn-primary">
            <QrIcon />{submitting ? "Generating QR..." : "Register & Generate QR"}
          </SubmitButton>
        </Form>
      )}

      {view === "items" && (
        items.length === 0 ? (
          <div className="alerts-empty">
            <QrIcon size={28} />
            <p>{loading ? "Loading..." : "No registered items yet"}</p>
            {!loading && <button type="button" className="btn-primary" onClick={() => goTo("new")}>Register an item</button>}
          </div>
        ) : (
          <>
          <div className="section-line registry-all">
            <h3>{items.length} {items.length === 1 ? "item" : "items"}</h3>
            <button type="button" onClick={() => setSheetOpen(true)}><i className="fas fa-print"></i>Print all tags</button>
          </div>
          <div className="registry-list">
            {items.map((reg) => {
              const scans = scansOf(reg.qr_token);
              return (
                <details key={reg.qr_token} className="card registry-item" open={items.length === 1}>
                  <summary>
                    <span className="icon-tile"><QrIcon size={22} /></span>
                    <span><strong>{reg.item_name}</strong>{reg.category} · {scans.length} {scans.length === 1 ? "scan" : "scans"}</span>
                    <ChevronRightIcon />
                  </summary>
                  {reg.notes && <p>{reg.notes}</p>}
                  {scans.map((log) => (
                    <div key={log.id} className="scan-entry">
                      <strong>{log.scanner_name ? log.scanner_name + (/\d/.test(log.scanner_roll || "") ? ` (${log.scanner_roll})` : "") : "Someone"}</strong>
                      <time>{new Date(log.created_at * 1000).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })}</time>
                      {log.finder_message ? <p>{log.finder_message}</p> : !log.finder_location && <p>Scanned the tag, no message sent</p>}
                      {log.finder_location && <p>Place: {log.finder_location}</p>}
                      {(log.finder_contact || log.scanner_email) && <p>Contact: {[...new Set([log.finder_contact, log.scanner_email])].filter(Boolean).join(", ")}</p>}
                    </div>
                  ))}
                  <div className="report-actions">
                    <button type="button" onClick={() => setStickerItem(reg)}><DownloadIcon />Save QR</button>
                    <button type="button" className="danger" onClick={() => setRemoving(reg)}><TrashIcon />Remove</button>
                  </div>
                </details>
              );
            })}
          </div>
          </>
        )
      )}

      {sheetOpen && <TagSheetModal items={items} sizes={STICKER_SIZES} onClose={() => setSheetOpen(false)} />}

      {removing && (
        <ConfirmModal danger title={`Remove ${removing.item_name}?`} message="Its QR tag stops working, so nobody who scans it can reach you. This cannot be undone."
          confirmLabel="Remove" onCancel={() => setRemoving(null)} onConfirm={() => handleDelete(removing.qr_token)} />
      )}

      {/* In-Site QR Scanner Modal (portaled to body to escape parent stacking contexts) */}
      {scannerOpen && createPortal(
        <div
          className="modal-overlay"
          style={{ background: "var(--bg-modal-overlay)", backdropFilter: "blur(3px)" }}
          onClick={() => { stopCamera(); setScannerOpen(false); }}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            style={{
              width: "100%",
              maxWidth: 440,
              background: "var(--c-surface)",
              borderRadius: 20,
              border: "1px solid var(--c-line)",
              boxShadow: "0 24px 60px rgba(15, 23, 42, 0.18)",
              overflow: "hidden",
            }}
          >
            <div className="edit-report-top scan-top">
              <div><h3>Scan QR Tag</h3><p>Align the QR sticker inside the frame</p></div>
              <button type="button" className="details-close" aria-label="Close" onClick={() => { stopCamera(); setScannerOpen(false); }}><i className="fas fa-times"></i></button>
            </div>

            {/* Teal Gradient Viewfinder Stage */}
            <div
              style={{
                background: "linear-gradient(155deg, #f0fdfa 0%, #e6f7f5 55%, #f8fafc 100%)",
                padding: "14px 24px",
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                gap: 16,
              }}
            >
              <div style={{ position: "relative", padding: 14, width: "100%", maxWidth: "min(270px, 35vh)" }}>
                <span style={{ position: "absolute", top: 0, left: 0, width: 16, height: 16, borderTop: "2px solid var(--c-line-green)", borderLeft: "2px solid var(--c-line-green)", borderTopLeftRadius: 6 }} />
                <span style={{ position: "absolute", top: 0, right: 0, width: 16, height: 16, borderTop: "2px solid var(--c-line-green)", borderRight: "2px solid var(--c-line-green)", borderTopRightRadius: 6 }} />
                <span style={{ position: "absolute", bottom: 0, left: 0, width: 16, height: 16, borderBottom: "2px solid var(--c-line-green)", borderLeft: "2px solid var(--c-line-green)", borderBottomLeftRadius: 6 }} />
                <span style={{ position: "absolute", bottom: 0, right: 0, width: 16, height: 16, borderBottom: "2px solid var(--c-line-green)", borderRight: "2px solid var(--c-line-green)", borderBottomRightRadius: 6 }} />

                <div
                  className="qr-scanner-frame"
                  style={{
                    borderRadius: 16,
                    overflow: "hidden",
                    boxShadow: "0 14px 30px rgba(4, 120, 87, 0.14)",
                    border: "3px solid #ffffff",
                    aspectRatio: "1 / 1",
                  }}
                >
                  <video
                    ref={videoRef}
                    style={{ width: "100%", height: "100%", objectFit: "cover", display: "block" }}
                    muted
                    playsInline
                  />
                  <div className="qr-scanner-overlay">
                    <div className="qr-reticle">
                      <span className="qr-corner tl" />
                      <span className="qr-corner tr" />
                      <span className="qr-corner bl" />
                      <span className="qr-corner br" />
                      <span className="qr-scan-line" />
                    </div>
                  </div>
                </div>
              </div>

              <span
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: 6,
                  padding: "5px 14px",
                  borderRadius: 999,
                  background: "var(--c-surface)",
                  border: "1px solid var(--c-line)",
                  fontSize: "0.74rem",
                  fontWeight: 600,
                  color: "var(--c-ink-soft)",
                }}
              >
                <i className="fas fa-user-check" style={{ color: "var(--c-green)" }}></i>
                Your campus identity is shared on scan
              </span>
            </div>

            {/* Bottom Controls */}
            <div style={{ padding: "16px 20px", borderTop: "1px solid var(--c-line)" }} className="space-y-3">
              {cameraError && (
                <p style={{ fontSize: "0.78rem", color: "var(--c-amber)", background: "var(--c-amber-tint)", border: "1px solid var(--c-line-amber)", padding: "8px 12px", borderRadius: 10, margin: 0 }}>
                  {cameraError}
                </p>
              )}
              <PhotoWays fullSize camera={false} gallery="Scan a picture from gallery" onPick={scanPicture} />
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  const tok = extractToken(manualToken);
                  if (!tok) {
                    setCameraError("That is not a 404 Found tag. Paste the link from the tag, or its code.");
                    return;
                  }
                  stopCamera();
                  setScannerOpen(false);
                  navigate(`/qr/${tok}`);
                }}
                className="flex gap-2"
              >
                <input
                  type="text"
                  aria-label="Tag link or code"
                  placeholder="Or paste the tag's link"
                  value={manualToken}
                  onChange={(e) => setManualToken(e.target.value)}
                  style={{ flex: 1, minWidth: 0, borderRadius: 10 }}
                />
                <button type="submit" className="btn-primary" disabled={!manualToken.trim()} style={{ padding: "0 18px", flexShrink: 0 }}>
                  Open
                </button>
              </form>
            </div>
          </div>
        </div>,
        document.body
      )}

      {/* Download / Print Sized QR Sticker Modal */}
      {stickerItem && createPortal(
        <div className="modal-overlay" onClick={closeSticker}>
          <div className="sticker-modal" role="dialog" aria-modal="true" aria-label="Download QR sticker" onClick={(e) => e.stopPropagation()}>
            <div className="edit-report-top">
              <h3>Download QR Sticker</h3>
              <button type="button" className="details-close" onClick={closeSticker} aria-label="Close"><i className="fas fa-times"></i></button>
            </div>

            <div className="sticker-preview">
              <div>
                <img src={API.getQrPngUrl(stickerItem.qr_token)} alt="Preview of the sticker" />
                {includeLabel && <span>{stickerItem.item_name || "404 Found"}</span>}
              </div>
              <p><strong>{stickerMm} × {lockAspect ? stickerMm : stickerHeightMm} mm</strong>Size when printed</p>
            </div>

            <div className="sticker-options">
              <div className="sticker-sizes">
                {STICKER_SIZES.map(([mm, use, icon]) => (
                  <button key={mm} type="button" aria-pressed={Number(stickerMm) === mm && (lockAspect || Number(stickerHeightMm) === mm)}
                    onClick={() => { setStickerMm(mm); setStickerHeightMm(mm); }}>
                    <i className={`fas ${icon}`}></i>
                    <strong>{mm} mm</strong>
                    <span>{use}</span>
                  </button>
                ))}
              </div>

              <div className="sticker-custom">
                <label>Width (mm)
                  <input type="number" min="15" max="120" value={stickerMm}
                    onChange={(e) => updateWidthMm(e.target.value)} onBlur={(e) => updateWidthMm(inRange(e.target.value))} />
                </label>
                <button type="button" className="share-btn" aria-pressed={lockAspect} aria-label="Same width and height" title="Same width and height"
                  onClick={() => { if (!lockAspect) setStickerHeightMm(stickerMm); setLockAspect(!lockAspect); }}>
                  <i className={`fas ${lockAspect ? "fa-lock" : "fa-lock-open"}`}></i>
                </button>
                <label>Height (mm)
                  <input type="number" min="15" max="120" value={lockAspect ? stickerMm : stickerHeightMm}
                    onChange={(e) => updateHeightMm(e.target.value)} onBlur={(e) => updateHeightMm(inRange(e.target.value))} />
                </label>
              </div>

              <div className="sticker-label">
                <span id="sticker-label">Item name below the QR</span>
                <button type="button" role="switch" aria-checked={includeLabel} aria-labelledby="sticker-label" onClick={() => setIncludeLabel((v) => !v)}></button>
              </div>

              <div className="edit-report-buttons">
                <button type="button" className="btn-secondary" onClick={printSizedSticker}><i className="fas fa-print mr-1"></i> Print</button>
                <button type="button" className="btn-primary" onClick={downloadSizedSticker}><i className="fas fa-download mr-1"></i> Download</button>
              </div>
            </div>
          </div>
        </div>,
        document.body
      )}
    </div>
  );
}
