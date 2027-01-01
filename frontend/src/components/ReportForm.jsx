import { useState, useEffect, useRef } from "react";
import CustomSelect from "./CustomSelect";
import API from "../api/apiClient";
import Form, { FieldNote, SubmitButton } from "./Form";
import PageBanner from "./PageBanner";
import { PlacePicks } from "./KeptAt";
import PhotoWays from "./PhotoWays";
import { readDraft, writeDraft } from "../utils/reportDraft";
import PlaceInput from "./PlaceInput";
import VisitedPlaces from "./VisitedPlaces";

const MAX_EXTRA = 2;

export default function ReportForm({ onSubmit, loading, onCancel, initialType = "found", hideHeader = false, keptPlaces = null, items, onOpenItem }) {
  const currentUser = API.getCurrentUser();
  const defaultContact = currentUser?.role === "guard" ? "111111111" : (currentUser?.email || "");
  const defaultLocation = currentUser?.role === "guard" ? "Main Gate" : "";

  const [reportType, setReportType] = useState(initialType);
  const blank = {
    description: "",
    location: defaultLocation,
    contact: defaultContact,
    category: "",
    hidden_detail: "",
    time_window: "",
    kept_at: "",
    spot: "",
    visited: "",
  };
  const email = currentUser?.email || "";
  const [draft] = useState(() => readDraft(email, initialType));
  const [showKept, setShowKept] = useState(Boolean(draft));
  const [formData, setFormData] = useState({ ...blank, ...draft });
  const [reportFile, setReportFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [extraPhotos, setExtraPhotos] = useState([]); // { file, url }
  const [vlmTags, setVlmTags] = useState(null);
  const [tagging, setTagging] = useState(false);
  const latestFile = useRef(null);
  // Consent is an explicit opt-in: starts unticked and must be ticked before submitting.
  const [consentAccepted, setConsentAccepted] = useState(false);

  useEffect(() => {
    setReportType(initialType);
  }, [initialType]);

  // Keeps what was typed, in case the page is closed or reloaded before the report is sent
  useEffect(() => {
    const typed = Object.keys(blank).some((k) => formData[k] !== blank[k]);
    writeDraft(email, reportType, typed ? formData : null);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- only what was typed matters
  }, [formData, reportType]);

  const forgetDraft = () => ["lost", "found"].forEach((type) => writeDraft(email, type, null));

  const startOver = () => {
    forgetDraft();
    setFormData(blank);
    setShowKept(false);
  };

  const cancel = () => {
    forgetDraft();
    onCancel();
  };

  const categoryChosen = useRef(Boolean(draft?.category)); // the AI's guess must not replace the person's own choice
  const categories = ["Electronics", "Bottles", "ID Cards", "Bags", "Books", "Accessories", "Others"];

  const handleChange = (e) => {
    const { name, value } = e.target;
    if (name === "category") categoryChosen.current = true;
    setFormData((prev) => ({ ...prev, [name]: value }));
  };

  const choosePhoto = async (file) => {
    latestFile.current = file;
    setShowKept(false);
    setReportFile(file);
    setPreviewUrl(file ? URL.createObjectURL(file) : null);
    setVlmTags(null);
    if (file && reportType === "found") {
      setTagging(true);
      try {
        const res = await API.autoTagImage(file, formData.category);
        if (res?.tags && latestFile.current === file) {
          setVlmTags(res.tags);
          setFormData((prev) => ({
            ...prev,
            category: (categoryChosen.current && prev.category) || res.tags.suggested_category || prev.category || "",
          }));
        }
      } catch (err) {
        console.warn("Auto-tag skipped:", err);
      } finally {
        if (latestFile.current === file) setTagging(false);
      }
    } else {
      setTagging(false);
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    const sent = await onSubmit(
      { ...formData, vlm_tags: vlmTags ? JSON.stringify(vlmTags) : "", extraFiles: extraPhotos.map((x) => x.file) },
      reportFile,
      reportType
    );
    if (!sent) return;
    forgetDraft();
    setShowKept(false);
    setFormData(blank);
    setReportFile(null);
    setPreviewUrl(null);
    setExtraPhotos([]);
    setVlmTags(null);
  };

  return (
    <div className="animate-slide-up">
      {!hideHeader ? (
        <>
          <PageBanner scene={reportType} title={reportType === "lost" ? "Report Lost Item" : "Report Found Item"} onBack={onCancel} />
          <div className="tab-switcher report-mode-switcher mb-5">
            <button type="button" onClick={() => setReportType("lost")} className={reportType === "lost" ? "active" : ""}>
              <span className="desktop-only-block">Report Lost</span>
              <span className="mobile-only-block">Lost</span>
            </button>
            <button type="button" onClick={() => setReportType("found")} className={reportType === "found" ? "active" : ""}>
              <span className="desktop-only-block">Report Found</span>
              <span className="mobile-only-block">Found</span>
            </button>
          </div>
        </>
      ) : (
        <div className="tab-switcher mb-5" style={{ width: "100%", maxWidth: "100%" }}>
          <button type="button" onClick={() => setReportType("found")} className={reportType === "found" ? "active" : ""}>
            <i className="fas fa-cube mr-1"></i> Report Found Item
          </button>
          <button type="button" onClick={() => setReportType("lost")} className={reportType === "lost" ? "active" : ""}>
            <i className="fas fa-search mr-1"></i> Report Lost Item
          </button>
        </div>
      )}

      <div className="card" style={{ borderRadius: "var(--radius-xl)" }}>
        <div className="card-body mobile-compact-card-body" style={{ padding: "var(--space-6)" }}>
          {showKept && (
            <div className="kept-note" role="status">
              <span>We kept what you typed last time.</span>
              <button type="button" className="line-btn" onClick={startOver}>Start over</button>
            </div>
          )}
          <Form onSubmit={handleSubmit} className="space-y-5">
            {/* 2-Column Top Grid: Photo Upload Left + Description/Hidden Detail Right */}
            <div className="grid gap-5" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))" }}>
              <div>
                <label style={{ display: "block", fontSize: "0.8rem", fontWeight: 700, color: "var(--text-primary)", marginBottom: 8 }}>
                  Item Photos {reportType === "found" ? "*" : "(Optional)"}
                </label>
                <div className="upload-zone photo-zone">
                  {/* Not a real field: tells the form whether a photo was chosen */}
                  <input type="text" name="photo" className="photo-given" tabIndex={-1} aria-hidden="true" required={reportType === "found"} value={reportFile ? "yes" : ""} onChange={() => {}} />
                  {previewUrl ? (
                    <div className="photo-zone-chosen">
                      <img src={previewUrl} alt="The photo you chose" />
                      <button type="button" aria-label="Remove photo" onClick={() => choosePhoto(null)}><i className="fas fa-times"></i></button>
                    </div>
                  ) : (
                    <>
                      <div className="upload-zone-icon"><i className="fas fa-image"></i></div>
                      <p><strong>Add a photo of the item</strong></p>
                    </>
                  )}
                  <p>{tagging ? "The AI is looking at your photo..." : "Faces & ID numbers are automatically blurred"}</p>
                  <PhotoWays onPick={choosePhoto} />
                </div>
                <FieldNote name="photo">Add a photo of the item</FieldNote>

                {reportType === "found" && (
                  <div style={{ marginTop: 10 }}>
                    <label style={{ display: "block", fontSize: "0.72rem", color: "var(--text-muted)", marginBottom: 4 }}>
                      Extra Angles (Optional, up to 2):
                    </label>
                    <div className="extra-photos">
                      {extraPhotos.map(({ url }) => (
                        <button key={url} type="button" aria-label="Remove this extra photo" onClick={() => setExtraPhotos((all) => all.filter((x) => x.url !== url))}>
                          <img src={url} alt="" /><i className="fas fa-times"></i>
                        </button>
                      ))}
                      {extraPhotos.length < MAX_EXTRA && (
                        <PhotoWays multiple onPick={(file) => {
                          const photo = { file, url: URL.createObjectURL(file) };
                          setExtraPhotos((all) => [...all, photo].slice(0, MAX_EXTRA));
                        }} />
                      )}
                    </div>
                  </div>
                )}

                {vlmTags && (
                  <div style={{ marginTop: 10, padding: "8px 12px", borderRadius: 8, background: "var(--info-subtle)", border: "1px solid var(--c-line-green)", fontSize: "0.74rem", color: "var(--c-blue)" }}>
                    <strong>AI Auto-Tags:</strong> Brand: {vlmTags.brand} · Color: {vlmTags.color} · Condition: {vlmTags.condition}
                  </div>
                )}
              </div>

              <div className="space-y-4">
                <div>
                  <label style={{ display: "block", fontSize: "0.8rem", fontWeight: 700, color: "var(--text-primary)", marginBottom: 6 }}>
                    Item Description *
                  </label>
                  <textarea
                    name="description"
                    value={formData.description}
                    onChange={handleChange}
                    placeholder="E.g., black wallet, brand, colour, key features..."
                    rows="3"
                    required
                  />
                  <FieldNote name="description">Describe the item</FieldNote>
                </div>

                {reportType === "found" ? (
                  <div>
                    <label style={{ display: "block", fontSize: "0.8rem", fontWeight: 700, color: "var(--text-primary)", marginBottom: 6 }}>
                      Private Verification Detail <span style={{ fontSize: "0.7rem", fontWeight: 500, color: "var(--text-muted)" }}>(never shown publicly)</span>
                    </label>
                    <textarea
                      name="hidden_detail"
                      value={formData.hidden_detail}
                      onChange={handleChange}
                      placeholder="E.g., lockscreen wallpaper, sticker, scratch, etc."
                      rows="3"
                    />
                  </div>
                ) : (
                  <div>
                    <label style={{ display: "block", fontSize: "0.8rem", fontWeight: 700, color: "var(--text-primary)", marginBottom: 6 }}>
                      Approximate Time Window
                    </label>
                    <input
                      type="text"
                      name="time_window"
                      value={formData.time_window}
                      onChange={handleChange}
                      placeholder="E.g., Today 10:00 AM - 12:30 PM"
                    />
                  </div>
                )}
              </div>
            </div>

            {/* Bottom Grid: Location, Category, Contact, Submit */}
            <div className="grid gap-3" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))", alignItems: "start" }}>
              <div>
                <label style={{ display: "block", fontSize: "0.75rem", fontWeight: 700, color: "var(--text-primary)", marginBottom: 6 }}>
                  {reportType === "found" ? "Location Found *" : "Approximate Location *"}
                </label>
                <PlaceInput
                  name="location"
                  title={reportType === "found" ? "Where you found it" : "Where you lost it"}
                  value={formData.location}
                  spot={formData.spot}
                  onChange={(location, spot) => setFormData((prev) => ({ ...prev, location, spot }))}
                  placeholder="E.g., Library, LHC C01"
                  style={{ height: 44 }}
                  required
                />
                <FieldNote name="location">Enter the place</FieldNote>
              </div>

              <div>
                <label style={{ display: "block", fontSize: "0.75rem", fontWeight: 700, color: "var(--text-primary)", marginBottom: 6 }}>
                  Category *
                </label>
                <CustomSelect field name="category" required label="Category" placeholder="Select category" value={formData.category} onChange={(value) => handleChange({ target: { name: "category", value } })} options={categories} />
                <FieldNote name="category">Choose a category</FieldNote>
              </div>

              <div>
                <label style={{ display: "block", fontSize: "0.75rem", fontWeight: 700, color: "var(--text-primary)", marginBottom: 6 }}>
                  Contact *
                </label>
                <input
                  type="text"
                  name="contact"
                  value={formData.contact}
                  onChange={handleChange}
                  placeholder="Phone or @iiitd.ac.in"
                  style={{ height: 44 }}
                  required
                />
                <FieldNote name="contact">Enter your phone number or email</FieldNote>
              </div>

              {keptPlaces && reportType === "found" && (
                <div>
                  <label htmlFor="kept-at" style={{ display: "block", fontSize: "0.75rem", fontWeight: 700, color: "var(--text-primary)", marginBottom: 6 }}>
                    Where is it kept?
                  </label>
                  <input
                    id="kept-at"
                    type="text"
                    name="kept_at"
                    value={formData.kept_at}
                    onChange={handleChange}
                    placeholder="E.g., Gate 1, shelf B"
                    maxLength={80}
                    style={{ height: 44 }}
                  />
                  <PlacePicks places={keptPlaces} value={formData.kept_at} onPick={(kept_at) => setFormData((prev) => ({ ...prev, kept_at }))} />
                </div>
              )}
            </div>

            {reportType === "lost" && items && (
              <VisitedPlaces location={formData.location} value={formData.visited} items={items} onOpenItem={onOpenItem}
                onChange={(visited, place) => setFormData((prev) => ({ ...prev, visited, ...(place && { location: place, spot: "" }) }))} />
            )}

            <p style={{ margin: "12px 0 0", fontSize: "0.8rem", color: "var(--text-secondary)" }}>
              Only report items lost or found on campus, and describe them accurately.
            </p>

            <div className="report-end">
              <div>
                <label className="flex items-start gap-2" style={{ fontSize: "0.74rem", color: "var(--text-muted)", cursor: "pointer" }}>
                  <input
                    name="consent"
                    type="checkbox"
                    required
                    checked={consentAccepted}
                    onChange={(e) => setConsentAccepted(e.target.checked)}
                    style={{ width: "auto", marginTop: 2 }}
                  />
                  <span>
                    {reportType === "found"
                      ? "I agree to storing this report. It leaves the site after 30 days if nobody claims the item, or two weeks after its owner gets it. The admins keep a text record. Faces and visible ID numbers are blurred automatically."
                      : "I agree to storing this report until I close it, or don't answer when asked if the item is still missing. It is deleted about 30 days after that. Faces and visible ID numbers are blurred automatically."}
                  </span>
                </label>
                <FieldNote name="consent">Tick this box to submit your report</FieldNote>
              </div>
              <div className="flex gap-2 report-buttons">
                <SubmitButton disabled={loading} className="btn-primary flex-1" style={{ height: 44, whiteSpace: "nowrap", padding: "0 16px" }}>
                  <i className={loading ? "fas fa-circle-notch fa-spin" : "fas fa-paper-plane"}></i>
                  <span>{loading ? "Submitting..." : "Submit Report"}</span>
                </SubmitButton>
                {onCancel && (
                  <button type="button" onClick={cancel} className="btn-secondary" style={{ height: 44, whiteSpace: "nowrap", padding: "0 14px" }}>
                    Cancel
                  </button>
                )}
              </div>
            </div>
          </Form>
        </div>
      </div>
    </div>
  );
}
