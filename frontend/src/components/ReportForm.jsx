import { useState, useEffect, useRef } from "react";
import API from "../api/apiClient";
import Form, { FieldNote, SubmitButton } from "./Form";
import PageBanner from "./PageBanner";
import { PlacePicks } from "./KeptAt";

export default function ReportForm({ onSubmit, loading, onCancel, initialType = "found", hideHeader = false, keptPlaces = null }) {
  const currentUser = API.getCurrentUser();
  const defaultContact = currentUser?.role === "guard" ? "111111111" : (currentUser?.email || "");
  const defaultLocation = currentUser?.role === "guard" ? "Main Gate" : "";

  const [reportType, setReportType] = useState(initialType);
  const [formData, setFormData] = useState({
    description: "",
    location: defaultLocation,
    contact: defaultContact,
    category: "",
    hidden_detail: "",
    time_window: "",
    kept_at: "",
  });
  const [reportFile, setReportFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [extraFiles, setExtraFiles] = useState([]);
  const [extraPreviews, setExtraPreviews] = useState([]);
  const [vlmTags, setVlmTags] = useState(null);
  const [tagging, setTagging] = useState(false);
  const latestFile = useRef(null);
  // Consent is an explicit opt-in: starts unticked and must be ticked before submitting.
  const [consentAccepted, setConsentAccepted] = useState(false);

  useEffect(() => {
    setReportType(initialType);
  }, [initialType]);

  const categoryChosen = useRef(false); // the AI's guess must not replace the person's own choice
  const categories = ["Electronics", "Bottles", "ID Cards", "Bags", "Books", "Accessories", "Others"];

  const handleChange = (e) => {
    const { name, value } = e.target;
    if (name === "category") categoryChosen.current = true;
    setFormData((prev) => ({ ...prev, [name]: value }));
  };

  const handleFileChange = async (e) => {
    const file = e.target.files?.[0] || null;
    latestFile.current = file;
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
        setTagging(false);
      }
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    const sent = await onSubmit(
      { ...formData, vlm_tags: vlmTags ? JSON.stringify(vlmTags) : "", extraFiles },
      reportFile,
      reportType
    );
    if (!sent) return;
    setFormData({
      description: "",
      location: defaultLocation,
      contact: defaultContact,
      category: "",
      hidden_detail: "",
      time_window: "",
      kept_at: "",
    });
    setReportFile(null);
    setPreviewUrl(null);
    setExtraFiles([]);
    setExtraPreviews([]);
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
          <Form onSubmit={handleSubmit} className="space-y-5">
            {/* 2-Column Top Grid: Photo Upload Left + Description/Hidden Detail Right */}
            <div className="grid gap-5" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))" }}>
              <div>
                <label style={{ display: "block", fontSize: "0.8rem", fontWeight: 700, color: "var(--text-primary)", marginBottom: 8 }}>
                  Item Photos {reportType === "found" ? "*" : "(Optional)"}
                </label>
                <label style={{ display: "block", cursor: "pointer" }}>
                  <div className="upload-zone" style={{ padding: "var(--space-6) var(--space-4)", minHeight: 190, display: "flex", flexDirection: "column", justifyContent: "center", alignItems: "center", borderRadius: "var(--radius-lg)" }}>
                    <input type="file" name="photo" accept="image/*" onChange={handleFileChange} required={reportType === "found"} style={{ display: "none" }} />
                    {tagging ? (
                      <>
                        <div className="upload-zone-icon" style={{ marginBottom: 8 }}>
                          <i className="fas fa-wand-magic-sparkles fa-spin"></i>
                        </div>
                        <p style={{ color: "var(--primary)", fontSize: "0.82rem", fontWeight: 700 }}>Applying privacy blur &amp; AI auto-tagging...</p>
                      </>
                    ) : reportFile && previewUrl ? (
                      <div className="flex flex-col items-center gap-2">
                        <img
                          src={previewUrl}
                          alt="Uploaded preview"
                          style={{ width: 120, height: 120, objectFit: "cover", borderRadius: 12, border: "1px solid var(--border)", boxShadow: "0 2px 8px rgba(15,23,42,0.08)" }}
                        />
                        <p style={{ color: "var(--primary)", fontSize: "0.78rem", fontWeight: 700, margin: 0 }}>{reportFile.name}</p>
                        <span className="btn-secondary pick-btn">Change File</span>
                      </div>
                    ) : (
                      <>
                        <div className="upload-zone-icon" style={{ marginBottom: 8 }}>
                          <i className="fas fa-image"></i>
                        </div>
                        <p style={{ color: "var(--text-primary)", fontSize: "0.85rem", fontWeight: 700, margin: 0 }}>Upload photo(s) of the item</p>
                        <p style={{ fontSize: "0.7rem", color: "var(--text-muted)", margin: "4px 0 10px", textAlign: "center" }}>
                          Faces &amp; ID numbers are automatically blurred
                        </p>
                        <span className="btn-secondary pick-btn">Choose Files</span>
                      </>
                    )}
                  </div>
                </label>
                <FieldNote name="photo">Add a photo of the item</FieldNote>

                {reportType === "found" && (
                  <div style={{ marginTop: 10 }}>
                    <label style={{ display: "block", fontSize: "0.72rem", color: "var(--text-muted)", marginBottom: 4 }}>
                      Extra Angles (Optional, up to 2):
                    </label>
                    <label style={{ display: "block", cursor: "pointer" }}>
                      <div className="upload-zone" style={{ padding: "8px 12px", borderRadius: 10, display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                        <input
                          type="file"
                          accept="image/*"
                          multiple
                          onChange={(e) => {
                            const files = Array.from(e.target.files || []).slice(0, 2);
                            setExtraFiles(files);
                            setExtraPreviews(files.map((f) => URL.createObjectURL(f)));
                          }}
                          style={{ display: "none" }}
                        />
                        <div className="flex items-center gap-2" style={{ minWidth: 0 }}>
                          {extraPreviews.map((url, idx) => (
                            <img key={idx} src={url} alt="" style={{ width: 28, height: 28, borderRadius: 6, objectFit: "cover", border: "1px solid var(--border)" }} />
                          ))}
                          <span style={{ fontSize: "0.76rem", color: extraFiles.length ? "#047857" : "var(--text-secondary)", fontWeight: 600 }}>
                            {extraFiles.length ? `${extraFiles.length} extra photo(s) selected` : "Add extra angle photos"}
                          </span>
                        </div>
                        <span className="btn-secondary pick-btn">Choose Files</span>
                      </div>
                    </label>
                  </div>
                )}

                {vlmTags && (
                  <div style={{ marginTop: 10, padding: "8px 12px", borderRadius: 8, background: "var(--info-subtle)", border: "1px solid #ccfbf1", fontSize: "0.74rem", color: "#1e40af" }}>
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
                <input
                  type="text"
                  name="location"
                  value={formData.location}
                  onChange={handleChange}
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
                <select name="category" value={formData.category} onChange={handleChange} style={{ height: 44 }} required>
                  <option value="">Select Category</option>
                  {categories.map((c) => <option key={c} value={c}>{c}</option>)}
                </select>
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
                    I consent to storing this report for campus lost-and-found recovery (30-day retention). Faces and visible ID numbers are blurred automatically.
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
                  <button type="button" onClick={onCancel} className="btn-secondary" style={{ height: 44, whiteSpace: "nowrap", padding: "0 14px" }}>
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
