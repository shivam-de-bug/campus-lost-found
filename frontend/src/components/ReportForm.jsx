import { useState } from "react";
import API from "../api/apiClient";

export default function ReportForm({ onSubmit, loading, onCancel }) {
  const [reportType, setReportType] = useState("found");
  const [formData, setFormData] = useState({
    description: "",
    location: "",
    contact: "",
    category: "",
    hidden_detail: "",
    time_window: "",
  });
  const [reportFile, setReportFile] = useState(null);
  const [extraFiles, setExtraFiles] = useState([]);
  const [vlmTags, setVlmTags] = useState(null);
  const [tagging, setTagging] = useState(false);
  const [consentAccepted, setConsentAccepted] = useState(true);

  const categories = [
    { name: "Electronics", icon: "fa-laptop" },
    { name: "Bottles", icon: "fa-bottle-water" },
    { name: "ID Cards", icon: "fa-id-card" },
    { name: "Bags", icon: "fa-bag-shopping" },
    { name: "Books", icon: "fa-book" },
    { name: "Accessories", icon: "fa-glasses" },
    { name: "Others", icon: "fa-ellipsis" },
  ];

  const handleChange = (e) => {
    const { name, value } = e.target;
    setFormData((prev) => ({ ...prev, [name]: value }));
  };

  const handleFileChange = async (e) => {
    const file = e.target.files?.[0] || null;
    setReportFile(file);
    setVlmTags(null);
    if (file && reportType === "found") {
      setTagging(true);
      try {
        const res = await API.autoTagImage(file, formData.category);
        if (res?.tags) {
          setVlmTags(res.tags);
          setFormData((prev) => ({
            ...prev,
            description: prev.description || res.tags.summary || "",
            category: prev.category || res.tags.suggested_category || "",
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
    if (!consentAccepted) return;
    await onSubmit(
      { ...formData, vlm_tags: vlmTags ? JSON.stringify(vlmTags) : "", extraFiles },
      reportFile,
      reportType
    );
    setFormData({ description: "", location: "", contact: "", category: "", hidden_detail: "", time_window: "" });
    setReportFile(null);
    setExtraFiles([]);
    setVlmTags(null);
  };

  return (
    <div className="card animate-slide-up" style={{ borderRadius: "var(--radius-2xl)" }}>
      <div className="card-body" style={{ padding: "var(--space-6)" }}>
        <div className="flex justify-between items-center mb-5">
          <div className="flex gap-2">
            <button
              type="button"
              onClick={() => setReportType("found")}
              className={reportType === "found" ? "btn-primary" : "btn-secondary"}
              style={{ padding: "8px 16px", borderRadius: "var(--radius-full)", fontSize: "0.85rem", fontWeight: 600 }}
            >
              Found an Item
            </button>
            <button
              type="button"
              onClick={() => setReportType("lost")}
              className={reportType === "lost" ? "btn-primary" : "btn-secondary"}
              style={{ padding: "8px 16px", borderRadius: "var(--radius-full)", fontSize: "0.85rem", fontWeight: 600 }}
            >
              Lost an Item
            </button>
          </div>
          {onCancel && (
            <button type="button" onClick={onCancel} className="btn-icon" style={{ width: 32, height: 32 }}>
              <i className="fas fa-times" style={{ fontSize: "0.75rem" }}></i>
            </button>
          )}
        </div>

        <form onSubmit={handleSubmit} className="space-y-5">
          {/* Image Upload Zone */}
          <div>
            <label style={{ display: "block", fontSize: "0.7rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.05em", color: "var(--text-muted)", marginBottom: 8 }}>
              Upload Item Photo {reportType === "found" && <span style={{ color: "var(--danger)" }}>*</span>}
            </label>
            <label style={{ display: "block", cursor: "pointer" }}>
              <div className="upload-zone" style={{ padding: "var(--space-6) var(--space-4)" }}>
                <input
                  type="file"
                  accept="image/*"
                  onChange={handleFileChange}
                  required={reportType === "found"}
                  style={{ display: "none" }}
                />
                <div className="upload-zone-icon">
                  <i className={tagging ? "fas fa-wand-magic-sparkles fa-spin" : "fas fa-camera"}></i>
                </div>
                {tagging ? (
                  <p style={{ color: "var(--primary-light)", fontSize: "0.8rem", fontWeight: 700 }}>
                    Applying privacy blur & AI auto-tagging...
                  </p>
                ) : reportFile ? (
                  <p style={{ color: "var(--primary-light)", fontSize: "0.8rem", fontWeight: 700 }}>{reportFile.name}</p>
                ) : (
                  <>
                    <p style={{ color: "var(--text-primary)", fontSize: "0.8rem", fontWeight: 700 }}>Choose an image of the item</p>
                    <p style={{ fontSize: "0.65rem", color: "var(--text-muted)", marginTop: 4 }}>
                      Faces & ID numbers are blurred automatically before storage or AI tagging
                    </p>
                  </>
                )}
              </div>
            </label>

            {vlmTags && (
              <div style={{ marginTop: 10, padding: "10px 12px", borderRadius: 10, background: "rgba(59,130,246,0.08)", border: "1px solid rgba(59,130,246,0.25)", fontSize: "0.75rem" }}>
                <strong>AI Auto-Tags ({vlmTags.source}):</strong>{" "}
                Brand: {vlmTags.brand} · Color: {vlmTags.color} · Condition: {vlmTags.condition}
                {vlmTags.visible_text && vlmTags.visible_text !== "None" ? ` · Text: ${vlmTags.visible_text}` : ""}
              </div>
            )}
          </div>

          {reportType === "found" && (
            <div>
              <label style={{ display: "block", fontSize: "0.7rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.05em", color: "var(--text-muted)", marginBottom: 6 }}>
                Additional Angles (Optional, up to 2 extra photos)
              </label>
              <input
                type="file"
                accept="image/*"
                multiple
                onChange={(e) => setExtraFiles(Array.from(e.target.files || []).slice(0, 2))}
              />
            </div>
          )}

          {/* Description */}
          <div>
            <label style={{ display: "block", fontSize: "0.7rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.05em", color: "var(--text-muted)", marginBottom: 8 }}>
              Item Description
            </label>
            <div className="input-icon-wrapper">
              <span className="input-icon" style={{ top: "var(--space-3)", transform: "none" }}><i className="fas fa-pen"></i></span>
              <textarea
                name="description"
                value={formData.description}
                onChange={handleChange}
                placeholder="Describe the item's key features (e.g., color, brand, distinct marks)..."
                rows="3"
                style={{ paddingLeft: "2.5rem" }}
              />
            </div>
          </div>

          {/* Hidden Intake Detail (Found Only - for Agentic Claim Verification) */}
          {reportType === "found" && (
            <div>
              <label style={{ display: "block", fontSize: "0.7rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.05em", color: "var(--text-muted)", marginBottom: 6 }}>
                Private Verification Detail (Never shown publicly)
              </label>
              <input
                type="text"
                name="hidden_detail"
                value={formData.hidden_detail}
                onChange={handleChange}
                placeholder="E.g., lockscreen wallpaper, sticker inside lid, scratch on bottom..."
              />
            </div>
          )}

          {/* Category */}
          <div>
            <label style={{ display: "block", fontSize: "0.7rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.05em", color: "var(--text-muted)", marginBottom: 8 }}>
              Category <span style={{ color: "var(--danger)" }}>*</span>
            </label>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(90px, 1fr))", gap: "var(--space-2)" }}>
              {categories.map((cat) => (
                <button
                  key={cat.name}
                  type="button"
                  onClick={() => setFormData((prev) => ({ ...prev, category: cat.name }))}
                  className={formData.category === cat.name ? "role-card active" : "role-card"}
                  style={{ padding: "var(--space-3) var(--space-2)" }}
                >
                  <i className={`fas ${cat.icon}`} style={{ fontSize: "0.9rem", marginBottom: 4 }}></i>
                  <span style={{ fontSize: "0.65rem" }}>{cat.name}</span>
                </button>
              ))}
            </div>
            <input type="hidden" name="category" value={formData.category} required />
          </div>

          {/* Location */}
          <div>
            <label style={{ display: "block", fontSize: "0.7rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.05em", color: "var(--text-muted)", marginBottom: 8 }}>
              {reportType === "found" ? "Location Found" : "Location Lost (Approximate)"} <span style={{ color: "var(--danger)" }}>*</span>
            </label>
            <div className="input-icon-wrapper">
              <span className="input-icon"><i className="fas fa-map-marker-alt"></i></span>
              <input
                type="text"
                name="location"
                value={formData.location}
                onChange={handleChange}
                placeholder="E.g., Library 2nd floor, LHC C01..."
                required
              />
            </div>
          </div>

          {reportType === "lost" && (
            <div>
              <label style={{ display: "block", fontSize: "0.7rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.05em", color: "var(--text-muted)", marginBottom: 6 }}>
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

          {/* Contact */}
          <div>
            <label style={{ display: "block", fontSize: "0.7rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.05em", color: "var(--text-muted)", marginBottom: 8 }}>
              Contact Details <span style={{ color: "var(--danger)" }}>*</span>
            </label>
            <div className="input-icon-wrapper">
              <span className="input-icon"><i className="fas fa-envelope"></i></span>
              <input
                type="text"
                name="contact"
                value={formData.contact}
                onChange={handleChange}
                placeholder="E.g., phone number or @iiitd.ac.in email..."
                required
              />
            </div>
          </div>

          {/* Privacy Consent Notice (DPDP Act) */}
          <label className="flex items-start gap-2" style={{ fontSize: "0.75rem", color: "var(--text-muted)", cursor: "pointer" }}>
            <input
              type="checkbox"
              checked={consentAccepted}
              onChange={(e) => setConsentAccepted(e.target.checked)}
              required
              style={{ width: "auto", marginTop: 2 }}
            />
            <span>
              I consent to storing this report for campus lost-and-found recovery (30-day retention). Faces and visible ID numbers are blurred automatically before storage or AI processing.
            </span>
          </label>

          {/* Action Buttons */}
          <div className="flex gap-4" style={{ paddingTop: "var(--space-2)" }}>
            <button
              type="submit"
              disabled={loading || !consentAccepted}
              className="btn-success flex-1 btn-lg"
            >
              {loading ? (
                <>
                  <i className="fas fa-circle-notch fa-spin"></i>
                  <span>Submitting report...</span>
                </>
              ) : (
                <>
                  <i className="fas fa-circle-check"></i>
                  <span>Submit Report</span>
                </>
              )}
            </button>
            {onCancel && (
              <button type="button" onClick={onCancel} className="btn-secondary flex-1 btn-lg">
                Cancel
              </button>
            )}
          </div>
        </form>
      </div>
    </div>
  );
}
