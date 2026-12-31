import { useState } from "react";

export default function SearchBar({ onImageSearch, onTextSearch, onHybridSearch, loading }) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [searchText, setSearchText] = useState("");
  const [location, setLocation] = useState("");
  const [category, setCategory] = useState("");
  const [showMissing, setShowMissing] = useState(false);

  const handleFileChange = (e) => {
    const file = e.target.files?.[0] || null;
    setSelectedFile(file);
    if (file) {
      setPreviewUrl(URL.createObjectURL(file));
    } else {
      setPreviewUrl(null);
    }
  };

  const handleClearFile = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setSelectedFile(null);
    setPreviewUrl(null);
  };

  const handleRunSearch = (e) => {
    if (e) e.preventDefault();
    const trimmedText = searchText.trim();
    if (!selectedFile && !trimmedText) {
      setShowMissing(true);
      return;
    }
    if (onHybridSearch) {
      onHybridSearch({
        file: selectedFile,
        text_query: trimmedText,
        location,
        category,
      });
      return;
    }
    if (selectedFile && onImageSearch) {
      onImageSearch(selectedFile);
    } else if (trimmedText && onTextSearch) {
      onTextSearch(trimmedText);
    }
  };

  const missing = showMissing && !selectedFile && !searchText.trim();

  return (
    <div className="animate-slide-up">
      <div className="mb-5">
        <h2 className="page-title">
          AI Search
        </h2>
        <p style={{ color: "var(--text-muted)", fontSize: "0.85rem", marginTop: 4 }}>
          Add a photo, a description, or both, and AI will look for matching items.
        </p>
      </div>

      <div className="card" style={{ borderRadius: "var(--radius-xl)" }}>
        <div className="card-body mobile-compact-card-body" style={{ padding: "var(--space-6)" }}>
          <form onSubmit={handleRunSearch} className="space-y-4">
            {/* Unified Image + Description Area */}
            <div className="grid gap-4" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))" }}>
              <label style={{ display: "block", cursor: "pointer" }}>
                <div className="upload-zone" style={{ padding: "var(--space-6) var(--space-4)", height: "100%", minHeight: 170, display: "flex", flexDirection: "column", justifyContent: "center", alignItems: "center", borderRadius: "var(--radius-lg)" }}>
                  <input type="file" accept="image/*" onChange={handleFileChange} style={{ display: "none" }} />
                  {previewUrl ? (
                    <div className="flex items-center gap-4">
                      <img src={previewUrl} alt="Query preview" style={{ width: 64, height: 64, objectFit: "cover", borderRadius: 10, border: "1px solid var(--border)" }} />
                      <div style={{ textAlign: "left" }}>
                        <p style={{ color: "var(--primary)", fontSize: "0.85rem", fontWeight: 700, margin: 0 }}>{selectedFile?.name}</p>
                        <div className="flex items-center gap-2" style={{ marginTop: 6 }}>
                          <span className="btn-secondary" style={{ display: "inline-block", padding: "4px 10px", fontSize: "0.72rem", borderRadius: 6 }}>Change File</span>
                          <button type="button" onClick={handleClearFile} className="btn-secondary" style={{ padding: "4px 10px", fontSize: "0.72rem", borderRadius: 6, color: "var(--danger)" }}>Remove</button>
                        </div>
                      </div>
                    </div>
                  ) : (
                    <>
                      <div className="upload-zone-icon" style={{ marginBottom: 8 }}>
                        <i className="fas fa-cloud-arrow-up"></i>
                      </div>
                      <p style={{ color: "var(--text-primary)", fontSize: "0.85rem", fontWeight: 700, margin: 0 }}>
                        Upload a photo
                      </p>
                      <p style={{ fontSize: "0.7rem", color: "var(--text-muted)", margin: "4px 0 10px" }}>
                        Faces &amp; ID numbers are automatically blurred
                      </p>
                      <span className="btn-secondary" style={{ padding: "6px 14px", fontSize: "0.75rem", borderRadius: 8 }}>Choose File</span>
                    </>
                  )}
                </div>
              </label>

              <div style={{ display: "flex", flexDirection: "column" }}>
                <label htmlFor="ai-search-text" style={{ display: "block", fontSize: "0.8rem", fontWeight: 700, color: "var(--text-primary)", marginBottom: 8 }}>
                  Describe your item
                </label>
                <textarea
                  id="ai-search-text"
                  aria-invalid={missing}
                  aria-describedby={missing ? "ai-search-missing" : undefined}
                  placeholder="E.g., black wallet, blue water bottle, silver MacBook charger..."
                  value={searchText}
                  onChange={(e) => setSearchText(e.target.value)}
                  style={{ flex: 1, minHeight: 140, resize: "vertical" }}
                />
              </div>
            </div>

            {missing && (
              <p id="ai-search-missing" role="alert" style={{ margin: "12px 0 0", fontSize: "0.82rem", fontWeight: 600, color: "#b91c1c" }}>
                Add a photo or describe your item to search.
              </p>
            )}

            {/* Bottom Filter + CTA Row */}
            <div style={{ display: "flex", flexWrap: "wrap", alignItems: "flex-end", gap: 12 }}>
              <div style={{ flex: "1 1 160px", minWidth: 0 }}>
                <label className="mobile-field-label">Location</label>
                <input
                  type="text"
                  placeholder="All Locations (e.g., Library, LHC)"
                  value={location}
                  onChange={(e) => setLocation(e.target.value)}
                  style={{ height: 46 }}
                />
              </div>
              <div style={{ flex: "1 1 160px", minWidth: 0 }}>
                <label className="mobile-field-label">Category</label>
                <select value={category} onChange={(e) => setCategory(e.target.value)} style={{ height: 46 }}>
                  <option value="">All Categories</option>
                  <option value="Electronics">Electronics</option>
                  <option value="Bottles">Bottles</option>
                  <option value="ID Cards">ID Cards</option>
                  <option value="Bags">Bags</option>
                  <option value="Books">Books</option>
                  <option value="Accessories">Accessories</option>
                  <option value="Others">Others</option>
                </select>
              </div>
              <button type="submit" disabled={loading} className="btn-primary" style={{ flex: "1 1 160px", height: 46, minHeight: 0 }}>
                {loading ? (
                  <>
                    <i className="fas fa-circle-notch fa-spin"></i>
                    <span>Searching...</span>
                  </>
                ) : (
                  <>
                    <i className="fas fa-search"></i>
                    <span>Find Matches</span>
                  </>
                )}
              </button>
            </div>
          </form>
        </div>
      </div>
    </div>
  );
}
