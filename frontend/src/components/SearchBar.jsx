import { useState } from "react";

export default function SearchBar({ onImageSearch, onTextSearch, onHybridSearch, loading }) {
  const [searchMode, setSearchMode] = useState("hybrid");
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [searchText, setSearchText] = useState("");
  const [location, setLocation] = useState("");
  const [category, setCategory] = useState("");

  const handleFileChange = (e) => {
    const file = e.target.files?.[0] || null;
    setSelectedFile(file);
    if (file) {
      setPreviewUrl(URL.createObjectURL(file));
    } else {
      setPreviewUrl(null);
    }
  };

  const handleRunSearch = (e) => {
    if (e) e.preventDefault();
    if (onHybridSearch) {
      onHybridSearch({
        file: searchMode === "text" ? null : selectedFile,
        text_query: searchMode === "image" ? "" : searchText,
        location,
        category,
      });
      return;
    }
    if (searchMode === "image" && selectedFile && onImageSearch) {
      onImageSearch(selectedFile);
    } else if (searchText.trim() && onTextSearch) {
      onTextSearch(searchText);
    }
  };

  const canSearch =
    searchMode === "image"
      ? Boolean(selectedFile)
      : searchMode === "text"
      ? Boolean(searchText.trim())
      : Boolean(selectedFile || searchText.trim());

  return (
    <div className="animate-slide-up">
      <div className="mb-5">
        <h2 style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "1.6rem", margin: 0, display: "flex", alignItems: "center", gap: 10 }}>
          <i className="fas fa-wand-magic-sparkles" style={{ color: "var(--primary)" }}></i>
          AI Search
        </h2>
        <p style={{ color: "var(--text-muted)", fontSize: "0.85rem", marginTop: 4 }}>
          Find potential matches using an image, description, or both. Powered by vision-language AI.
        </p>
      </div>

      <div className="card" style={{ borderRadius: "var(--radius-xl)" }}>
        <div className="card-body mobile-compact-card-body" style={{ padding: "var(--space-6)" }}>
          {/* Full-width 3-tab switcher */}
          <div className="tab-switcher mb-5" style={{ width: "100%", maxWidth: "100%" }}>
            <button type="button" onClick={() => setSearchMode("hybrid")} className={searchMode === "hybrid" ? "active" : ""}>
              <i className="fas fa-layer-group mr-1"></i> Combined
            </button>
            <button type="button" onClick={() => setSearchMode("image")} className={searchMode === "image" ? "active" : ""}>
              <i className="fas fa-image mr-1"></i> Photo Only
            </button>
            <button type="button" onClick={() => setSearchMode("text")} className={searchMode === "text" ? "active" : ""}>
              <i className="fas fa-align-left mr-1"></i> Description Only
            </button>
          </div>

          <form onSubmit={handleRunSearch} className="space-y-4">
            {/* 2-Column Combined / Single Mode Area */}
            <div className="grid gap-4" style={{ gridTemplateColumns: searchMode === "hybrid" ? "repeat(auto-fit, minmax(260px, 1fr))" : "1fr" }}>
              {(searchMode === "hybrid" || searchMode === "image") && (
                <label style={{ display: "block", cursor: "pointer" }}>
                  <div className="upload-zone" style={{ padding: "var(--space-6) var(--space-4)", height: "100%", minHeight: 170, display: "flex", flexDirection: "column", justifyContent: "center", alignItems: "center", borderRadius: "var(--radius-lg)" }}>
                    <input type="file" accept="image/*" onChange={handleFileChange} style={{ display: "none" }} />
                    {previewUrl ? (
                      <div className="flex items-center gap-4">
                        <img src={previewUrl} alt="Query preview" style={{ width: 64, height: 64, objectFit: "cover", borderRadius: 10, border: "1px solid var(--border)" }} />
                        <div style={{ textAlign: "left" }}>
                          <p style={{ color: "var(--primary)", fontSize: "0.85rem", fontWeight: 700, margin: 0 }}>{selectedFile?.name}</p>
                          <span className="btn-secondary" style={{ display: "inline-block", marginTop: 6, padding: "4px 10px", fontSize: "0.72rem", borderRadius: 6 }}>Change File</span>
                        </div>
                      </div>
                    ) : (
                      <>
                        <div className="upload-zone-icon" style={{ marginBottom: 8 }}>
                          <i className="fas fa-cloud-arrow-up"></i>
                        </div>
                        <p style={{ color: "var(--text-primary)", fontSize: "0.85rem", fontWeight: 700, margin: 0 }}>
                          Upload an image {searchMode === "hybrid" ? "(optional)" : ""}
                        </p>
                        <p style={{ fontSize: "0.7rem", color: "var(--text-muted)", margin: "4px 0 10px" }}>
                          Faces &amp; ID numbers are automatically blurred
                        </p>
                        <span className="btn-secondary" style={{ padding: "6px 14px", fontSize: "0.75rem", borderRadius: 8 }}>Choose File</span>
                      </>
                    )}
                  </div>
                </label>
              )}

              {(searchMode === "hybrid" || searchMode === "text") && (
                <div style={{ display: "flex", flexDirection: "column" }}>
                  <label style={{ display: "block", fontSize: "0.8rem", fontWeight: 700, color: "var(--text-primary)", marginBottom: 8 }}>
                    Describe your item
                  </label>
                  <textarea
                    placeholder="E.g., black wallet, blue water bottle, silver MacBook charger..."
                    value={searchText}
                    onChange={(e) => setSearchText(e.target.value)}
                    style={{ flex: 1, minHeight: 140, resize: "vertical" }}
                  />
                </div>
              )}
            </div>

            {/* Bottom Filter + CTA Row */}
            <div className="grid gap-3 items-end" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))" }}>
              <div>
                <label className="mobile-field-label">Location</label>
                <input
                  type="text"
                  placeholder="All Locations (e.g., Library, LHC)"
                  value={location}
                  onChange={(e) => setLocation(e.target.value)}
                />
              </div>
              <div>
                <label className="mobile-field-label">Category</label>
                <select value={category} onChange={(e) => setCategory(e.target.value)}>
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
              <button type="submit" disabled={!canSearch || loading} className="btn-primary btn-full" style={{ height: 42 }}>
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
