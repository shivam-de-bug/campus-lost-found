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
        file: selectedFile,
        text_query: searchText,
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

  const canSearch = Boolean(selectedFile || searchText.trim());

  return (
    <div className="card animate-slide-up" style={{ borderRadius: "var(--radius-2xl)" }}>
      <div className="card-body" style={{ padding: "var(--space-6)" }}>
        <div className="flex justify-between items-start flex-wrap gap-3 mb-5">
          <div>
            <h3 style={{ fontFamily: "'Space Grotesk', sans-serif", fontSize: "1.2rem", margin: 0 }}>
              <i className="fas fa-wand-magic-sparkles mr-2 text-violet"></i>
              Hybrid AI Search & VLM Re-Ranker
            </h3>
            <p style={{ color: "var(--text-muted)", fontSize: "0.78rem", marginTop: 4 }}>
              Combines SigLIP2 visual + text embeddings, color histograms, location/time proximity, and Gemini VLM re-ranking
            </p>
          </div>
          <span className="badge badge-info">Semester 3 Engine</span>
        </div>

        {/* Mode Quick Pills */}
        <div className="tab-switcher mb-5" style={{ maxWidth: 420 }}>
          <button type="button" onClick={() => setSearchMode("hybrid")} className={searchMode === "hybrid" ? "active" : ""}>
            <i className="fas fa-layer-group mr-1"></i> Combined
          </button>
          <button type="button" onClick={() => setSearchMode("image")} className={searchMode === "image" ? "active" : ""}>
            <i className="fas fa-image mr-1"></i> Photo
          </button>
          <button type="button" onClick={() => setSearchMode("text")} className={searchMode === "text" ? "active" : ""}>
            <i className="fas fa-keyboard mr-1"></i> Description
          </button>
        </div>

        <form onSubmit={handleRunSearch} className="space-y-4">
          {(searchMode === "hybrid" || searchMode === "text") && (
            <div>
              <label style={{ display: "block", fontSize: "0.7rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.05em", color: "var(--text-muted)", marginBottom: 6 }}>
                Item Description
              </label>
              <div className="input-icon-wrapper">
                <span className="input-icon"><i className="fas fa-keyboard"></i></span>
                <input
                  type="text"
                  placeholder="E.g., black leather wallet with IIITD ID card, blue Milton bottle..."
                  value={searchText}
                  onChange={(e) => setSearchText(e.target.value)}
                />
              </div>
            </div>
          )}

          {(searchMode === "hybrid" || searchMode === "image") && (
            <div>
              <label style={{ display: "block", fontSize: "0.7rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.05em", color: "var(--text-muted)", marginBottom: 6 }}>
                Reference Photo {searchMode === "hybrid" && "(Optional)"}
              </label>
              <label style={{ display: "block", cursor: "pointer" }}>
                <div className="upload-zone" style={{ padding: "var(--space-5) var(--space-4)" }}>
                  <input type="file" accept="image/*" onChange={handleFileChange} style={{ display: "none" }} />
                  {previewUrl ? (
                    <div className="flex items-center justify-center gap-4">
                      <img src={previewUrl} alt="Query preview" style={{ width: 56, height: 56, objectFit: "cover", borderRadius: 10 }} />
                      <div style={{ textAlign: "left" }}>
                        <p style={{ color: "var(--primary-light)", fontSize: "0.85rem", fontWeight: 700, margin: 0 }}>{selectedFile?.name}</p>
                        <p style={{ fontSize: "0.7rem", color: "var(--text-muted)", margin: "2px 0 0" }}>Click to change photo</p>
                      </div>
                    </div>
                  ) : (
                    <>
                      <div className="upload-zone-icon"><i className="fas fa-cloud-arrow-up"></i></div>
                      <p style={{ color: "var(--text-primary)", fontSize: "0.82rem", fontWeight: 700, margin: 0 }}>
                        Choose a photo of your item
                      </p>
                      <p style={{ fontSize: "0.68rem", color: "var(--text-muted)", marginTop: 4 }}>
                        Faces & ID numbers are blurred automatically before search
                      </p>
                    </>
                  )}
                </div>
              </label>
            </div>
          )}

          {/* Optional Hybrid Context Filters */}
          <div className="grid gap-3" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))" }}>
            <div>
              <label style={{ display: "block", fontSize: "0.68rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.05em", color: "var(--text-muted)", marginBottom: 6 }}>
                Approximate Location (Optional)
              </label>
              <input
                type="text"
                placeholder="E.g., Library, LHC, Hostel"
                value={location}
                onChange={(e) => setLocation(e.target.value)}
              />
            </div>
            <div>
              <label style={{ display: "block", fontSize: "0.68rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.05em", color: "var(--text-muted)", marginBottom: 6 }}>
                Category (Optional)
              </label>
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
          </div>

          <button type="submit" disabled={!canSearch || loading} className="btn-primary btn-full btn-lg">
            {loading ? (
              <>
                <i className="fas fa-circle-notch fa-spin"></i>
                <span>Running Hybrid Retrieval & VLM Re-Ranker...</span>
              </>
            ) : (
              <>
                <i className="fas fa-search"></i>
                <span>Find Matches</span>
              </>
            )}
          </button>
        </form>
      </div>
    </div>
  );
}
