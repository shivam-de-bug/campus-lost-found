import { useState } from "react";
import PageBanner from "./PageBanner";
import {
  BackpackIcon, BottleIcon, HeadphonesIcon, IdCardIcon, ImageIcon, InfoIcon, LaptopIcon, SearchIcon, SparklesIcon, WatchIcon,
} from "./Icons";

const IDEAS = [
  ["Backpack", BackpackIcon], ["Headphones", HeadphonesIcon], ["Watch", WatchIcon],
  ["Water bottle", BottleIcon], ["ID card", IdCardIcon], ["Laptop", LaptopIcon],
];
const CATEGORIES = ["Electronics", "Bottles", "ID Cards", "Bags", "Books", "Accessories", "Others"];

// AI Search: the search card, then "children" (the results), then ideas and how it works.
export default function SearchBar({ onSearch, loading, children }) {
  const [mode, setMode] = useState("text"); // text | image
  const [photo, setPhoto] = useState(null);
  const [preview, setPreview] = useState(null);
  const [text, setText] = useState("");
  const [location, setLocation] = useState("");
  const [category, setCategory] = useState("");
  const [showMissing, setShowMissing] = useState(false);

  const pickPhoto = (file) => {
    if (!file) return; // the picker was closed without choosing: keep the current photo
    if (preview) URL.revokeObjectURL(preview);
    setPhoto(file);
    setPreview(URL.createObjectURL(file));
  };

  const imageMode = mode === "image";
  const ready = imageMode ? Boolean(photo) : Boolean(text.trim());
  const missing = showMissing && !ready;

  const search = (words = text) =>
    onSearch({ file: imageMode ? photo : null, text_query: words.trim(), location: location.trim(), category });

  const submit = (e) => {
    e.preventDefault();
    if (ready) search();
    else setShowMissing(true);
  };

  const switchTo = (next) => { setMode(next); setShowMissing(false); };

  return (
    <div className="animate-slide-up">
      <PageBanner scene="search" title="AI Search" />

      <form onSubmit={submit} className="card ai-search">
        <div className="mode-switch">
          <button type="button" aria-pressed={!imageMode} onClick={() => switchTo("text")}><SearchIcon />Text Search</button>
          <button type="button" aria-pressed={imageMode} onClick={() => switchTo("image")}><ImageIcon />Image Search</button>
        </div>

        {imageMode && (
          <label className="photo-pick">
            <input type="file" accept="image/*" onChange={(e) => pickPhoto(e.target.files?.[0])} />
            {preview ? <img src={preview} alt="The photo to search with" /> : <ImageIcon size={26} />}
            <strong>{preview ? "Change photo" : "Choose a photo"}</strong>
            <span>Faces and ID numbers are blurred automatically</span>
          </label>
        )}

        <div className="search-field">
          <SearchIcon />
          <input
            type="text"
            aria-label={imageMode ? "Add details (optional)" : "Describe the item"}
            aria-invalid={missing && !imageMode}
            placeholder={imageMode ? "Add details (optional)" : 'Describe the item (e.g., "black laptop")'}
            value={text}
            onChange={(e) => setText(e.target.value)}
          />
        </div>

        <details className="search-more">
          <summary>Narrow by place or category</summary>
          <div>
            <input type="text" aria-label="Place" placeholder="Place, e.g. Library" value={location} onChange={(e) => setLocation(e.target.value)} />
            <select aria-label="Category" value={category} onChange={(e) => setCategory(e.target.value)}>
              <option value="">All categories</option>
              {CATEGORIES.map((c) => <option key={c}>{c}</option>)}
            </select>
          </div>
        </details>

        {missing && <p role="alert">{imageMode ? "Choose a photo to search with." : "Describe your item to search."}</p>}

        <button type="submit" disabled={loading} className="btn-primary ai-search-go">
          {loading ? <i className="fas fa-circle-notch fa-spin"></i> : <SparklesIcon size={20} />}
          {loading ? "Searching..." : "Search with AI"}
        </button>
      </form>

      {children}

      <div className="section-line"><h3>Try searching for</h3></div>
      <div className="idea-row">
        {IDEAS.map(([label, Icon]) => (
          <button
            key={label}
            type="button"
            disabled={loading}
            onClick={() => {
              switchTo("text");
              setText(label);
              onSearch({ file: null, text_query: label, location: location.trim(), category });
            }}
          >
            <Icon />{label}
          </button>
        ))}
      </div>

      <details className="card how-card">
        <summary>
          <span className="round-icon"><SparklesIcon /></span>
          <span>
            <strong>How it works</strong>
            Our AI matches your search with items handed in on campus, using images and descriptions.
          </span>
          <InfoIcon size={20} />
        </summary>
        <p>For better matches, name the colour, the brand and any marks. A clear photo of the same item, or one just like it, works too.</p>
      </details>
    </div>
  );
}
