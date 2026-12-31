import { useState } from "react";
import PageBanner from "./PageBanner";
import {
  BackpackIcon, BottleIcon, HeadphonesIcon, IdCardIcon, ImageIcon, LaptopIcon, SearchIcon, SparklesIcon, WatchIcon,
} from "./Icons";

const IDEAS = [
  ["Backpack", BackpackIcon], ["Headphones", HeadphonesIcon], ["Watch", WatchIcon],
  ["Water bottle", BottleIcon], ["ID card", IdCardIcon], ["Laptop", LaptopIcon],
];
const CATEGORIES = ["Electronics", "Bottles", "ID Cards", "Bags", "Books", "Accessories", "Others"];

// AI Search: one form for a photo, words or both; the server matches on whatever is given.
// Then "children" (the results, on the right on laptops), then ideas.
export default function SearchBar({ onSearch, loading, children }) {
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

  const removePhoto = () => {
    if (preview) URL.revokeObjectURL(preview);
    setPhoto(null);
    setPreview(null);
  };

  const ready = Boolean(photo || text.trim());
  const missing = showMissing && !ready;

  const submit = (e) => {
    e.preventDefault();
    if (ready) onSearch({ file: photo, text_query: text.trim(), location: location.trim(), category });
    else setShowMissing(true);
  };

  return (
    <div className="animate-slide-up">
      <PageBanner scene="search" title="AI Search" />

      <div className="search-split">
      <form onSubmit={submit} className="card ai-search">
        <div className="photo-field">
          <label className="photo-pick">
            <input type="file" accept="image/*" onChange={(e) => { pickPhoto(e.target.files?.[0]); e.target.value = ""; }} />
            {preview ? <img src={preview} alt="The photo to search with" /> : <ImageIcon size={26} />}
            <strong>{preview ? "Change photo" : "Choose a photo"}</strong>
            <span>Faces and ID numbers are blurred automatically</span>
          </label>
          {preview && <button type="button" aria-label="Remove photo" onClick={removePhoto}><i className="fas fa-times"></i></button>}
        </div>

        <div className="search-field">
          <SearchIcon />
          <input
            type="text"
            aria-label="Describe the item"
            aria-invalid={missing}
            placeholder={photo ? "Add details (optional)" : 'Describe the item (e.g., "black laptop")'}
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

        {missing && <p role="alert">Add a photo or describe your item to search.</p>}

        <button type="submit" disabled={loading} className="btn-primary ai-search-go">
          {loading ? <i className="fas fa-circle-notch fa-spin"></i> : <SparklesIcon size={20} />}
          {loading ? "Searching..." : "Search with AI"}
        </button>
      </form>

      <div className="search-results">{children}</div>

      <div>
      <div className="section-line"><h3>Try searching for</h3></div>
      <div className="idea-row">
        {IDEAS.map(([label, Icon]) => (
          <button
            key={label}
            type="button"
            disabled={loading}
            onClick={() => {
              removePhoto();
              setText(label);
              onSearch({ file: null, text_query: label, location: location.trim(), category });
            }}
          >
            <Icon />{label}
          </button>
        ))}
      </div>
      </div>
      </div>
    </div>
  );
}
