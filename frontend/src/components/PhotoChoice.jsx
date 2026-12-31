import { useState } from "react";
import PhotoWays from "./PhotoWays";

// Add one photo and see it before sending
export default function PhotoChoice({ file, onChange, label = "Photo (optional)" }) {
  const [url, setUrl] = useState(""); // empty if the browser cannot show the photo
  const choose = (picked) => {
    if (url) URL.revokeObjectURL(url);
    setUrl(picked ? URL.createObjectURL(picked) : "");
    onChange(picked);
  };
  return (
    <div className="photo-choice" role="group" aria-label="Photo">
      <span>{file ? "Your photo" : label}</span>
      {file && (
        <div className="photo-chosen">
          {url
            ? <img src={url} alt="The photo you chose" onError={() => setUrl("")} />
            : <p>Photo added. This browser cannot show it.</p>}
          <button type="button" aria-label="Remove photo" onClick={() => choose(null)}><i className="fas fa-times"></i></button>
        </div>
      )}
      <PhotoWays onPick={choose} />
    </div>
  );
}
