import { CameraIcon, ImageIcon } from "./Icons";

// Two ways to give a picture. A laptop opens the same file window for both, so it only shows one.
export default function PhotoWays({ onPick, camera = true, gallery }) {
  const pick = (e) => {
    const file = e.target.files?.[0];
    e.target.value = ""; // the same picture can be chosen again
    if (file) onPick(file);
  };
  return (
    <div className="photo-ways">
      {camera && (
        <label className="touch-only">
          <input type="file" accept="image/*" capture="environment" onChange={pick} />
          <CameraIcon size={20} />Camera
        </label>
      )}
      <label>
        <input type="file" accept="image/*" onChange={pick} />
        <ImageIcon size={20} />{gallery || <><span className="touch-only">Gallery</span><span className="mouse-only">Choose a photo</span></>}
      </label>
    </div>
  );
}
