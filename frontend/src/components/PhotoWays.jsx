import { CameraIcon, ImageIcon } from "./Icons";
import shrinkPhoto from "../utils/shrinkPhoto";

// Two ways to give a picture. A laptop opens the same file window for both, so it only shows one.
// `onPick` gets one photo at a time. `fullSize` keeps every detail, for reading a QR code.
export default function PhotoWays({ onPick, camera = true, gallery, multiple = false, fullSize = false }) {
  const pick = async (e) => {
    const files = [...e.target.files];
    e.target.value = ""; // the same picture can be chosen again
    (await Promise.all(files.map((file) => (fullSize ? file : shrinkPhoto(file))))).forEach((file) => onPick(file));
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
        <input type="file" accept="image/*" multiple={multiple} onChange={pick} />
        <ImageIcon size={20} />{gallery || <><span className="touch-only">Gallery</span><span className="mouse-only">Choose a photo</span></>}
      </label>
    </div>
  );
}
