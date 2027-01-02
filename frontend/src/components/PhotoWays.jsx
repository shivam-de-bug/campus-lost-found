import { useCallback, useState } from "react";
import CameraView from "./CameraView";
import { CameraIcon, ImageIcon } from "./Icons";
import shrinkPhoto from "../utils/shrinkPhoto";

// Two ways to give a picture. A laptop opens the same file window for both, so it only shows one.
// `onPick` gets one photo at a time. `fullSize` keeps every detail, for reading a QR code.
// With `session` the camera stays open for one photo after another.
export default function PhotoWays({ onPick, camera = true, gallery, multiple = false, fullSize = false, session = false }) {
  const [cameraOpen, setCameraOpen] = useState(false);
  const closeCamera = useCallback(() => setCameraOpen(false), []);
  const give = async (files) => {
    (await Promise.all(files.map((file) => (fullSize ? file : shrinkPhoto(file))))).forEach((file) => onPick(file));
  };
  const pick = (e) => {
    const files = [...e.target.files];
    e.target.value = ""; // the same picture can be chosen again
    closeCamera();
    give(files);
  };
  const phoneCamera = <input type="file" accept="image/*" capture="environment" onChange={pick} />;
  return (
    <div className="photo-ways">
      {camera && (navigator.mediaDevices?.getUserMedia
        ? <button type="button" className="touch-only" onClick={() => setCameraOpen(true)}><CameraIcon size={20} />Camera</button>
        : <label className="touch-only">{phoneCamera}<CameraIcon size={20} />Camera</label>)}
      <label>
        <input type="file" accept="image/*" multiple={multiple} onChange={pick} />
        <ImageIcon size={20} />{gallery || <><span className="touch-only">Gallery</span><span className="mouse-only">Choose a photo</span></>}
      </label>
      {cameraOpen && (
        <CameraView stay={session} onPhoto={(file) => give([file])} onClose={closeCamera}>
          <label className="camera-other">{phoneCamera}Use the phone's camera app</label>
        </CameraView>
      )}
    </div>
  );
}
