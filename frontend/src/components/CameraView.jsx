import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { useBackCloses } from "../utils/back";
import { watchQr } from "../utils/readQr";
import { CameraIcon, CloseIcon } from "./Icons";

// The camera inside the site. Asking the phone for its camera app is not enough: some browsers open
// the gallery instead. `children` is that other way, shown when the camera cannot be used here.
// With `onScan` it reads QR codes instead of taking a photo: it gets the texts it sees, and gives
// true to close the camera, words to show under the frame, or nothing to go on looking.
export default function CameraView({ onPhoto, onScan, hint, onClose, children }) {
  useBackCloses(onClose);
  const videoRef = useRef(null);
  const [ready, setReady] = useState(false);
  const [problem, setProblem] = useState("");
  const [answer, setAnswer] = useState("");
  const latest = useRef();
  useEffect(() => { latest.current = { onScan, onClose }; });

  const scans = Boolean(onScan);
  useEffect(() => {
    if (!ready || !scans) return undefined;
    return watchQr(videoRef.current, async (texts) => {
      const said = await latest.current.onScan(texts);
      if (said === true) { navigator.vibrate?.(30); latest.current.onClose(); return true; }
      if (said) setAnswer(said);
      return false;
    }, () => setProblem("The scanner could not be loaded. Check your connection, or type the code."));
  }, [ready, scans]);

  useEffect(() => {
    let stream = null;
    let closed = false;
    const stop = () => stream?.getTracks().forEach((track) => track.stop());
    navigator.mediaDevices
      .getUserMedia({ video: { facingMode: "environment", width: { ideal: 1920 }, height: { ideal: 1080 } } })
      .then((opened) => {
        stream = opened;
        if (closed) { stop(); return; }
        videoRef.current.srcObject = opened;
        videoRef.current.play().catch(() => {}); // it also plays by itself
      })
      .catch((err) => {
        if (closed) return;
        setProblem(err.name === "NotAllowedError"
          ? "The camera is blocked for this site. Allow it in your browser's site settings, or use your phone's camera app."
          : "The camera could not be opened here. Another app may be using it.");
      });
    return () => { closed = true; stop(); };
  }, []);

  // Escape closes the camera only, not the window under it
  useEffect(() => {
    const onKey = (e) => {
      if (e.key !== "Escape") return;
      e.stopImmediatePropagation();
      onClose();
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [onClose]);

  const takePhoto = async () => {
    const video = videoRef.current;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);
    // Not toBlob(): browsers put that off while the page is busy
    const blob = await (await fetch(canvas.toDataURL("image/jpeg", 0.9))).blob();
    onPhoto(new File([blob], `photo-${Date.now()}.jpg`, { type: "image/jpeg" }));
    onClose();
  };

  return createPortal(
    <div className="camera-view" role="dialog" aria-modal="true" aria-label="Camera" onClick={(e) => e.stopPropagation()}>
      <button type="button" className="camera-close" aria-label="Close camera" onClick={onClose}><CloseIcon size={22} /></button>
      {problem ? (
        <div className="camera-problem" role="alert">
          <CameraIcon size={34} />
          <p>{problem}</p>
          {children}
        </div>
      ) : (
        <>
          <video ref={videoRef} autoPlay playsInline muted onPlaying={() => setReady(true)} />
          {!ready && <p className="camera-wait" role="status">Opening camera…</p>}
          {scans ? (
            <div className="camera-scan"><span></span><p role="status">{answer || hint}</p></div>
          ) : <div className="camera-bar">
            <button type="button" className="camera-shutter" aria-label="Take photo" disabled={!ready} onClick={takePhoto}></button>
          </div>}
        </>
      )}
    </div>,
    document.body
  );
}
