// Reads the QR codes in a picture or a playing video: gives their texts. Uses the browser's own
// reader if it has one (Android), else jsQR (iPhones, most laptops), which is loaded only then.
let reader;

const ownReader = async () => {
  if (!("BarcodeDetector" in window)) return null;
  const formats = await window.BarcodeDetector.getSupportedFormats().catch(() => []);
  if (!formats.includes("qr_code")) return null;
  const detector = new window.BarcodeDetector({ formats: ["qr_code"] });
  return async (source) => (await detector.detect(source)).map((code) => code.rawValue);
};

const jsReader = async () => {
  const { default: jsQR } = await import("jsqr");
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  return (source) => {
    const width = source.videoWidth || source.width;
    const height = source.videoHeight || source.height;
    const scale = Math.min(1, 800 / Math.max(width, height)); // enough to read it, and quick
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
    const code = jsQR(ctx.getImageData(0, 0, canvas.width, canvas.height).data, canvas.width, canvas.height);
    return code ? [code.data] : [];
  };
};

const getReader = () => {
  reader ||= ownReader().then((own) => own || jsReader());
  reader.catch(() => { reader = null; }); // could not be loaded; the next try asks again
  return reader;
};

export const readQr = async (source) => (await getReader())(source);

const PAUSE_MS = 150;

// Keeps reading a video until `onTexts` returns true. Returns a function that stops it.
export function watchQr(video, onTexts, onProblem) {
  let stopped = false;
  (async () => {
    const read = await getReader();
    while (!stopped) {
      const texts = video.videoWidth ? await Promise.resolve(read(video)).catch(() => []) : [];
      if (!stopped && texts.length && await onTexts(texts)) return;
      await new Promise((resolve) => setTimeout(resolve, PAUSE_MS));
    }
  })().catch((err) => { if (!stopped) onProblem?.(err); });
  return () => { stopped = true; };
}
