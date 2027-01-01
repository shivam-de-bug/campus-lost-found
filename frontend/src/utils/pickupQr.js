import qrcode from "qrcode-generator";

// What a student's QR code says: which item, and the four digits. The server checks them as if typed.
const START = "404found-pickup";

export const pickupText = (filename, code) => `${START}:${code}:${filename}`;

export const readPickup = (text) => {
  const [, code, filename] = (text || "").match(/^404found-pickup:(\d{4}):([\w.-]+)$/) || [];
  return code ? { code, filename } : null;
};

// As the path of an SVG: { size, path }, with the empty border scanners need
export const drawQr = (text) => {
  const qr = qrcode(0, "M");
  qr.addData(text);
  qr.make();
  const count = qr.getModuleCount();
  let path = "";
  for (let y = 0; y < count; y++) {
    for (let x = 0; x < count; x++) if (qr.isDark(y, x)) path += `M${x + 2} ${y + 2}h1v1h-1z`;
  }
  return { size: count + 4, path };
};
