const LONGEST_SIDE = 1600; // enough for the AI and for looking closely
const SMALL_ENOUGH = 500 * 1024;

// A smaller copy of a photo, so that it uploads quickly. Gives back the original when it is small
// already, or when this browser cannot open it.
export default async function shrinkPhoto(file) {
  if (file.size <= SMALL_ENOUGH || !file.type.startsWith("image/") || file.type === "image/gif") return file;
  try {
    const picture = await createImageBitmap(file, { imageOrientation: "from-image" });
    const scale = Math.min(1, LONGEST_SIDE / Math.max(picture.width, picture.height));
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(picture.width * scale);
    canvas.height = Math.round(picture.height * scale);
    const draw = canvas.getContext("2d");
    draw.fillStyle = "#ffffff"; // see-through parts would turn black
    draw.fillRect(0, 0, canvas.width, canvas.height);
    draw.drawImage(picture, 0, 0, canvas.width, canvas.height);
    picture.close();
    // Not toBlob(): browsers put that off while the page is busy, for up to several seconds
    const blob = await (await fetch(canvas.toDataURL("image/jpeg", 0.86))).blob();
    if (!blob.size || blob.size >= file.size) return file;
    return new File([blob], `${file.name.replace(/\.[^.]*$/, "") || "photo"}.jpg`, { type: "image/jpeg" });
  } catch {
    return file;
  }
}
