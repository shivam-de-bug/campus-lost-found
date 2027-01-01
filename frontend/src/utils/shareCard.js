// One picture of a lost item for WhatsApp and the like: photo, what and where, a piece of the map, and where to answer.
// Only for somebody's own lost report. Loaded when it is needed, as it brings the map's shapes with it.
import { edge, paths, placeById, places, spotToMetres, widthOf } from "../campus/places";
import { placeIdOf } from "./places";
import { formatLocation } from "./formatLocation";

const W = 1080, PAD = 56, FONT = "'Plus Jakarta Sans', Inter, 'Segoe UI', sans-serif";
const FILL = { garden: "#8cc476", pitch: "#79ba69", court: "#55a6b3", sand: "#f1d08c", paved: "#efd9b6" };
const GROUP = { teaching: "#63b9a5", "student-life": "#f2b95f", living: "#e9a582", sports: "#72abdc", services: "#a9babf" };

// The words broken into lines that fit. What is too long for `most` lines ends with dots, after a whole word.
function linesOf(c, text, wide, most) {
  const lines = [""];
  for (const word of text.split(/\s+/).flatMap((w) => (c.measureText(w).width > wide ? w.match(/.{1,18}/gu) : [w]))) {
    const longer = lines.at(-1) ? `${lines.at(-1)} ${word}` : word;
    if (c.measureText(longer).width <= wide) lines[lines.length - 1] = longer; else lines.push(word);
  }
  if (lines.length <= most) return lines;
  const kept = lines.slice(0, most), words = kept[most - 1].split(" ");
  while (words.length > 1 && c.measureText(`${words.join(" ")}...`).width > wide) words.pop();
  return [...kept.slice(0, -1), `${words.join(" ")}...`];
}

function drawMap(c, item, place, top, high) {
  const [x, y] = spotToMetres(item.spot) || place.at, k = Math.min(W / 230, high / 90, (high * 0.8) / (place.box.top - place.box.bottom), (W * 0.8) / (place.box.right - place.box.left));
  const at = ([e, n]) => [W / 2 + (e - x) * k, top + high / 2 - (n - y) * k];
  const trace = (line, closed) => { c.beginPath(); line.forEach((p, i) => (i ? c.lineTo(...at(p)) : c.moveTo(...at(p)))); if (closed) c.closePath(); };
  c.save();
  c.beginPath(); c.rect(0, top, W, high); c.clip();
  c.fillStyle = "#e6eae3"; c.fillRect(0, top, W, high);
  trace(edge.ring, true); c.fillStyle = "#f6ecd4"; c.fill();
  for (const p of places.filter((o) => FILL[o.kind]).sort((a, b) => Object.keys(FILL).indexOf(a.kind) - Object.keys(FILL).indexOf(b.kind))) if (p.ring) { trace(p.ring, true); c.fillStyle = FILL[p.kind]; c.fill(); }
  c.lineCap = "round"; c.lineJoin = "round";
  for (const [colour, more] of [["#a5a39b", 1.2], ["#dddbd4", 0]]) for (const p of paths) { trace(p.line); c.strokeStyle = colour; c.lineWidth = (widthOf(p) + more) * k; c.stroke(); }
  for (const p of places.filter((o) => o.kind === "building")) for (const ring of [p.ring, p.wing].filter(Boolean)) { trace(ring, true); c.fillStyle = p === place ? "#0f8c66" : GROUP[p.group] || GROUP.services; c.fill(); c.strokeStyle = "rgb(40 66 58 / 0.5)"; c.lineWidth = 2; c.stroke(); }
  c.translate(W / 2, top + high / 2); c.scale(4, 4); c.translate(-12, -22.5);
  c.fillStyle = "#d1381f"; c.strokeStyle = "#ffffff"; c.lineWidth = 1.4;
  const pin = new Path2D("M12 1.5A7.5 7.5 0 0 0 4.5 9c0 5.5 7.5 13.5 7.5 13.5S19.5 14.5 19.5 9A7.5 7.5 0 0 0 12 1.5Z"); c.fill(pin); c.stroke(pin);
  c.beginPath(); c.arc(12, 9, 2.8, 0, 7); c.fillStyle = "#ffffff"; c.fill();
  c.restore();
  c.fillStyle = "rgb(255 255 255 / 0.85)"; c.font = `500 20px ${FONT}`;
  const credit = "© OpenStreetMap contributors", wide = c.measureText(credit).width;
  c.fillRect(W - wide - 24, top + high - 34, wide + 24, 34); c.fillStyle = "#33433d"; c.fillText(credit, W - wide - 12, top + high - 11);
}

// The picture as a file. `photo` is the address of the item's photo, or null.
export default async function shareCard(item, photo) {
  const [image] = await Promise.all([
    photo ? fetch(photo).then((r) => (r.ok ? r.blob() : Promise.reject(new Error()))).then(createImageBitmap).catch(() => null) : null,
    document.fonts.load(`700 40px ${FONT}`).catch(() => {}),
  ]);
  const place = placeById.get(placeIdOf(item)), c = Object.assign(document.createElement("canvas"), { width: W, height: 10 }).getContext("2d");
  const title = item.description || item.category || "Lost item", where = formatLocation(item.location);
  const when = item.timestamp && new Date(item.timestamp * 1000).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" });
  const big = `700 54px ${FONT}`, small = `500 36px ${FONT}`;
  c.font = big; const words = linesOf(c, title, W - PAD * 2, 3);
  c.font = small; const facts = [where && `Last seen: ${where}`, when && `Reported: ${when}`].filter(Boolean).flatMap((t) => linesOf(c, t, W - PAD * 2, 2));
  const head = 130, picture = image ? 560 : 0, text = 44 + words.length * 66 + 10 + facts.length * 50 + 26, map = place ? (image ? 300 : 460) : 0, foot = 150;
  c.canvas.height = head + picture + text + map + foot; // this also clears it
  c.fillStyle = "#ffffff"; c.fillRect(0, 0, W, c.canvas.height);
  c.textBaseline = "alphabetic";
  c.fillStyle = "#b91c1c"; c.fillRect(0, 0, W, head);
  c.fillStyle = "#ffffff"; c.font = `800 64px ${FONT}`; c.fillText("LOST", PAD, 88);
  c.textAlign = "right"; c.font = `700 36px ${FONT}`; c.fillText("404 Found", W - PAD, 62); c.font = `500 26px ${FONT}`; c.fillText("IIITD Lost & Found", W - PAD, 98); c.textAlign = "left";
  if (image) { // the whole photo
    const k = Math.min(W / image.width, picture / image.height), w = image.width * k, h = image.height * k;
    c.fillStyle = "#eef1ef"; c.fillRect(0, head, W, picture); c.drawImage(image, (W - w) / 2, head + (picture - h) / 2, w, h);
  }
  let y = head + picture + 44 + 46;
  c.fillStyle = "#13231d"; c.font = big; for (const line of words) { c.fillText(line, PAD, y); y += 66; }
  c.fillStyle = "#44564f"; c.font = small; for (const line of facts) { c.fillText(line, PAD, y); y += 50; }
  if (place) drawMap(c, item, place, head + picture + text, map);
  const last = c.canvas.height - foot;
  c.fillStyle = "#047857"; c.fillRect(0, last, W, foot);
  c.fillStyle = "#ffffff"; c.font = `700 46px ${FONT}`; c.fillText("Seen it? Open 404 Found", PAD, last + 66); c.font = `500 30px ${FONT}`; c.fillText(window.location.host, PAD, last + 112);
  const blob = await new Promise((done) => { c.canvas.toBlob(done, "image/jpeg", 0.9); });
  return new File([blob], "lost-item.jpg", { type: "image/jpeg" });
}
