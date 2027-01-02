// Draws all QR tags on A4 pages, ready to print and cut. 300 dots an inch, so sizes are exact on paper.
const MM = 300 / 25.4;
const PAGE = [210, 297], MARGIN = 10, TOP = 20, GAP = 3, PAD = 2, LABEL = 8;
const FONT = "Inter, Arial, sans-serif";

// How many tags fit next to each other and below each other
export const sheetGrid = (mm, withNames) => {
  const cell = [mm + PAD * 2, mm + PAD * 2 + (withNames ? LABEL : 0)];
  const across = Math.floor((PAGE[0] - MARGIN * 2 + GAP) / (cell[0] + GAP));
  const down = Math.floor((PAGE[1] - TOP - MARGIN + GAP) / (cell[1] + GAP));
  return { cell, across, down, perPage: across * down };
};

const wrap = (ctx, text, room) => {
  const lines = [""];
  text.split(/\s+/).forEach((word) => {
    const line = lines.at(-1) ? `${lines.at(-1)} ${word}` : word;
    if (ctx.measureText(line).width <= room) { lines[lines.length - 1] = line; return; }
    if (lines.at(-1)) lines.push("");
    [...word].forEach((letter) => { // a word wider than the tag goes on in the next line
      if (ctx.measureText(lines.at(-1) + letter).width > room) lines.push("");
      lines[lines.length - 1] += letter;
    });
  });
  return lines;
};

// The whole name, in letters as large as its space allows
const drawName = (ctx, name, x, y, width) => {
  for (let size = 3.1; ; size -= 0.2) {
    ctx.font = `600 ${size * MM}px ${FONT}`;
    const lines = wrap(ctx, name, width * MM);
    const height = lines.length * size * 1.15;
    if (height > LABEL - 1.2 && size > 0.9) continue;
    lines.forEach((line, i) => ctx.fillText(line, x * MM, (y + (LABEL - 1.2 - height) / 2 + size * 1.15 * (i + 0.5)) * MM));
    return;
  }
};

// `tags`: [{ name, picture }], the picture as an ImageBitmap. Gives one canvas for each page.
export const drawSheets = (tags, mm, withNames) => {
  const { cell, across, perPage } = sheetGrid(mm, withNames);
  const pages = Math.ceil(tags.length / perPage);
  const left = (PAGE[0] - across * cell[0] - (across - 1) * GAP) / 2;
  return Array.from({ length: pages }, (_, page) => {
    const canvas = document.createElement("canvas");
    [canvas.width, canvas.height] = PAGE.map((side) => Math.round(side * MM));
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#0f172a";
    ctx.textBaseline = "middle";
    ctx.font = `700 ${4 * MM}px ${FONT}`;
    ctx.fillText("404 Found QR tags", left * MM, 12 * MM);
    ctx.font = `400 ${3 * MM}px ${FONT}`;
    ctx.fillStyle = "#475569";
    ctx.textAlign = "right";
    ctx.fillText(pages > 1 ? `Page ${page + 1} of ${pages}` : "Cut along the lines", (PAGE[0] - left) * MM, 12 * MM);
    ctx.textAlign = "center";
    tags.slice(page * perPage, (page + 1) * perPage).forEach(({ name, picture }, i) => {
      const x = left + (i % across) * (cell[0] + GAP), y = TOP + Math.floor(i / across) * (cell[1] + GAP);
      ctx.strokeStyle = "#94a3b8";
      ctx.lineWidth = 0.2 * MM;
      ctx.setLineDash([1.2 * MM, 0.8 * MM]);
      ctx.strokeRect(x * MM, y * MM, cell[0] * MM, cell[1] * MM);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(picture, (x + PAD) * MM, (y + PAD) * MM, mm * MM, mm * MM);
      ctx.fillStyle = "#0f172a";
      if (withNames) drawName(ctx, name, x + cell[0] / 2, y + PAD + mm, cell[0] - 2);
    });
    return canvas;
  });
};
