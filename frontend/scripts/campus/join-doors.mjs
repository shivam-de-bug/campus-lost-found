// Works out a footpath from every marked entrance to the nearest road or path and writes them into places.json, as `paths`
// with "door". They are worked out, not surveyed. Run it again after an entrance has changed, and build-campus.mjs after it:
//   node scripts/campus/join-doors.mjs && node scripts/campus/build-campus.mjs
import { readFileSync, writeFileSync } from "node:fs";
import { createServer } from "vite";

const FILE = new URL("./places.json", import.meta.url);
const vite = await createServer({ root: ".", server: { middlewareMode: true, ws: false, hmr: false }, appType: "custom", logLevel: "error" });
const load = (name) => vite.ssrLoadModule(`/src/campus/${name}.js`);
const { edge, isIn, paths, places, toEdge, toLonLat, widthOf } = await load("places");
const { bankWalls } = await load("banks"), { levelAt } = await load("levels"), { lots } = await load("parking"), { isOnWall } = await load("sports"), { duct, generatorYard, hostelEntry, isAtRack } = await load("yards"), { sign } = await load("landscape");

const apart = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const HALF = 1.1, CELL = 0.5;
const buildings = places.filter((p) => p.kind === "building"), rings = buildings.flatMap((p) => [p.ring, p.wing].filter(Boolean));
const grounds = [...places.filter((p) => p.ring && !["building", "garden"].includes(p.kind) && p.id !== "iiitd-sign").map((p) => p.ring), ...lots, ...bankWalls, ...[duct, generatorYard].filter(Boolean).map((y) => y.ring)];
const parks = places.filter((p) => p.kind === "garden");
// How much a metre there costs, or 0 where no path can lie
const known = new Map();
function costAt(p) {
  const key = `${p[0].toFixed(2)} ${p[1].toFixed(2)}`;
  if (!known.has(key)) {
    const isBad = !isIn(p, edge.ring) || toEdge(p, edge.ring) < HALF + 0.6 || rings.some((r) => isIn(p, r) || toEdge(p, r) < HALF + 0.7)
      || grounds.some((r) => isIn(p, r) || toEdge(p, r) < HALF + 0.2) || isOnWall(p, HALF + 0.3) || isAtRack(p, 0.5) || apart(p, sign.at) < sign.kerb + HALF;
    const steep = Math.hypot(levelAt([p[0] + 0.5, p[1]]) - levelAt([p[0] - 0.5, p[1]]), levelAt([p[0], p[1] + 0.5]) - levelAt([p[0], p[1] - 0.5]));
    known.set(key, isBad ? 0 : 1 + 4 * Math.max(0, steep - 0.08) + (parks.some((g) => isIn(p, g.ring)) ? 1.5 : 0) + (rings.some((r) => toEdge(p, r) < 3) ? 0.4 : 0));
  }
  return known.get(key);
}
const onLine = (p, a, b) => { const x = b[0] - a[0], y = b[1] - a[1], k = Math.min(1, Math.max(0, ((p[0] - a[0]) * x + (p[1] - a[1]) * y) / (x * x + y * y || 1))); return [a[0] + x * k, a[1] + y * k]; };
const nearestOn = (p, line) => line.slice(1).map((b, i) => onLine(p, line[i], b)).reduce((a, b) => (apart(b, p) < apart(a, p) ? b : a));
const lineCost = (a, b) => { const n = Math.max(1, Math.ceil(apart(a, b) / 0.4)); let sum = 0; for (let i = 0; i <= n; i += 1) { const c = costAt([a[0] + ((b[0] - a[0]) * i) / n, a[1] + ((b[1] - a[1]) * i) / n]); if (!c) return Infinity; sum += c; } return (sum / (n + 1)) * apart(a, b); };

const ways = paths.filter((p) => !p.outside && !p.id.startsWith("door-") && p.id !== "stairs-girls-landing").map((p) => ({ line: p.line, half: widthOf(p) / 2 }));
function wayFrom(start) {
  const at = (k) => { const [i, j] = k.split(",").map(Number); return [start[0] + i * CELL, start[1] + j * CELL]; };
  const cost = new Map([["0,0", 0]]), before = new Map(), open = [["0,0", 0]], done = new Set();
  while (open.length) {
    let best = 0;
    for (let i = 1; i < open.length; i += 1) if (open[i][1] < open[best][1]) best = i;
    const [k, d] = open.splice(best, 1)[0];
    if (done.has(k)) continue;
    done.add(k);
    const p = at(k), way = ways.find((w) => toEdge(p, w.line) < w.half);
    if (way) {
      let line = [];
      for (let q = k; q; q = before.get(q)) line.unshift(at(q));
      // Only the corners it needs
      const kept = [line[0]];
      for (let i = 0; i < line.length - 1;) {
        let j = line.length - 1;
        while (j > i + 1) { let own = 0; for (let n = i; n < j; n += 1) own += lineCost(line[n], line[n + 1]); if (lineCost(line[i], line[j]) <= own * 1.04 + 0.3) break; j -= 1; }
        kept.push(line[j]); i = j;
      }
      return { line: [...kept, nearestOn(kept.at(-1), way.line)], cost: d };
    }
    const [i, j] = k.split(",").map(Number);
    for (const [x, y] of [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]]) {
      const q = `${i + x},${j + y}`, c = done.has(q) ? 0 : costAt(at(q)), all = d + c * CELL * Math.hypot(x, y);
      if (c && all < (cost.get(q) ?? Infinity)) { cost.set(q, all); before.set(q, k); open.push([q, all]); }
    }
  }
  return null;
}

// Straight out of the door, where that is hardly longer
function straightFrom(start, out, most) {
  for (let d = 0; d < 20; d += 0.25) {
    const p = [start[0] + out[0] * d, start[1] + out[1] * d], way = ways.find((w) => toEdge(p, w.line) < w.half);
    if (way) { // on to the middle of the road
      let end = p;
      for (let k = 0; k < way.half * 1.6; k += 0.05) { const q = [p[0] + out[0] * k, p[1] + out[1] * k]; if (toEdge(q, way.line) < toEdge(end, way.line)) end = q; }
      end = nearestOn(end, way.line);
      return apart(start, end) <= most * 1.25 + 0.5 ? { line: [start, end] } : null;
    }
    if (!costAt(p)) return null;
  }
  return null;
}
const lengthOf = (line) => line.slice(1).reduce((s, p, i) => s + apart(p, line[i]), 0);

const found = [], list = buildings.flatMap((b) => b.entrances.map((e, n) => ({ b, e, n })));
// The shortest first, so that a longer one can end at it
for (const own of list) {
  own.isJoined = ways.some((w) => toEdge(own.e.at, w.line) < w.half + 0.3);
  const isStairs = hostelEntry && own.b.id === "girls-hostel" && apart(own.e.at, hostelEntry.at(8.2, 0)) < 2;
  own.starts = isStairs ? [hostelEntry.at(-1.2, 1.25)] : [3, 2.5, 2].map((d) => [own.e.at[0] + own.e.out[0] * d, own.e.at[1] + own.e.out[1] * d]);
  own.isStairs = isStairs;
}
const near = (o) => Math.min(...ways.map((w) => toEdge(o.e.at, w.line) - w.half));
for (const { b, e, n, starts, isJoined, isStairs } of list.sort((a, c) => near(a) - near(c))) {
  if (isJoined) { console.log(b.id, n + 1, "already at a path"); continue; }
  const close = ways.find((w) => toEdge(starts[0], w.line) < w.half), bent = close ? { line: [starts[0], nearestOn(starts[0], close.line)] } : starts.map(wayFrom).find(Boolean), way = (bent && !close && !isStairs && straightFrom(starts[0], e.out, lengthOf(bent.line))) || bent;
  if (!way) { console.log(b.id, n + 1, "NO WAY FOUND"); continue; }
  const line = [...(isStairs ? [] : [e.at]), ...way.line].filter((p, i, all) => !i || apart(p, all[i - 1]) > 0.3);
  ways.push({ line, half: HALF });
  found.push({ id: `door-${b.id}-${n + 1}`, kind: "footpath", from: "worked-out", door: b.id, at: line.map((p) => toLonLat(p).map((v) => Number(v.toFixed(7)))) });
  console.log(b.id, n + 1, lengthOf(line).toFixed(1), "m", line.map((p) => p.map((v) => v.toFixed(1)).join(",")).join("  "));
}
const text = readFileSync(FILE, "utf8"), eol = text.includes("\r\n") ? "\r\n" : "\n", lines = text.split(eol), from = lines.findIndex((l) => l.includes('"paths": ['));
const rest = lines.slice(from + 1), stop = rest.findIndex((l) => l.trim().startsWith("]")), own = rest.slice(0, stop).filter((l) => !l.includes('"id": "door-')).map((l) => l.replace(/,\s*$/, ""));
const all = [...own, ...found.sort((a, b) => a.id.localeCompare(b.id)).map((p) => `    {"id": "${p.id}", "kind": "${p.kind}", "from": "${p.from}", "door": "${p.door}", "at": ${JSON.stringify(p.at)}}`)];
writeFileSync(FILE, [...lines.slice(0, from + 1), ...all.map((l, i) => l + (i < all.length - 1 ? "," : "")), ...rest.slice(stop)].join(eol));
await vite.close();
process.exit(0);
