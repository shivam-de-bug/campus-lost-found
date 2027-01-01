// Checks that the website reads written locations like the server: node scripts/campus/check-places.mjs
import { readFileSync } from "node:fs";
import { build } from "vite";

const { output: [{ code }] } = (await build({
  logLevel: "error", configFile: false, build: { write: false, lib: { entry: "scripts/campus/reading.js", formats: ["es"] } },
}))[0];
const { placeOf, floorOf } = await import(`data:text/javascript,${encodeURIComponent(code)}`);
const cases = JSON.parse(readFileSync(new URL("../../../backend/place_cases.json", import.meta.url), "utf8"));
const wrong = cases.filter(([text, place]) => placeOf(text) !== place);
for (const [text, place] of wrong) console.error(`"${text}" gives ${placeOf(text)}, not ${place}`);
console.log(`${cases.length - wrong.length} of ${cases.length} locations are read right`);
const floors = JSON.parse(readFileSync(new URL("../../../backend/floor_cases.json", import.meta.url), "utf8"));
const wrongFloors = floors.filter(([text, floor]) => floorOf(text) !== floor);
for (const [text, floor] of wrongFloors) console.error(`"${text}" gives floor ${floorOf(text)}, not ${floor}`);
console.log(`${floors.length - wrongFloors.length} of ${floors.length} floors are read right`);
process.exit(wrong.length || wrongFloors.length ? 1 : 0);
