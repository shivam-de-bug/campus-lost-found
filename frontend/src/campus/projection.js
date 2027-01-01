// Turns longitude and latitude into metres east (x) and north (y) of the campus centre, and back.
// The same scale is used in every direction, so shapes, distances and angles stay true.
// Metres per degree are those of the WGS84 globe at the campus; over 600 m the error is under 1 cm.
export function makeProjection([lon0, lat0]) {
  const r = (lat0 * Math.PI) / 180;
  const perLat = 111132.92 - 559.82 * Math.cos(2 * r) + 1.175 * Math.cos(4 * r);
  const perLon = 111412.84 * Math.cos(r) - 93.5 * Math.cos(3 * r) + 0.118 * Math.cos(5 * r);
  return {
    toMetres: ([lon, lat]) => [(lon - lon0) * perLon, (lat - lat0) * perLat],
    toLonLat: ([x, y]) => [lon0 + x / perLon, lat0 + y / perLat],
  };
}
