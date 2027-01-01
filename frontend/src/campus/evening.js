import { useEffect, useState } from "react";
import campus from "./campus.geo.json";

const [LON, LAT] = campus.origin, RAD = Math.PI / 180;

// When the sun rises and sets on the campus that day, in minutes of Indian time (NOAA's formula, right to about a minute)
export function sunTimes(time) {
  const year = Date.UTC(new Date(time).getUTCFullYear(), 0, 1), turn = ((time - year) / 86400000 / 365.25) * 2 * Math.PI;
  const late = 229.18 * (0.000075 + 0.001868 * Math.cos(turn) - 0.032077 * Math.sin(turn) - 0.014615 * Math.cos(2 * turn) - 0.040849 * Math.sin(2 * turn));
  const tilt = 0.006918 - 0.399912 * Math.cos(turn) + 0.070257 * Math.sin(turn) - 0.006758 * Math.cos(2 * turn) + 0.000907 * Math.sin(2 * turn);
  const half = Math.acos(Math.cos(90.833 * RAD) / (Math.cos(LAT * RAD) * Math.cos(tilt)) - Math.tan(LAT * RAD) * Math.tan(tilt)) / RAD;
  const noon = 720 - 4 * LON - late + 330;
  return [noon - 4 * half, noon + 4 * half];
}

// Whether it is evening or night by the clock of the person's own device, wherever they are
export function isEvening(time) {
  const own = new Date(time), minute = own.getHours() * 60 + own.getMinutes(), [rise, set] = sunTimes(time);
  return minute < rise || minute > set;
}

export function useEvening() {
  const [evening, setEvening] = useState(() => isEvening(Date.now()));
  useEffect(() => {
    const look = () => setEvening(isEvening(Date.now()));
    const timer = setInterval(look, 60000);
    document.addEventListener("visibilitychange", look);
    return () => { clearInterval(timer); document.removeEventListener("visibilitychange", look); };
  }, []);
  return evening;
}
