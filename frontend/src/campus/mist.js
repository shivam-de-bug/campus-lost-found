// When the mist guns on the roofs spray: each one for a while, then it rests, and not all at the same time
import { mistGuns } from "./roofs3d";

export const PERIOD = 24, SPRAYS = 10, LIFE = 2.4; // seconds; `LIFE` is that of one drop
export const time = { value: 0 }, startsOf = (n) => (n * 7.3) % PERIOD;
export const isSpraying = () => mistGuns.some((_, i) => (time.value + startsOf(i)) % PERIOD < SPRAYS + LIFE);
