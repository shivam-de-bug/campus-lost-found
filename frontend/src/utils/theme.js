// Light, dark, or as the device is set. index.html applies the choice before the page is drawn.
const KEY = "theme";
const device = window.matchMedia("(prefers-color-scheme: dark)");

export const getTheme = () => {
  try { return localStorage.getItem(KEY) || "light"; } catch { return "light"; }
};

const apply = (choice) => {
  const dark = choice === "dark" || (choice === "auto" && device.matches);
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  document.documentElement.style.background = ""; // set by index.html
  document.querySelector('meta[name="theme-color"]')?.setAttribute("content", dark ? "#0f1715" : "#f6f8f9");
};

export const setTheme = (choice) => {
  try { localStorage.setItem(KEY, choice); } catch { /* for this visit only */ }
  apply(choice);
};

device.addEventListener("change", () => apply(getTheme()));
apply(getTheme());
