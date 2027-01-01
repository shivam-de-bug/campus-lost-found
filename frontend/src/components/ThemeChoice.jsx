import { useState } from "react";
import { getTheme, setTheme } from "../utils/theme";

const CHOICES = [["light", "Light"], ["dark", "Dark"], ["auto", "Auto"]];

export default function ThemeChoice() {
  const [chosen, setChosen] = useState(getTheme);
  return (
    <div className="setting-row">
      <p><strong>Appearance</strong>{chosen === "auto" ? "Same as your device" : "Light or dark colours"}</p>
      <div className="lang-switch" role="group" aria-label="Appearance">
        {CHOICES.map(([id, label]) => (
          <button key={id} type="button" aria-pressed={chosen === id} onClick={() => { setTheme(id); setChosen(id); }}>{label}</button>
        ))}
      </div>
    </div>
  );
}
