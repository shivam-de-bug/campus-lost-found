import { useEffect, useState } from "react";
import { canPush, pushState, turnOffPush, turnOnPush } from "../utils/push";
import useInstall from "../utils/useInstall";
import { useToast } from "./ToastContext";

// Turns notifications on this device on or off
export default function PushSwitch() {
  const toast = useToast();
  const [, showAppleSteps] = useInstall();
  const [state, setState] = useState("");
  const [busy, setBusy] = useState(false);
  useEffect(() => { pushState().then(setState); }, []);

  if (!canPush && !showAppleSteps) return null;

  const change = async () => {
    setBusy(true);
    try {
      if (state === "on") {
        setState("off");
        await turnOffPush();
      } else setState(await turnOnPush());
    } catch (err) {
      toast.failed("Could not change the notifications", err);
      setState(await pushState());
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="setting-row">
      <p><strong>Notifications</strong>{!canPush ? "On iPhone, add the site to your Home Screen first, then turn them on here"
        : state === "blocked" ? "Blocked. Allow them in your browser's settings for this site"
          : "Alerts on this device, even when the site is closed"}</p>
      {canPush && (
        <button type="button" role="switch" className="switch" aria-checked={state === "on"} aria-label="Notifications on this device" disabled={busy || !state || state === "blocked"} onClick={change}><span></span></button>
      )}
    </div>
  );
}
