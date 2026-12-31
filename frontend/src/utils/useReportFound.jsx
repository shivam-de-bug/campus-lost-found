import { useRef, useState } from "react";
import API from "../api/apiClient";
import SameItemModal from "../components/SameItemModal";
import { closeSmoothly } from "./motion";

// Sends a found item. If one like it was handed in lately, the person first says whether it is that
// one. Returns [send, modal]; send gives the server's reply, whose status is then "same_item" if they
// said yes, or "cancelled".
export default function useReportFound(setLoading) {
  const [item, setItem] = useState(null);
  const answer = useRef(null);
  const reply = (value) => closeSmoothly(".modal-overlay", () => { setItem(null); answer.current(value); });

  const send = async (form) => {
    form.set("ask_if_same", "true");
    const res = await API.reportFound(form);
    if (res.status !== "same_item") return res;
    const known = (await API.getAllFound()).items.find((i) => i.filename === res.filename);
    if (known) {
      setLoading(false);
      const said = await new Promise((resolve) => { answer.current = resolve; setItem(known); });
      if (said !== "different") return { status: said };
      setLoading(true);
    }
    form.set("ask_if_same", "false");
    return API.reportFound(form);
  };

  return [send, item && <SameItemModal item={item} onAnswer={reply} />];
}
