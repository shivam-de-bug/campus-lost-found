import { useState } from "react";
import API from "../../api/apiClient";
import ImageLightbox from "../ImageLightbox";
import PageBanner from "../PageBanner";
import { useLanguage } from "../LanguageContext";
import { ArrowLeftIcon, CheckCircleIcon } from "../Icons";
import { formatLocation } from "../../utils/formatLocation";

// Gives an item to the person collecting it. Also settles a disputed item.
export default function HandOver({ item, busy, onBack, onConfirm }) {
  const { t, tx } = useLanguage();
  const [name, setName] = useState("");
  const [roll, setRoll] = useState("");
  const [idChecked, setIdChecked] = useState(false);
  const [enlarged, setEnlarged] = useState(false);
  const photo = API.getImageUrl(item.filename);
  const title = tx(item.description) || item.category || "Unnamed item";

  const submit = (e) => {
    e.preventDefault();
    onConfirm(item, name.trim(), roll.trim());
  };

  return (
    <div className="animate-slide-up">
      <PageBanner scene="guard-handover" title={item.status === "disputed" ? t("resolveDispute") : t("handOver")} line={t("handOverLine")} />
      <button type="button" className="back-link" onClick={onBack}><ArrowLeftIcon size={17} />{t("back")}</button>
      <div className="handover">
        <div className="card handover-item">
          <button type="button" aria-label={t("enlargePhoto")} onClick={() => setEnlarged(true)}>
            <img src={photo} alt="" onError={(e) => { e.target.onerror = null; e.target.src = "/placeholder.svg"; }} />
          </button>
          <h3>{title}</h3>
          <p>{formatLocation(item.location) || "Campus"} · {item.category || "Others"}</p>
        </div>
        <form className="card handover-form" onSubmit={submit}>
          <h3>{t("whoCollects")}</h3>
          <label>{t("studentName")}
            <input type="text" autoComplete="off" value={name} onChange={(e) => setName(e.target.value)} placeholder={t("studentNameHint")} required pattern=".*\S.*" />
          </label>
          <label>{t("rollNumber")}
            <input type="text" autoComplete="off" value={roll} onChange={(e) => setRoll(e.target.value)} placeholder="E.g., 2023504" required pattern=".*\S.*" />
          </label>
          <label className="handover-check">
            <input type="checkbox" checked={idChecked} onChange={(e) => setIdChecked(e.target.checked)} required />
            <span>{t("idVerifiedCheck")}</span>
          </label>
          <button type="submit" className="btn-primary" disabled={busy || !idChecked}>
            {busy ? <i className="fas fa-circle-notch fa-spin"></i> : <CheckCircleIcon size={19} />}{t("confirmHandover")}
          </button>
        </form>
      </div>
      {enlarged && <ImageLightbox src={photo} onClose={() => setEnlarged(false)} />}
    </div>
  );
}
