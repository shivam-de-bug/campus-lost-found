import { useState } from "react";
import API from "../../api/apiClient";
import HandOverChecks from "./HandOverChecks";
import useWide from "../../utils/useWide";
import ImageLightbox from "../ImageLightbox";
import PageBanner from "../PageBanner";
import Form, { FieldNote, SubmitButton } from "../Form";
import { useLanguage } from "../LanguageContext";
import ConfirmModal from "../ConfirmModal";
import CameraView from "../CameraView";
import { CheckCircleIcon, PinIcon, QrIcon } from "../Icons";
import { closeSmoothly } from "../../utils/motion";
import { formatLocation } from "../../utils/formatLocation";

// The four boxes are drawn; the field that takes the numbers lies over them
function CodeInput({ value, onChange, label }) {
  return (
    <span className="code-boxes is-input">
      <input type="text" name="pickup_code" inputMode="numeric" autoComplete="off" pattern="[0-9]{4}" maxLength={4} aria-label={label} required autoFocus
        value={value} onChange={(e) => onChange(e.target.value.replace(/\D/g, "").slice(0, 4))} />
      {[0, 1, 2, 3].map((i) => <span key={i} aria-hidden="true" className={i === Math.min(value.length, 3) ? "is-next" : undefined}>{value[i]}</span>)}
    </span>
  );
}

const canUseCamera = Boolean(navigator.mediaDevices?.getUserMedia);

// Gives an item to the person collecting it: with their code if it is waiting for them, else
// with their ID card. Also settles a disputed item.
export default function HandOver({ item, scannedCode, onScan, claims, busy, onBack, onConfirm, onPutBack, onSeeAnswers }) {
  const { t, tx } = useLanguage();
  const [name, setName] = useState("");
  const [roll, setRoll] = useState("");
  const [idChecked, setIdChecked] = useState(false);
  const waiting = item.status === "ready";
  const roomy = useWide(1100);
  const [byCode, setByCode] = useState(waiting);
  const [code, setCode] = useState(scannedCode || "");
  const [scanning, setScanning] = useState(false);
  const [asking, setAsking] = useState(false);
  const [enlarged, setEnlarged] = useState(false);
  const photo = API.getImageUrl(item.filename);
  const title = tx(item.description) || item.category || "Unnamed item";

  const submit = (e) => {
    e.preventDefault();
    onConfirm(item, byCode ? { code } : { name: name.trim(), roll: roll.trim() });
  };

  return (
    <div className="animate-slide-up">
      <PageBanner scene="guard-handover" title={waiting ? t("giveItem") : item.status === "disputed" ? t("resolveDispute") : t("handOver")} line={t(byCode ? "giveItemLine" : "handOverLine")} onBack={onBack} backLabel={t("back")} />
      <div className={`handover ${roomy ? "with-checks" : ""}`}>
        <div className={`card handover-item ${waiting ? "is-waiting" : ""}`}>
          <button type="button" aria-label={t("enlargePhoto")} onClick={() => setEnlarged(true)}>
            <img src={photo} alt="" onError={(e) => { e.target.onerror = null; e.target.src = "/placeholder.svg"; }} />
          </button>
          <h3>{title}</h3>
          {waiting
            ? <p>{t("forPerson")} <strong>{item.claimed_by_name}</strong><br />{item.claimed_by}</p>
            : <p>{formatLocation(item.location) || "Campus"} · {item.category || "Others"}</p>}
          {item.kept_at && <p className="handover-place"><PinIcon size={16} />{item.kept_at}</p>}
          {waiting && item.ready_claim_id && !roomy && <button type="button" className="case-link" onClick={() => onSeeAnswers(item)}>{t("seeAnswers")}</button>}
        </div>
        <Form className="card handover-form" onSubmit={submit}>
          {byCode ? (
            <div className="handover-code">
              <h3>{t("askCode")}</h3>
              <CodeInput value={code} onChange={setCode} label={t("askCode")} />
              <FieldNote name="pickup_code">{t("codeNote")}</FieldNote>
              {canUseCamera && <button type="button" className="soft-btn scan-btn" onClick={() => setScanning(true)}><QrIcon size={18} />{t("scanCode")}</button>}
            </div>
          ) : <>
          <h3>{t("whoCollects")}</h3>
          <label>{t("studentName")}
            <input type="text" autoComplete="off" value={name} onChange={(e) => setName(e.target.value)} placeholder={t("studentNameHint")} name="student_name" required />
            <FieldNote name="student_name">{t("studentNameNote")}</FieldNote>
          </label>
          <label>{t("rollNumber")}
            <input type="text" autoComplete="off" value={roll} onChange={(e) => setRoll(e.target.value)} placeholder="E.g., 2023504" name="roll_number" required />
            <FieldNote name="roll_number">{t("rollNumberNote")}</FieldNote>
          </label>
          <label className="handover-check">
            <input type="checkbox" name="id_checked" checked={idChecked} onChange={(e) => setIdChecked(e.target.checked)} required />
            <span>{t("idVerifiedCheck")}</span>
          </label>
          <FieldNote name="id_checked">{t("idCheckedNote")}</FieldNote>
          </>}
          <SubmitButton className="btn-primary" disabled={busy}>
            {busy ? <i className="fas fa-circle-notch fa-spin"></i> : <CheckCircleIcon size={19} />}{t("confirmHandover")}
          </SubmitButton>
          {waiting && (
            <div className="handover-more">
              <button type="button" className="line-btn" onClick={() => setByCode(!byCode)}>{t(byCode ? "noCode" : "useCode")}</button>
              <button type="button" className="line-btn is-danger" disabled={busy} onClick={() => setAsking(true)}>{t("putBack")}</button>
            </div>
          )}
        </Form>
        {roomy && <HandOverChecks item={item} claims={claims} />}
      </div>
      {asking && (
        <ConfirmModal title={t("putBackAsk")} message={t("putBackNote")} confirmLabel={t("putBack")}
          onCancel={() => closeSmoothly(".modal-overlay", () => setAsking(false))} onConfirm={() => { setAsking(false); onPutBack(item); }} />
      )}
      {scanning && <CameraView hint={t("scanHint")} onScan={onScan} onClose={() => setScanning(false)}><p>{t("scanType")}</p></CameraView>}
      {enlarged && <ImageLightbox src={photo} onClose={() => setEnlarged(false)} />}
    </div>
  );
}
