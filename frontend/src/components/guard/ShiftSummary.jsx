import { useLanguage } from "../LanguageContext";
import { BoxIcon, ChevronRightIcon, ClipboardCheckIcon, CloseIcon, ShieldCheckIcon } from "../Icons";
import { formatDayTime } from "../../utils/deskTime";

// What changed while the guard was away. Nothing at all when nothing did.
export default function ShiftSummary({ since, came, ready, claims, onCame, onReady, onClaims, onClose }) {
  const { t } = useLanguage();
  const lines = [[BoxIcon, came, "shiftCame", onCame], [ClipboardCheckIcon, ready, "shiftReady", onReady], [ShieldCheckIcon, claims, "shiftClaims", onClaims]].filter(([, n]) => n > 0);
  if (lines.length === 0) return null;
  return (
    <section className="card shift" aria-label={t("shiftTitle")}>
      <div className="shift-top">
        <p><strong>{t("shiftTitle")}</strong><span>{formatDayTime(since)}</span></p>
        <button type="button" aria-label={t("shiftClose")} onClick={onClose}><CloseIcon size={17} /></button>
      </div>
      <div className="shift-lines">
        {lines.map(([Icon, n, key, open]) => (
          <button key={key} type="button" onClick={open}><Icon size={18} /><span><b>{n}</b> {t(n === 1 ? `${key}One` : key)}</span><ChevronRightIcon size={16} /></button>
        ))}
      </div>
    </section>
  );
}
