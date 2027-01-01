import { useState } from "react";
import API from "../../api/apiClient";
import ClaimAnswers from "../ClaimAnswers";
import ImageLightbox from "../ImageLightbox";
import PageBanner from "../PageBanner";
import { useLanguage } from "../LanguageContext";
import { useBackCloses } from "../../utils/back";
import useWide from "../../utils/useWide";
import { GavelIcon, InfoIcon, MessageIcon, ShieldCheckIcon } from "../Icons";
import { aiVerdict, failedClaims, isAnswered, isPending, itemName, VERDICT_KEYS } from "../../utils/claimStatus";
import { formatLocation } from "../../utils/formatLocation";

const photoFailed = (e) => { e.target.onerror = null; e.target.src = "/placeholder.svg"; };

// Ownership claims and disputed items: the list, with the open case beside it (its own screen on phones).
// Admins only look (viewOnly) and can write to the student. Guards decide.
export default function Claims({ items, claims, busy, only, initialTab = "waiting", viewOnly = false, onMessage, onShowAll, onDecide, onResolve, onOpenItem }) {
  const { t, tx } = useLanguage();
  const [tab, setTab] = useState(initialTab);
  const [openId, setOpenId] = useState(null);
  const [lightbox, setLightbox] = useState(null);
  const phone = !useWide(); // an open case takes the list's place
  const itemOf = (filename) => items.find((i) => i.filename === filename);

  const claimCase = (c) => ({ id: `claim-${c.id}`, claim: c, item: itemOf(c.item_filename), filename: c.item_filename });
  const groups = {
    waiting: claims.filter((c) => isPending(c) && isAnswered(c)).map(claimCase),
    disputes: items.filter((i) => i.status === "disputed").map((i) => ({ id: `item-${i.filename}`, item: i, filename: i.filename })),
    unanswered: claims.filter((c) => isPending(c) && !isAnswered(c)).map(claimCase),
    decided: claims.filter((c) => !isPending(c)).map(claimCase),
  };
  const shown = groups[tab].filter((c) => !only || c.filename === only);
  const chosen = shown.find((c) => c.id === openId);
  const open = chosen || shown[0]; // laptops always have a case open beside the list
  useBackCloses(() => setOpenId(null), Boolean(phone && chosen));
  const back = phone && chosen ? { onBack: () => setOpenId(null), backLabel: t("back") } : {};

  const verdict = (c) => <span style={{ color: aiVerdict(c).color }}>{t(isAnswered(c) ? VERDICT_KEYS[c.recommendation] : "notAnswered")}</span>;
  const decision = (c) => t({ rejected: "rejected", not_collected: "notCollected" }[c.admin_decision] || "approved");

  return (
    <div className="animate-slide-up">
      {viewOnly
        ? <PageBanner scene="admin-claims" title="Claims" {...back} />
        : <PageBanner scene="guard-claims" title={t("claims")} line={t("claimsLine")} {...back} />}
      <div className={`cases ${chosen ? "has-chosen" : ""}`}>
        <div className="case-list">
          <div className="pill-row">
            {Object.keys(groups).map((id) => (
              <button key={id} type="button" className="pill" aria-pressed={tab === id && !only} onClick={() => { setTab(id); setOpenId(null); onShowAll?.(); }}>
                {t(`tab_${id}`)} ({groups[id].length})
              </button>
            ))}
          </div>
          {only && (
            <div className="section-line">
              <h3>{t("claimsFor")} {tx(itemName(items, only))}</h3>
              <button type="button" onClick={onShowAll}>{t("showAll")}</button>
            </div>
          )}
          {shown.length === 0 ? (
            <div className="alerts-empty"><ShieldCheckIcon size={28} /><p>{t(`none_${tab}`)}</p></div>
          ) : (
            <ul>
              {shown.map((c) => (
                <li key={c.id}>
                  <button type="button" className="case-card" aria-current={c === open ? "true" : undefined} onClick={() => setOpenId(c.id)}>
                    <img src={API.getImageUrl(c.filename)} alt="" onError={photoFailed} />
                    <span>
                      <strong>{c.claim ? c.claim.claimant_name || c.claim.claimant_email : tx(c.item.description) || "Unnamed item"}</strong>
                      <span>{c.claim ? tx(itemName(items, c.filename)) : `${formatLocation(c.item.location)} · ${c.item.category || "Others"}`}</span>
                      <span className="case-state">{c.claim ? <>{verdict(c.claim)}{tab === "decided" && ` · ${decision(c.claim)}`}</> : <span className="is-dispute">{t("disputed")}</span>}</span>
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>

        {open && (
          <section key={open.id} className="card case-open">
            <div className="case-item">
              <button type="button" aria-label={t("enlargePhoto")} onClick={() => setLightbox(API.getImageUrl(open.filename))}>
                <img src={API.getImageUrl(open.filename)} alt="" onError={photoFailed} />
              </button>
              <div>
                <h3>{tx(itemName(items, open.filename))}</h3>
                {open.item && <p>{formatLocation(open.item.location) || "Campus"} · {open.item.category || "Others"}</p>}
                {open.item && <button type="button" className="case-link" onClick={() => onOpenItem(open.item)}>{t("itemDetails")}</button>}
              </div>
            </div>
            {open.claim ? (
              <>
                <p className="case-who">{t("claimedBy")} <strong>{open.claim.claimant_name}</strong><br />{open.claim.claimant_email}</p>
                {isPending(open.claim) && failedClaims(claims, open.claim) > 0 && (
                  <p className="case-warning"><InfoIcon size={17} /><span>{t("manyFailed").replace("{n}", failedClaims(claims, open.claim))}</span></p>
                )}
                <p className="case-verdict">{verdict(open.claim)}{!isPending(open.claim) && <> · {t("guardDecision")}: <strong>{decision(open.claim)}</strong></>}</p>
                {open.claim.owner_confirmed != null && <p className="case-photo">{t(open.claim.owner_confirmed ? "photoIsTheirs" : "photoNotTheirs")}</p>}
                <ClaimAnswers claim={open.claim} translate={tx} />
                {viewOnly && open.claim.reasoning && <p className="case-who"><strong>AI's reason:</strong> {open.claim.reasoning}</p>}
                {isPending(open.claim) && !viewOnly && (
                  <div className="case-buttons">
                    <button type="button" className="btn-primary" disabled={busy} onClick={() => onDecide(open.claim.id, "approved")}>{t("approveClaim")}</button>
                    <button type="button" className="line-btn is-danger" disabled={busy} onClick={() => onDecide(open.claim.id, "rejected")}>{t("rejectClaim")}</button>
                  </div>
                )}
              </>
            ) : (
              <>
                <p className="case-who">{viewOnly ? "The ownership of this item is in question. A guard checks who the owner is and hands it over." : t("disputeHelp")}</p>
                {open.item.claimed_by_name && <p className="case-who">{t("givenTo")} <strong>{open.item.claimed_by_name}</strong> ({open.item.claimed_by || "N/A"})</p>}
                {viewOnly
                  ? <p className="case-who">Reported by {open.item.reported_by || "anonymous"}</p>
                  : <div className="case-buttons"><button type="button" className="btn-primary" onClick={() => onResolve(open.item)}><GavelIcon size={18} />{t("resolveDispute")}</button></div>}
              </>
            )}
            {viewOnly && (
              <div className="case-buttons is-view">
                {open.claim && isPending(open.claim) && <p>A guard approves or rejects this claim at the desk.</p>}
                {(open.claim?.claimant_email || open.item?.reported_by || "").includes("@") && (
                  <button type="button" className="soft-btn" onClick={() => onMessage(open.claim ? { email: open.claim.claimant_email, name: open.claim.claimant_name } : { email: open.item.reported_by })}>
                    <MessageIcon size={17} />Message {open.claim ? open.claim.claimant_name : "the reporter"}
                  </button>
                )}
              </div>
            )}
          </section>
        )}
      </div>
      {lightbox && <ImageLightbox src={lightbox} onClose={() => setLightbox(null)} />}
    </div>
  );
}
