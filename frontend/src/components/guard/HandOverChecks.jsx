import ClaimAnswers from "../ClaimAnswers";
import { useLanguage } from "../LanguageContext";
import { aiVerdict, isAnswered, VERDICT_KEYS } from "../../utils/claimStatus";
import { formatDay } from "../../utils/deskTime";

// Beside the hand-over form on laptops: what helps a guard see that this is the owner.
export default function HandOverChecks({ item, claims }) {
  const { t, tx } = useLanguage();
  const approved = item.status === "ready" && claims.find((c) => c.id === item.ready_claim_id);
  const facts = [
    item.timestamp && [t("reportedOn"), formatDay(item.timestamp)],
    [t("reportedBy"), item.reported_by || "anonymous"],
    item.hidden_detail && [t("privateDetail"), tx(item.hidden_detail)],
  ].filter(Boolean);

  return (
    <section className="card handover-checks">
      <h3>{t("checkFirst")}</h3>
      <dl className="details-facts">
        {facts.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
      </dl>
      {approved ? (
        <>
          <h4>{t("theirAnswers")}</h4>
          <ClaimAnswers claim={approved} translate={tx} />
        </>
      ) : (
        <>
          <h4>{t("claims")}</h4>
          {claims.length === 0 && <p>{t("noClaims")}</p>}
          {claims.map((c) => (
            <details key={c.id} open={claims.length === 1}>
              <summary>
                <strong>{c.claimant_name || c.claimant_email}</strong>
                <span style={{ color: aiVerdict(c).color }}>{t(isAnswered(c) ? VERDICT_KEYS[c.recommendation] : "notAnswered")}</span>
              </summary>
              <p>{c.claimant_email}</p>
              <ClaimAnswers claim={c} translate={tx} />
            </details>
          ))}
        </>
      )}
    </section>
  );
}
