import { claimAnswers, isAnswered } from "../utils/claimStatus";

const same = (text) => text;

// The ownership questions with the claimant's answers, for staff.
export default function ClaimAnswers({ claim, translate = same }) {
  const pairs = claimAnswers(claim);
  if (pairs.length === 0) return null;
  const answered = isAnswered(claim);
  return (
    <div className="claim-answers">
      {!answered && (
        <p>{claim.claimant_name || "The claimant"} opened these questions but hasn&apos;t sent any answers.</p>
      )}
      <ol>
        {pairs.map((pair, i) => (
          <li key={i}>
            {translate(pair.q)}
            {answered && <strong>{pair.a ? translate(pair.a) : "No answer"}</strong>}
          </li>
        ))}
      </ol>
    </div>
  );
}
