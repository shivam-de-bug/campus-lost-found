import { claimAnswers, isAnswered } from "../utils/claimStatus";

const same = (text) => text;

// The ownership questions with the claimant's answers, for staff.
export default function ClaimAnswers({ claim, translate = same }) {
  const pairs = claimAnswers(claim);
  if (pairs.length === 0) return null;
  const answered = isAnswered(claim);
  const hasExpected = answered && pairs.some((pair) => pair.expected);
  return (
    <div className="claim-answers">
      {!answered && (
        <p>{claim.claimant_name || "The claimant"} opened these questions but hasn&apos;t sent any answers.</p>
      )}
      <ol>
        {pairs.map((pair, i) => (
          <li key={i}>
            {translate(pair.q)}
            {answered && (
              <div>
                <p><span>Student said</span>{pair.a ? translate(pair.a) : "No answer"}</p>
                {hasExpected && (
                  <p className="claim-expected"><span>AI expected</span>{pair.expected ? translate(pair.expected) : "AI couldn't tell the right answer"}</p>
                )}
              </div>
            )}
          </li>
        ))}
      </ol>
    </div>
  );
}
