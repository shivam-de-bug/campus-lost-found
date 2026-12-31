const VERDICTS = {
  accept: { label: "AI: PASSED", badge: "badge-success", color: "#059669" },
  reject: { label: "AI: FAILED", badge: "badge-danger", color: "#dc2626" },
  needs_more_review: { label: "AI: NOT SURE", badge: "badge-warning", color: "#b45309" },
};
const NOT_ANSWERED = { label: "NOT ANSWERED", badge: "badge-glass", color: "#5f6b7a" };

// The server keeps "pending" until the claimant sends their answers.
export const isAnswered = (claim) => Boolean(claim.recommendation) && claim.recommendation !== "pending";

export const aiVerdict = (claim) => VERDICTS[claim.recommendation] || NOT_ANSWERED;

// What the claim is for, in words. Items are erased two weeks after handover.
export const itemName = (items, filename) => {
  const item = items.find((i) => i.filename === filename);
  return item ? item.description || item.category || "Unnamed item" : "Item no longer listed";
};

// [{ q, a }], where a is null when there is no answer to show.
export const claimAnswers = (claim) => {
  try {
    const questions = JSON.parse(claim.questions_json || "[]");
    const answers = JSON.parse(claim.answers_json || "[]") || [];
    return questions.map((q, i) => ({ q, a: answers[i] || null }));
  } catch {
    return [];
  }
};
