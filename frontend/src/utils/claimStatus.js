const VERDICTS = {
  accept: { label: "AI: PASSED", badge: "badge-success", color: "#059669" },
  reject: { label: "AI: FAILED", badge: "badge-danger", color: "#dc2626" },
  needs_more_review: { label: "AI: NOT SURE", badge: "badge-warning", color: "#b45309" },
};
// The same in the guards' chosen language (LanguageContext)
export const VERDICT_KEYS = { accept: "aiPassed", reject: "aiFailed", needs_more_review: "aiNotSure" };
const NOT_ANSWERED = { label: "NOT ANSWERED", badge: "badge-glass", color: "#5f6b7a" };

// The server keeps "pending" until the claimant sends their answers.
export const isAnswered = (claim) => Boolean(claim.recommendation) && claim.recommendation !== "pending";

export const isPending = (claim) => !claim.admin_decision || claim.admin_decision === "pending";

export const aiVerdict = (claim) => VERDICTS[claim.recommendation] || NOT_ANSWERED;

// What the claim is for, in words. Items are erased two weeks after handover.
export const itemName = (items, filename) => {
  const item = items.find((i) => i.filename === filename);
  return item ? item.description || item.category || "Unnamed item" : "Item no longer listed";
};

// [{ q, a, expected }], each null when there is nothing to show. "expected" is what the AI looked for.
export const claimAnswers = (claim) => {
  try {
    const questions = JSON.parse(claim.questions_json || "[]");
    const answers = JSON.parse(claim.answers_json || "[]") || [];
    const expected = JSON.parse(claim.expected_answers_json || "[]") || [];
    return questions.map((q, i) => ({ q, a: answers[i] || null, expected: expected[i] || null }));
  } catch {
    return [];
  }
};
