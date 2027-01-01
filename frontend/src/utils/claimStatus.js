import { MAIN_DESK } from "./places";
import { comingForMe } from "./handIn";

const VERDICTS = {
  accept: { label: "AI: PASSED", badge: "badge-success", color: "var(--c-green)" },
  reject: { label: "AI: FAILED", badge: "badge-danger", color: "var(--c-red)" },
  needs_more_review: { label: "AI: NOT SURE", badge: "badge-warning", color: "var(--c-amber)" },
};
// The same in the guards' chosen language (LanguageContext)
export const VERDICT_KEYS = { accept: "aiPassed", reject: "aiFailed", needs_more_review: "aiNotSure" };
const NOT_ANSWERED = { label: "NOT ANSWERED", badge: "badge-glass", color: "var(--c-ink-muted)" };

// The server keeps "pending" until the claimant sends their answers.
export const isAnswered = (claim) => Boolean(claim.recommendation) && claim.recommendation !== "pending";

export const isPending = (claim) => !claim.admin_decision || claim.admin_decision === "pending";

export const aiVerdict = (claim) => VERDICTS[claim.recommendation] || NOT_ANSWERED;

// How many other claims of this student did not work out lately, or 0 while that is nothing unusual.
// One they withdrew themselves, because the photo was not their item, does not count.
const MANY = 3;
export const failedClaims = (claims, claim) => {
  const email = (claim.claimant_email || "").toLowerCase();
  const since = Date.now() / 1000 - 30 * 86400;
  const failed = claims.filter((c) => c.id !== claim.id && (c.claimant_email || "").toLowerCase() === email && c.updated_at > since
    && c.owner_confirmed !== 0 && (c.admin_decision === "rejected" || (isPending(c) && c.recommendation === "reject"))).length;
  return failed >= MANY ? failed : 0;
};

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

// A student's own claim: { label, tone, next, action }. "action" goes on with an unfinished one.
const myClaimState = (claim, item) => {
  const desk = `visit the ${MAIN_DESK} with your college ID`;
  if (item?.pickup) return { label: "Ready to collect", tone: "done" };
  if (comingForMe(item)) return { label: "Approved", tone: "done", next: "Its finder hasn't handed it in yet. We'll tell you when you can collect it." };
  if (item?.status === "claimed" && item.claimed_by_me) return { label: "Collected", tone: "done", next: "You have this item back." };
  if (claim.owner_confirmed === 0) return { label: "Not yours", tone: "lost", next: "You said the item in the photo isn't yours." };
  if (claim.admin_decision === "rejected") return { label: "Not approved", tone: "alert", next: `If it is yours, ${desk}.` };
  if (claim.admin_decision === "not_collected") return { label: "Not collected", tone: "alert", next: `It is no longer kept for you. If it is yours, ${desk}.` };
  if (!item) return { label: "Closed", tone: "lost", next: "This item is not on the site any more." };
  const free = (item.status || "held") === "held";
  if (!isAnswered(claim)) {
    return free
      ? { label: "Not finished", tone: "", next: "Answer the questions to send your claim.", action: "Answer questions" }
      : { label: "Not finished", tone: "", next: `Someone else has claimed this item. If it is yours, ${desk}.` };
  }
  if (claim.recommendation === "accept" && claim.owner_confirmed == null && free) {
    return { label: "Check the photo", tone: "", next: "Your answers match. See the photo and tell us if it is yours.", action: "See the photo" };
  }
  if (claim.recommendation === "reject") return { label: "With a guard", tone: "", next: `Your answers didn't match. If it is yours, ${desk}.` };
  return { label: "With a guard", tone: "", next: "A guard is checking your claim. You get an alert when it is decided." };
};

// The latest claim for each item, a sent one before an unfinished one: [{ claim, item, state }]
export const myClaimRows = (claims, items) => {
  const latest = new Map();
  claims.forEach((claim) => { // newest first
    const known = latest.get(claim.item_filename);
    if (!known || (!isAnswered(known) && isAnswered(claim))) latest.set(claim.item_filename, claim);
  });
  return [...latest.values()].map((claim) => {
    const item = items.find((i) => i.filename === claim.item_filename);
    return { claim, item, state: myClaimState(claim, item) };
  }).sort((a, b) => Boolean(b.item?.pickup || b.state.action) - Boolean(a.item?.pickup || a.state.action));
};
