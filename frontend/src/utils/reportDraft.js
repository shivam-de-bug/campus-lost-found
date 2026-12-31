// What was typed in a report that is not sent yet, kept in this browser until it is sent,
// cancelled or the person signs out. Photos cannot be kept.
const PREFIX = "report_draft_";
const keyFor = (email, type) => `${PREFIX}${type}_${email}`;

export const readDraft = (email, type) => {
  try { return JSON.parse(localStorage.getItem(keyFor(email, type))); } catch { return null; }
};

export const writeDraft = (email, type, words) => {
  try {
    if (words) localStorage.setItem(keyFor(email, type), JSON.stringify(words));
    else localStorage.removeItem(keyFor(email, type));
  } catch { /* the form works without it */ }
};

export const forgetDrafts = () => {
  try {
    Object.keys(localStorage).filter((k) => k.startsWith(PREFIX)).forEach((k) => localStorage.removeItem(k));
  } catch { /* nothing was kept */ }
};
