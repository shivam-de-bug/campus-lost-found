// Bookmarks are kept in this browser, separately for each account
const savedKey = (email) => `saved-items:${email}`;

export const readSaved = (email) => {
  try { return JSON.parse(localStorage.getItem(savedKey(email))) || []; } catch { return []; }
};

export const writeSaved = (email, filenames) => localStorage.setItem(savedKey(email), JSON.stringify(filenames));
