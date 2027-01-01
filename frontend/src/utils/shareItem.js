const whatOf = (item) => (item.category && item.category !== "Others" ? item.category : "");

// The words and the link that go with a lost item
export const lostText = (item) => ({
  text: `Lost on campus: ${item.item_name || item.description || whatOf(item) || "an item"}. Have you seen it?`,
  url: `${window.location.origin}/item/${encodeURIComponent(item.filename)}`,
});

// Shares a link to an item, through the phone's own share window where there is one. Only people
// who sign in can open it, and found items stay blurred for them. Returns "copied" if it was copied.
export default async function shareItem(item) {
  const lost = item.status === "lost";
  const what = whatOf(item);
  const { url, ...words } = lostText(item);
  const text = lost ? words.text : `Found on campus${what ? ` (${what})` : ""}. Is it yours?`;
  if (navigator.share) {
    try {
      await navigator.share({ title: "404 Found", text, url });
      return "shared";
    } catch (err) {
      if (err.name === "AbortError") return "cancelled";
    }
  }
  await navigator.clipboard.writeText(`${text} ${url}`);
  return "copied";
}
