// Shares a link to an item, through the phone's own share window where there is one. Only people
// who sign in can open it, and found items stay blurred for them. Returns "copied" if it was copied.
export default async function shareItem(item) {
  const lost = item.status === "lost";
  const what = item.category && item.category !== "Others" ? item.category : "";
  const text = lost
    ? `Lost on campus: ${item.item_name || item.description || what || "an item"}. Have you seen it?`
    : `Found on campus${what ? ` (${what})` : ""}. Is it yours?`;
  const url = `${window.location.origin}/item/${encodeURIComponent(item.filename)}`;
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
