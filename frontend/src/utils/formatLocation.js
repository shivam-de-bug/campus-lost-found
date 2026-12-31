// Display-only tidy-up for stored location strings, which are often typed in lowercase.
// Words that look like codes (short, or containing a digit) are uppercased:
// "c101 lhc" -> "C101 LHC", "main gate" -> "Main Gate", "hotel" -> "Hotel".
// Stored values are not changed.
export function formatLocation(raw) {
  const text = (raw || "").trim();
  if (!text) return "";
  return text
    .split(/\s+/)
    .map((word) => {
      if (/\d/.test(word) || word.length <= 3) return word.toUpperCase();
      return word.charAt(0).toUpperCase() + word.slice(1).toLowerCase();
    })
    .join(" ");
}
