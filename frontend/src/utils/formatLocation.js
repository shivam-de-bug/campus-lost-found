const SMALL = new Set(["old", "new", "the", "of", "and", "in", "at", "on", "by", "to", "bus", "lab", "gym"]);

// Display-only tidy-up for stored location strings, which are often typed in lowercase.
// Words that look like codes (short, or containing a digit) are uppercased:
// "c101 lhc" -> "C101 LHC", "main gate" -> "Main Gate", "hotel" -> "Hotel".
// Text with capitals of its own keeps them: "Old Academic Block" stays as it is. Stored values are not changed.
export function formatLocation(raw) {
  const text = (raw || "").trim();
  if (!text) return "";
  const ownCapitals = /[a-z]/.test(text) && /[A-Z]/.test(text);
  return text
    .split(/\s+/)
    .map((word) => {
      const plain = word.toLowerCase();
      if (/^\d+(st|nd|rd|th)\b/.test(plain)) return plain;
      if (!ownCapitals && !SMALL.has(plain) && (/\d/.test(word) || word.length <= 3)) return word.toUpperCase();
      return word.charAt(0).toUpperCase() + (ownCapitals ? word.slice(1) : plain.slice(1));
    })
    .join(" ");
}
