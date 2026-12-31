import { createContext, useContext, useState, useCallback, useRef } from "react";
import API from "../api/apiClient";

const DICTIONARY = {
  en: {
    guardTitle: "Security Staff Panel",
    guardSubtitle: "Campus Gate Inventory & Verified Handover",
    held: "Held",
    claimed: "Claimed",
    inventory: "Inventory",
    intake: "Intake",
    logs: "Logs",
    disputes: "Disputes",
    chat: "Chat",
    signOut: "Sign Out",
    securityStaff: "Security Staff",
    guardPanel: "Guard Panel",
    currentInventory: "Current Inventory",
    searchPlaceholder: "Search by item, description, or location...",
    allCategories: "All Categories",
    allLocations: "All Locations",
    emptyInventoryTitle: "Empty Gate Inventory",
    emptyInventoryDesc: "No items held at any campus gates currently. Newly reported items will appear here.",
    colItemDesc: "Item & Description",
    colCategory: "Category",
    colLocation: "Location",
    colDateAdded: "Date Added",
    colStatus: "Status",
    colAction: "Action",
    processClaim: "Process Claim",
    claimsDisputesTitle: "Claims & Disputes",
    claimsDisputesSubtitle: "Verify ownership claims and resolve disputed items at the Security Desk.",
    flaggedDisputes: "Flagged Disputes",
    noOpenDisputes: "No open disputes right now.",
    resolveDispute: "Resolve Dispute",
    claimVerifications: "Ownership Claim Verifications",
    noClaimsYet: "No ownership claims submitted yet.",
    approveOrReject: "Approve or reject?",
    approveClaim: "Approve Claim",
    rejectClaim: "Reject Claim",
    handoverTitle: "Verified Claim Handover",
    handoverSubtitle: "Please inspect claimant ID before releasing",
    claimantName: "Claimant Name *",
    claimantRoll: "Roll No / Campus ID *",
    idVerifiedCheck: "I have physically checked the claimant's IIITD ID Card and verified ownership.",
    confirmHandover: "Confirm & Release Item",
    chatTitle: "Chat & Support",
    chatSubtitleGuard: "Security Guard desk and direct guard support conversations.",
    selectConversation: "Select a conversation",
    selectConversationHint: "Choose a chat from the left list or click New Chat to start messaging.",
    typeMessage: "Type a message...",
    translating: "Translating to Hinglish...",
  },
  hinglish: {
    guardTitle: "Security Staff Panel",
    guardSubtitle: "Gate par rakhe items aur Handover Control",
    held: "Held / Jama",
    claimed: "Claimed",
    inventory: "Items List",
    intake: "Add Item",
    logs: "Activity Logs",
    disputes: "Claims & Disputes",
    chat: "Chat",
    signOut: "Sign Out",
    securityStaff: "Security Guard",
    guardPanel: "Guard Panel",
    currentInventory: "Abhi Held Items",
    searchPlaceholder: "Item, description, ya location search karein...",
    allCategories: "All Categories",
    allLocations: "All Locations",
    emptyInventoryTitle: "Abhi Koi Item Held Nahi Hai",
    emptyInventoryDesc: "Campus gate par abhi koi item jama nahi hai. Naye items yahan dikhenge.",
    colItemDesc: "Item & Description",
    colCategory: "Category",
    colLocation: "Location",
    colDateAdded: "Date Added",
    colStatus: "Status",
    colAction: "Action",
    processClaim: "Claim Verify Karein",
    claimsDisputesTitle: "Claims & Disputes",
    claimsDisputesSubtitle: "Ownership verify karein aur disputed items resolve karein.",
    flaggedDisputes: "Flagged Disputes",
    noOpenDisputes: "Abhi koi pending dispute nahi hai.",
    resolveDispute: "Dispute Resolve Karein",
    claimVerifications: "Ownership Verifications",
    noClaimsYet: "Abhi koi claim request nahi aayi hai.",
    approveOrReject: "Approve ya Reject karein?",
    approveClaim: "Claim Approve Karein",
    rejectClaim: "Claim Reject Karein",
    handoverTitle: "Claim Handover Verify Karein",
    handoverSubtitle: "Item handover karne se pehle student ka ID card zaroor check karein",
    claimantName: "Claimant ka Name *",
    claimantRoll: "Roll Number / ID *",
    idVerifiedCheck: "Maine IIITD ID card check kar liya hai aur ownership verify ho gayi hai.",
    confirmHandover: "Confirm & Handover Karein",
    chatTitle: "Chat & Support",
    chatSubtitleGuard: "Security Guard desk aur students ke saath direct chat.",
    selectConversation: "Chat select karein",
    selectConversationHint: "Left side se koi chat select karein ya New Chat par click karein.",
    typeMessage: "Message type karein...",
    translating: "Hinglish mein convert ho raha hai...",
  },
};

const LanguageContext = createContext(null);

export function LanguageProvider({ children }) {
  const [lang, setLangState] = useState(() => {
    try {
      return localStorage.getItem("app_lang") === "hinglish" ? "hinglish" : "en";
    } catch {
      return "en";
    }
  });
  const [translatedMap, setTranslatedMap] = useState({});
  const [translating, setTranslating] = useState(false);
  const inFlightRef = useRef(new Set());

  const setLang = useCallback((next) => {
    const val = next === "hinglish" ? "hinglish" : "en";
    setLangState(val);
    try {
      localStorage.setItem("app_lang", val);
    } catch {}
  }, []);

  const toggleLang = useCallback(() => {
    setLang(lang === "hinglish" ? "en" : "hinglish");
  }, [lang, setLang]);

  const t = useCallback(
    (key) => DICTIONARY[lang]?.[key] || DICTIONARY.en[key] || key,
    [lang]
  );

  const translateBatch = useCallback(
    async (texts) => {
      if (lang !== "hinglish" || !Array.isArray(texts) || texts.length === 0) return;
      const missing = Array.from(
        new Set(
          texts
            .map((s) => (s || "").trim())
            .filter((s) => s && !translatedMap[s] && !inFlightRef.current.has(s))
        )
      );
      if (missing.length === 0) return;

      missing.forEach((s) => inFlightRef.current.add(s));
      setTranslating(true);
      try {
        const res = await API.translateTexts(missing, "hinglish");
        const arr = res?.translations || missing;
        setTranslatedMap((prev) => {
          const next = { ...prev };
          missing.forEach((orig, idx) => {
            next[orig] = arr[idx] || orig;
          });
          return next;
        });
      } catch {
      } finally {
        missing.forEach((s) => inFlightRef.current.delete(s));
        setTranslating(false);
      }
    },
    [lang, translatedMap]
  );

  const tx = useCallback(
    (text) => {
      const clean = (text || "").trim();
      if (!clean || lang !== "hinglish") return text;
      return translatedMap[clean] || text;
    },
    [lang, translatedMap]
  );

  return (
    <LanguageContext.Provider
      value={{ lang, setLang, toggleLang, t, tx, translateBatch, translating }}
    >
      {children}
    </LanguageContext.Provider>
  );
}

export function useLanguage() {
  return useContext(LanguageContext);
}

export function LanguageToggle({ compact = false }) {
  const { lang, setLang, translating } = useLanguage();
  return (
    <div
      style={{
        display: "inline-flex",
        alignItems: "center",
        gap: 2,
        padding: 3,
        borderRadius: 999,
        background: "#f1f5f9",
        border: "1px solid #e2e8f0",
      }}
      data-tooltip="Switch between English & Hinglish"
      aria-label="Switch interface & text between English and Hinglish"
    >
      <button
        type="button"
        onClick={() => setLang("en")}
        style={{
          padding: compact ? "4px 9px" : "5px 11px",
          borderRadius: 999,
          border: "none",
          fontSize: "0.72rem",
          fontWeight: 700,
          cursor: "pointer",
          background: lang === "en" ? "#047857" : "transparent",
          color: lang === "en" ? "#ffffff" : "#475569",
          transition: "all 150ms ease",
        }}
      >
        EN
      </button>
      <button
        type="button"
        onClick={() => setLang("hinglish")}
        style={{
          padding: compact ? "4px 9px" : "5px 11px",
          borderRadius: 999,
          border: "none",
          fontSize: "0.72rem",
          fontWeight: 700,
          cursor: "pointer",
          background: lang === "hinglish" ? "#047857" : "transparent",
          color: lang === "hinglish" ? "#ffffff" : "#475569",
          transition: "all 150ms ease",
          display: "inline-flex",
          alignItems: "center",
          gap: 5,
        }}
      >
        {translating && lang === "hinglish" && (
          <i className="fas fa-circle-notch fa-spin" style={{ fontSize: "0.65rem" }}></i>
        )}
        Hinglish
      </button>
    </div>
  );
}
