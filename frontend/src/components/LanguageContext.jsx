import { createContext, useContext, useState, useCallback, useRef } from "react";
import API from "../api/apiClient";

const DICTIONARY = {
  en: {
    typeMessage: "Type a message...",
    desk: "Desk",
    itemsHeld: "items held",
    itemsHandedOver: "handed over",
    addItem: "Add item",
    addItemShort: "Add item",
    addItemLine: "Log a found item, or a lost one someone reports here",
    addFoundItem: "Add found item",
    claims: "Claims",
    claimsLine: "Decide who gets the item",
    handedOver: "Handed over",
    handedOverLine: "Items already given back to their owners",
    filters: "Filters",
    searchDesk: "Search item or place",
    searchHandedOver: "Search item, place or owner",
    allCategories: "All categories",
    allLocations: "All places",
    nothingMatches: "Nothing matches your search",
    emptyDesk: "No items at the desk right now",
    nothingHandedOver: "Nothing handed over yet",
    contact: "Contact",
    review: "Review claims",
    claimWaiting: "claim waiting",
    claimsWaiting: "claims waiting",
    removedIn: "Will be removed in {n} days",
    removedTomorrow: "Will be removed in 1 day",
    alerts: "Alerts",
    removedSoon: "Due to be removed",
    handOver: "Hand over",
    atDesk: "At the desk",
    saved: "Saved",
    noneSaved: "Nothing saved yet",
    newItems: "New",
    notHandedIn: "Not handed in",
    received: "Received",
    ownerWaiting: "Owner waiting:",
    noneComing: "Everything reported has been handed in",
    shiftTitle: "Since you were last here",
    shiftClose: "Hide this",
    shiftCame: "items came in",
    shiftCameOne: "item came in",
    shiftReady: "ready to collect",
    shiftReadyOne: "ready to collect",
    shiftClaims: "claims to decide",
    shiftClaimsOne: "claim to decide",
    manyFailed: "{n} other claims by this student did not work out in the last 30 days. Check the ID card.",
    undo: "Undo",
    undoLeft: "Undo within {n} minutes",
    undoLeftOne: "Undo within 1 minute",
    undoTitle: "Take this handover back?",
    undoText: "The item goes back to the desk as it was before. We tell the student.",
    undoYes: "Take it back",
    readyToCollect: "Ready to collect",
    noneReady: "No one is waiting to collect an item",
    forPerson: "For",
    keptAt: "Kept at",
    placeNotSet: "Place not set",
    approvedToday: "Approved today",
    waitingDay: "Waiting 1 day",
    waitingDays: "Waiting {n} days",
    give: "Give",
    giveItem: "Give item",
    giveItemLine: "The code shows that this is the approved student",
    askCode: "Ask the student for the code",
    codeNote: "Enter all 4 numbers",
    scanCode: "Scan code",
    scanHint: "Point the camera at the student's QR code",
    scanOther: "That is not a 404 Found pickup code",
    scanNotReady: "No item is waiting for this code",
    scanType: "You can also close this and type the 4 numbers.",
    scanTypeDesk: "You can also open the item under Ready to collect and type the 4 numbers.",
    noCode: "No code? Check their ID card",
    useCode: "Use the code instead",
    seeAnswers: "See their answers",
    checkFirst: "Check before you give it",
    reportedOn: "Reported on",
    reportedBy: "Reported by",
    privateDetail: "Private detail",
    theirAnswers: "Their answers",
    noClaims: "No one has claimed this item on the site.",
    putBack: "Put back at the desk",
    putBackAsk: "Put it back at the desk?",
    putBackNote: "The code stops working and others can claim the item again. We tell the student.",
    notCollected: "Not collected",
    handOverLine: "Check the ID card before you give the item",
    back: "Back",
    enlargePhoto: "Enlarge the photo",
    whoCollects: "Who is collecting it?",
    studentName: "Student name",
    studentNameHint: "Full name",
    studentNameNote: "Enter the student's name",
    rollNumberNote: "Enter the roll number",
    idCheckedNote: "Check the ID card, then tick this",
    rollNumber: "Roll number",
    idVerifiedCheck: "I have checked the student's ID card and the details are correct.",
    confirmHandover: "Confirm handover",
    givenTo: "Given to",
    by: "by",
    foundAt: "Found at",
    last7: "Last 7 days",
    last30: "Last 30 days",
    last90: "Last 90 days",
    language: "Language",
    languageLine: "For all your pages and chats",
    allTime: "All time",
    tab_waiting: "Waiting",
    tab_disputes: "Disputes",
    tab_unanswered: "Not answered",
    none_unanswered: "Everyone has answered their questions",
    tab_decided: "Decided",
    none_waiting: "No claims waiting",
    none_disputes: "No open disputes",
    none_decided: "No decided claims yet",
    claimsFor: "Claims for",
    showAll: "Show all",
    aiPassed: "AI: passed",
    aiFailed: "AI: failed",
    aiNotSure: "AI: not sure",
    notAnswered: "Not answered yet",
    approved: "Approved",
    rejected: "Rejected",
    disputed: "Disputed",
    guardDecision: "Decision",
    itemDetails: "Item details",
    claimedBy: "Claimed by",
    disputeHelp: "More than one person says this is theirs, or a handover was questioned. Check who the owner is, then hand it over.",
    photoIsTheirs: "Saw the photo and said it is theirs",
    photoNotTheirs: "Saw the photo and said it is not theirs",
    approveClaim: "Approve claim",
    rejectClaim: "Reject",
    resolveDispute: "Resolve dispute",
    viewProfile: "View profile",
    campusMap: "Campus Map",
    quickReplies: "Quick replies",
    replyDesk: "It is at the desk",
    replyId: "Please bring your college ID",
    replyNotYet: "We don't have it yet",
    replyWhich: "Which item do you mean?",
    collapseMenu: "Collapse sidebar",
    expandMenu: "Expand sidebar",
    signOut: "Sign out",
    securityStaff: "Security staff",
    chat: "Chat",
    chatSubtitleGuard: "Messages with students and the security desk",
  },
  hinglish: {
    language: "Bhasha",
    languageLine: "Aapke sabhi pages aur chats ke liye",
    progress_report: "Report bhej rahe hain",
    progress_batch: "Items add kar rahe hain",
    progress_readPhoto: "Photo dekh rahe hain",
    progress_sendPhoto: "Photo bhej rahe hain",
    progressWait: "Jab tak yeh poora na ho, isi page par rahein.",
    progressSlow: "Isme zyada time lag raha hai.",
    progressHide: "Wait karna band karein",
    typeMessage: "Message type karein...",
    desk: "Desk",
    itemsHeld: "items jama hain",
    itemsHandedOver: "de diye gaye",
    addItem: "Item add karein",
    addItemShort: "Add karein",
    addItemLine: "Mila hua item ya kisi ka khoya hua item yahan likhein",
    addFoundItem: "Mila hua item add karein",
    claims: "Claims",
    claimsLine: "Item kisko dena hai, yahan decide karein",
    handedOver: "De diye gaye",
    handedOverLine: "Jo items owner ko wapas mil chuke hain",
    filters: "Filters",
    searchDesk: "Item ya jagah search karein",
    searchHandedOver: "Item, jagah ya owner search karein",
    allCategories: "Sabhi categories",
    allLocations: "Sabhi jagah",
    nothingMatches: "Is search se kuch nahi mila",
    emptyDesk: "Abhi desk par koi item nahi hai",
    nothingHandedOver: "Abhi tak kuch nahi diya gaya",
    contact: "Contact",
    review: "Claims dekhein",
    claimWaiting: "claim baaki hai",
    claimsWaiting: "claims baaki hain",
    removedIn: "{n} din mein hat jayega",
    removedTomorrow: "1 din mein hat jayega",
    alerts: "Alerts",
    removedSoon: "Jaldi hat jayega",
    handOver: "Item dein",
    atDesk: "Desk par",
    saved: "Save kiye hue",
    noneSaved: "Abhi kuch save nahi kiya",
    newItems: "Naye",
    notHandedIn: "Jama nahi hua",
    received: "Mil gaya",
    ownerWaiting: "Owner intezaar mein:",
    noneComing: "Sab items jama ho chuke hain",
    shiftTitle: "Aapke pichhli baar aane ke baad",
    shiftClose: "Isse hatayein",
    shiftCame: "items aaye",
    shiftCameOne: "item aaya",
    shiftReady: "dene ke liye taiyaar",
    shiftReadyOne: "dene ke liye taiyaar",
    shiftClaims: "claims decide karne hain",
    shiftClaimsOne: "claim decide karna hai",
    manyFailed: "Is student ke {n} aur claims pichhle 30 din mein sahi nahi nikle. ID card check karein.",
    undo: "Wapas lein",
    undoLeft: "{n} minute tak wapas le sakte hain",
    undoLeftOne: "1 minute tak wapas le sakte hain",
    undoTitle: "Kya item wapas desk par rakhein?",
    undoText: "Item desk par pehle jaisa ho jayega. Hum student ko bata denge.",
    undoYes: "Wapas lein",
    readyToCollect: "Dene ke liye taiyaar",
    noneReady: "Abhi koi item lene nahi aa raha",
    forPerson: "Kiske liye:",
    keptAt: "Rakha hai:",
    placeNotSet: "Jagah nahi likhi",
    approvedToday: "Aaj approve hua",
    waitingDay: "1 din se baaki",
    waitingDays: "{n} din se baaki",
    give: "Dein",
    giveItem: "Item dein",
    giveItemLine: "Code se pata chalta hai ki yahi sahi student hai",
    askCode: "Student se code poochein",
    codeNote: "Charon number likhein",
    scanCode: "Code scan karein",
    scanHint: "Camera student ke QR code par rakhein",
    scanOther: "Yeh 404 Found ka pickup code nahi hai",
    scanNotReady: "Is code ke liye koi item taiyaar nahi hai",
    scanType: "Aap ise band karke 4 number type bhi kar sakte hain.",
    scanTypeDesk: "Aap Dene ke liye taiyaar mein item khol kar 4 number type bhi kar sakte hain.",
    noCode: "Code nahi hai? ID card check karein",
    useCode: "Code se dein",
    seeAnswers: "Unke jawab dekhein",
    checkFirst: "Item dene se pehle check karein",
    reportedOn: "Report kiya gaya",
    reportedBy: "Kisne report kiya",
    privateDetail: "Private detail",
    theirAnswers: "Unke jawab",
    noClaims: "Site par kisi ne ye item claim nahi kiya hai.",
    putBack: "Wapas desk par rakhein",
    putBackAsk: "Wapas desk par rakhein?",
    putBackNote: "Code kaam nahi karega aur doosre log item claim kar sakenge. Student ko bata diya jayega.",
    notCollected: "Lene nahi aaye",
    handOverLine: "Item dene se pehle ID card check karein",
    back: "Wapas",
    enlargePhoto: "Photo badi karein",
    whoCollects: "Item kaun le raha hai?",
    studentName: "Student ka naam",
    studentNameHint: "Poora naam",
    studentNameNote: "Student ka naam likhein",
    rollNumberNote: "Roll number likhein",
    idCheckedNote: "ID card check karke ise tick karein",
    rollNumber: "Roll number",
    idVerifiedCheck: "Maine student ka ID card check kar liya hai aur details sahi hain.",
    confirmHandover: "Item dena confirm karein",
    givenTo: "Diya gaya:",
    by: "dwara",
    foundAt: "Mila tha:",
    last7: "Pichle 7 din",
    last30: "Pichle 30 din",
    last90: "Pichle 90 din",
    allTime: "Ab tak sab",
    tab_waiting: "Baaki",
    tab_disputes: "Disputes",
    tab_unanswered: "Jawab baaki",
    none_unanswered: "Sab ne jawab de diye hain",
    tab_decided: "Ho chuke",
    none_waiting: "Koi claim baaki nahi hai",
    none_disputes: "Koi dispute nahi hai",
    none_decided: "Abhi tak koi claim decide nahi hua",
    claimsFor: "Claims:",
    showAll: "Sab dekhein",
    aiPassed: "AI: pass",
    aiFailed: "AI: fail",
    aiNotSure: "AI: pakka nahi",
    notAnswered: "Abhi jawab nahi diya",
    approved: "Approved",
    rejected: "Rejected",
    disputed: "Disputed",
    guardDecision: "Decision",
    itemDetails: "Item ki details",
    claimedBy: "Claim kiya:",
    disputeHelp: "Ek se zyada log ise apna bata rahe hain, ya handover par sawaal hai. Pehle sahi owner check karein, phir item dein.",
    photoIsTheirs: "Photo dekhkar kaha ki item unka hai",
    photoNotTheirs: "Photo dekhkar kaha ki item unka nahi hai",
    approveClaim: "Claim approve karein",
    rejectClaim: "Reject karein",
    resolveDispute: "Dispute resolve karein",
    viewProfile: "Profile dekhein",
    campusMap: "Campus Map",
    quickReplies: "Jaldi jawab",
    replyDesk: "Item desk par hai",
    replyId: "College ID lekar aayein",
    replyNotYet: "Abhi hamare paas nahi hai",
    replyWhich: "Aap kaunse item ki baat kar rahe hain?",
    collapseMenu: "Menu chhota karein",
    expandMenu: "Menu bada karein",
    signOut: "Sign out",
    securityStaff: "Security staff",
    chat: "Chat",
    chatSubtitleGuard: "Students aur security desk ke messages",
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

// Keeps a page in English even when Hinglish is chosen
export function EnglishOnly({ children }) {
  const language = useContext(LanguageContext);
  const english = { ...language, lang: "en", t: (key) => DICTIONARY.en[key] || key, tx: (text) => text };
  return <LanguageContext.Provider value={english}>{children}</LanguageContext.Provider>;
}

export function useLanguage() {
  return useContext(LanguageContext);
}

// Only on the profile page
export function LanguageToggle() {
  const { lang, setLang } = useLanguage();
  return (
    <div className="lang-switch">
      {[["en", "English"], ["hinglish", "Hinglish"]].map(([id, label]) => (
        <button key={id} type="button" aria-pressed={lang === id} onClick={() => setLang(id)}>{label}</button>
      ))}
    </div>
  );
}
