import { useState, useEffect, useLayoutEffect, useRef } from "react";
import API from "../api/apiClient";
import { UNDO_MS, useToast } from "./ToastContext";
import { useLanguage } from "./LanguageContext";
import PageBanner from "./PageBanner";
import ItemRows from "./ItemRows";
import { useBackCloses } from "../utils/back";
import useWide from "../utils/useWide";
import shrinkPhoto from "../utils/shrinkPhoto";
import {
  ArrowLeftIcon, CheckCircleIcon, CheckIcon, ChevronRightIcon, CloseIcon, CopyIcon, ImageIcon, InfoIcon, LockIcon, PencilIcon, PhoneIcon, QuestionIcon, ReplyIcon, SearchIcon, SmileIcon, TrashIcon,
} from "./Icons";

// What an empty chat shows, by the start of its thread id
const EMPTY_CHATS = [
  { prefix: "guard_", title: "Security Support", art: "chat-security", scene: "chat-hills" },
  { prefix: "lost_tip_", title: "Say hello", art: "chat", scene: "campus" },
  { prefix: "", title: "Admin Support", art: "chat-admin", scene: "campus" },
];
// Phone numbers of the desks. The call button appears once a number is filled in.
const DESK_PHONES = { guard_: "", admin_: "" };
const EMOJIS = ["😀", "😂", "🙂", "😅", "😊", "😍", "🤔", "😢", "🙏", "👍", "👎", "👋", "👌", "🎉", "❤️", "✅", "❌", "📍", "🔑", "🎒", "📱", "💻", "🎧", "⌚"];

// Chats already loaded since the page was opened, by account, so they show at once next time
const loaded = { account: "", threads: [], messages: new Map() };
const loadedFor = (account) => {
  if (loaded.account !== account) Object.assign(loaded, { account, threads: [], messages: new Map() });
  return loaded;
};
const rememberThreads = (threads) => { loaded.threads = threads; };
const PRELOAD_CHATS = 6;
const QUICK_REPLIES = ["replyDesk", "replyId", "replyNotYet", "replyWhich"]; // for guards, in LanguageContext
const HOLD_MS = 450; // press and hold on a message for its menu
const HOLD_MOVES = 10; // px; a finger that moves further is scrolling
const COMMON_QUESTIONS = ["Where do I collect my item?", "Has my item been found?", "My claim was not approved"];

const newDraft = (threadId, body, user, role, replyTo) => ({
  id: `sending-${Date.now()}-${Math.random()}`,
  threadId, body, reply_to: replyTo, sending: true, created_at: Date.now() / 1000,
  sender_email: user.email, sender_name: user.name, sender_role: user.role || role,
});

// Opens a message's menu above it when there is no room below, as for the newest message
const placeMenu = (menu) => {
  if (!menu) return;
  const room = menu.closest(".chat-messages-area").getBoundingClientRect().bottom - menu.parentElement.getBoundingClientRect().bottom;
  menu.classList.toggle("opens-up", room < menu.offsetHeight + 12);
};

const goToMessage = (id) => {
  const row = document.getElementById(`message-${id}`);
  row?.scrollIntoView({ behavior: "smooth", block: "center" });
  row?.animate?.([{ background: "rgba(4, 120, 87, 0.28)", borderRadius: "12px" }, { background: "transparent", borderRadius: "12px" }], { duration: 1400 });
};

// Above the typing box: which message is being changed or answered
const AboutMessage = ({ title, text, label, onStop }) => (
  <div className="chat-about">
    <div><strong>{title}</strong><span>{text}</span></div>
    <button type="button" aria-label={label} onClick={onStop}><CloseIcon size={18} /></button>
  </div>
);

// `openWith` is { email, name } of someone to write to straight away (staff only).
// `openItems` is [[item, its status in words]] that a student may ask about, shown on laptops.
export default function CampusChat({ portalRole = "", openWith = null, openItems = [] }) {
  const toast = useToast();
  const { lang, t, tx, translateBatch } = useLanguage();
  const currentUser = API.getCurrentUser() || { email: "anonymous" };
  const effectiveRole = portalRole || currentUser.role || "student";
  const isStaff = effectiveRole === "admin" || effectiveRole === "guard";
  const [mobileChatView, setMobileChatView] = useState("list");
  const cache = loadedFor(`${effectiveRole} ${currentUser.email}`);
  const [chatThreads, setChatThreads] = useState(cache.threads);
  const [threadsReady, setThreadsReady] = useState(cache.threads.length > 0);
  const [activeThread, setActiveThread] = useState(null);
  const [chatMessages, setChatMessages] = useState([]);
  const [loadingChat, setLoadingChat] = useState(false);
  const [outgoing, setOutgoing] = useState([]); // shown right away, until the server has them
  const [chatInput, setChatInput] = useState("");
  const [sendingChat, setSendingChat] = useState(false);
  const [showUserPicker, setShowUserPicker] = useState(false);
  const [platformUsers, setPlatformUsers] = useState([]);
  const [userSearch, setUserSearch] = useState("");

  // Rich WhatsApp features: Image attach, Edit, Delete, Lightbox, Action Menu
  const [attachedFile, setAttachedFile] = useState(null);
  const [attachedPreview, setAttachedPreview] = useState("");
  const [editingMsg, setEditingMsg] = useState(null);
  const [replyingTo, setReplyingTo] = useState(null);
  const [openMenuId, setOpenMenuId] = useState(null);
  const [selected, setSelected] = useState(null); // ids of the picked messages, while several are being picked
  const [deleting, setDeleting] = useState([]); // shown as deleted, can still be undone
  const [removing, setRemoving] = useState([]); // notes of deleted messages, out of view, can still be undone
  const waitingDeletes = useRef(new Set()); // { timer, request }
  const [lightboxUrl, setLightboxUrl] = useState("");
  const seenStorageKey = `chat_seen_${effectiveRole}_${currentUser.email}`;
  const [seenCounts, setSeenCounts] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem(`chat_seen_${effectiveRole}_${currentUser.email}`) || "{}");
    } catch {
      return {};
    }
  });

  const isOwn = (m) => (m.sender_email || "").trim().toLowerCase() === (currentUser.email || "").trim().toLowerCase();
  const laptop = useWide(); // the list and the open chat are side by side
  const lastChatKey = `chat_last_${currentUser.email}`;
  const openedLast = useRef(false);

  const markThreadSeen = (tid, count) => {
    if (!tid) return;
    setSeenCounts((prev) => {
      if ((prev[tid] || 0) >= count) return prev;
      const next = { ...prev, [tid]: count };
      try { localStorage.setItem(seenStorageKey, JSON.stringify(next)); } catch {}
      return next;
    });
  };

  const [showSearch, setShowSearch] = useState(false);
  const [threadSearch, setThreadSearch] = useState("");
  const [showInfo, setShowInfo] = useState(false);
  const [showEmojis, setShowEmojis] = useState(false);
  const inputRef = useRef(null);
  const messagesEndRef = useRef(null);
  const fileInputRef = useRef(null);
  const syncVersionRef = useRef(0);
  const activeThreadRef = useRef(null);
  const sendQueueRef = useRef(Promise.resolve());
  const unsentRef = useRef(0);

  useEffect(() => {
    activeThreadRef.current = activeThread;
  }, [activeThread]);

  // Tells the other side what was read, but only while the chat is really on the screen
  const newestTheirs = chatMessages.findLast((m) => !isOwn(m))?.id || 0;
  const toldSeen = useRef({});
  useEffect(() => {
    if (!activeThread || !newestTheirs || document.hidden || (toldSeen.current[activeThread] || 0) >= newestTheirs) return;
    toldSeen.current[activeThread] = newestTheirs;
    API.markChatSeen(activeThread, newestTheirs).catch(() => { toldSeen.current[activeThread] = 0; });
  }, [activeThread, newestTheirs, chatMessages]); // also with every refresh, for a page that was in the background

  const showMessages = (threadId, messages) => {
    cache.messages.set(threadId, messages);
    if (activeThreadRef.current !== threadId) return; // another chat was opened meanwhile
    setChatMessages(messages);
    setLoadingChat(false);
  };

  const loadThreads = async () => {
    try {
      const d = await API.getChatThreads();
      const threads = d.threads || [];
      rememberThreads(threads);
      // An open chat without messages is not on the server yet, but it still needs its name
      setChatThreads((prev) => [
        ...prev.filter((t) => t.thread_id === activeThreadRef.current && !threads.some((s) => s.thread_id === t.thread_id)),
        ...threads,
      ]);
      setThreadsReady(true);
      // Fetch the chats most likely to be opened, so that opening one needs no waiting
      threads.slice(0, PRELOAD_CHATS).forEach((thread) => {
        const { thread_id: tid, count } = thread;
        if (tid === activeThreadRef.current || (cache.messages.get(tid)?.length ?? 0) === count) return;
        API.getChatMessages(tid).then((r) => { if (!r.forbidden && tid !== activeThreadRef.current) cache.messages.set(tid, r.messages); }).catch(() => {});
      });
      if (activeThreadRef.current) {
        const cur = threads.find((t) => t.thread_id === activeThreadRef.current);
        if (cur) {
          markThreadSeen(cur.thread_id, cur.count || 0);
        } else if (threads.length > 0 && !activeThreadRef.current.startsWith("guard_") && !activeThreadRef.current.startsWith("admin_")) {
          setActiveThread(null);
          setChatMessages([]);
        }
      }
    } catch {}
  };

  useEffect(() => {
    loadThreads();
    if (isStaff) {
      API.getUsers().then((d) => setPlatformUsers(d.users || [])).catch(() => {});
    }
    const threadPoll = setInterval(loadThreads, 5000);
    return () => clearInterval(threadPoll);
  }, []);

  const startChatWithUser = (targetUser) => {
    const prefix = currentUser.role === "guard" ? "guard_" : "admin_";
    const tid = `${prefix}${targetUser.email}`;
    setChatThreads((prev) => {
      if (prev.some((t) => t.thread_id === tid)) return prev;
      return [
        {
          thread_id: tid,
          name: `${targetUser.name || targetUser.email} (${targetUser.email})`,
          count: 0,
          last_msg: "Start a new conversation",
        },
        ...prev,
      ];
    });
    setShowUserPicker(false);
    setUserSearch("");
    selectThread(tid);
  };

  useEffect(() => {
    if (openWith) startChatWithUser(openWith);
  }, []);

  useEffect(() => {
    if (!activeThread) return;
    const timer = setInterval(async () => {
      const ver = syncVersionRef.current;
      try {
        const d = await API.getChatMessages(activeThread);
        if (d.forbidden) {
          setActiveThread(null);
          setChatMessages([]);
          return;
        }
        if (ver === syncVersionRef.current && !unsentRef.current) showMessages(activeThread, d.messages || []);
      } catch {}
    }, 2500);
    return () => clearInterval(timer);
  }, [activeThread]);

  useEffect(() => {
    if (chatMessages.length) messagesEndRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [chatMessages.length, outgoing.length]);

  useEffect(() => {
    if (lang !== "hinglish" || chatMessages.length === 0) return;
    const bodies = chatMessages.filter((m) => !m.is_deleted && m.body).map((m) => m.body);
    if (bodies.length > 0) translateBatch(bodies);
  }, [lang, chatMessages, translateBatch]);

  const formatThreadTitle = (thread) => {
    if (!thread) return "Campus Desk";
    const tid = thread.thread_id || "";
    if (effectiveRole === "student" || !effectiveRole) {
      if (tid.startsWith("guard_")) return "Security Guard (Direct)";
      if (tid.startsWith("admin_") || tid.startsWith("support_")) return "Campus Admin (Direct)";
    }
    const label = (thread.name || "").replace(/^(Guard|Admin|Support):\s*/i, "");
    return platformUsers.find((u) => u.email === label)?.name || label;
  };

  const formatDayLabel = (ts) => {
    const d = new Date(ts * 1000);
    const today = new Date();
    const yesterday = new Date(Date.now() - 86400000);
    if (d.toDateString() === today.toDateString()) return "Today";
    if (d.toDateString() === yesterday.toDateString()) return "Yesterday";
    return d.toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });
  };

  const selectThread = async (threadId) => {
    if (activeThreadRef.current !== threadId) {
      // What was picked or typed for one person must not go to the next
      setChatInput("");
      clearAttachment();
    }
    activeThreadRef.current = threadId;
    setActiveThread(threadId);
    if (!isStaff) try { localStorage.setItem(lastChatKey, threadId); } catch { /* the first chat opens next time */ }
    setMobileChatView("chat");
    window.scrollTo(0, 0);
    setShowInfo(false);
    setShowEmojis(false);
    setEditingMsg(null);
    setReplyingTo(null);
    setOpenMenuId(null);
    setSelected(null);
    const tObj = chatThreads.find((t) => t.thread_id === threadId);
    if (tObj) markThreadSeen(threadId, tObj.count || 0);
    const known = cache.messages.get(threadId);
    setChatMessages(known || []);
    setLoadingChat(!known && tObj?.count !== 0);
    const ver = syncVersionRef.current;
    try {
      const d = await API.getChatMessages(threadId);
      const list = d.messages || [];
      if (ver === syncVersionRef.current) showMessages(threadId, list);
      markThreadSeen(threadId, Math.max(tObj?.count || 0, list.length));
    } catch {}
  };

  // Students on laptops: the last chat opens by itself, instead of an empty space beside the list
  useLayoutEffect(() => {
    if (isStaff || !laptop || !threadsReady || openedLast.current || activeThreadRef.current) return;
    openedLast.current = true;
    let last = null;
    try { last = localStorage.getItem(lastChatKey); } catch { /* then the first one */ }
    const usedThreads = chatThreads.filter((t) => t.count > 0);
    const thread = usedThreads.find((t) => t.thread_id === last) || usedThreads[0];
    if (thread) selectThread(thread.thread_id);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- once, when the list has arrived
  }, [laptop, threadsReady]);

  // Closes the chat too, so that new messages in it count as unread
  const backToList = () => {
    activeThreadRef.current = null;
    setActiveThread(null);
    setSelected(null);
    setMobileChatView("list");
  };

  useBackCloses(() => setShowUserPicker(false), showUserPicker);
  useBackCloses(backToList, Boolean(!laptop && activeThread));
  useBackCloses(() => setSelected(null), Boolean(selected));
  useBackCloses(() => setOpenMenuId(null), Boolean(openMenuId));
  useBackCloses(() => setLightboxUrl(""), Boolean(lightboxUrl));

  const handleFilePick = async (e) => {
    const picked = e.target.files?.[0];
    e.target.value = "";
    if (!picked) return;
    const threadId = activeThreadRef.current;
    const f = await shrinkPhoto(picked);
    if (activeThreadRef.current !== threadId) return; // another chat was opened meanwhile
    setAttachedFile(f);
    setAttachedPreview(URL.createObjectURL(f));
  };

  const clearAttachment = () => {
    if (attachedPreview) URL.revokeObjectURL(attachedPreview);
    setAttachedFile(null);
    setAttachedPreview("");
  };

  const copyMessages = async (messages) => {
    setOpenMenuId(null);
    setSelected(null);
    const texts = messages.filter((m) => m.body).map((m) => tx(m.body)); // as they are shown
    try {
      await navigator.clipboard.writeText(texts.join("\n"));
      toast.success(texts.length > 1 ? `${texts.length} messages copied` : "Message copied");
    } catch (err) {
      toast.failed("Could not copy the message", err);
    }
  };

  // Press and hold opens the menu of a message, as does a right click
  const holding = useRef({ timer: 0, x: 0, y: 0, opened: false });
  const stopHolding = () => clearTimeout(holding.current.timer);
  useEffect(() => stopHolding, []);
  const holdToOpen = (m) => ({
    onPointerDown: (e) => {
      stopHolding();
      holding.current.opened = false;
      if (e.pointerType === "mouse" || e.target.closest(".chat-msg-menu")) return;
      Object.assign(holding.current, {
        x: e.clientX, y: e.clientY,
        timer: setTimeout(() => {
          holding.current.opened = true;
          navigator.vibrate?.(12);
          setOpenMenuId(m.id);
        }, HOLD_MS),
      });
    },
    onPointerMove: (e) => {
      if (Math.hypot(e.clientX - holding.current.x, e.clientY - holding.current.y) > HOLD_MOVES) stopHolding();
    },
    onPointerUp: stopHolding,
    onPointerCancel: stopHolding,
    onContextMenu: (e) => { e.preventDefault(); setOpenMenuId(m.id); },
    onClickCapture: (e) => {
      // Lifting the finger must not close the menu again, or open the photo
      if (holding.current.opened) { holding.current.opened = false; e.stopPropagation(); e.preventDefault(); }
    },
  });

  const startEdit = (m) => {
    setEditingMsg(m);
    setReplyingTo(null);
    setChatInput(m.body || "");
    setOpenMenuId(null);
    clearAttachment();
  };

  const startReply = (m) => {
    if (editingMsg) { setEditingMsg(null); setChatInput(""); }
    setReplyingTo(m);
    setOpenMenuId(null);
    inputRef.current?.focus();
  };

  // Messages disappear at once, and are deleted on the server when the time for "Undo" is over.
  // A note "This message was deleted" is only taken out of one's own view.
  const deleteMessages = (messages) => {
    const threadId = activeThread;
    const notes = messages.filter((m) => m.is_deleted).map((m) => m.id);
    const live = messages.filter((m) => !m.is_deleted).map((m) => m.id);
    setOpenMenuId(null);
    setSelected(null);
    if (live.includes(replyingTo?.id)) setReplyingTo(null);
    if (live.includes(editingMsg?.id)) { setEditingMsg(null); setChatInput(""); }
    const request = () => Promise.allSettled([
      ...live.map((id) => API.deleteChatMessage(id)),
      ...(notes.length ? [API.hideChatMessages(notes)] : []),
    ]);
    const showAgain = () => {
      setDeleting((ids) => ids.filter((id) => !live.includes(id)));
      setRemoving((ids) => ids.filter((id) => !notes.includes(id)));
    };
    const waiting = { request };
    waiting.timer = setTimeout(async () => {
      waitingDeletes.current.delete(waiting);
      const failed = (await request()).find((r) => r.status === "rejected");
      if (failed) toast.failed(messages.length > 1 ? "Could not delete all the messages" : "Could not delete the message", failed.reason);
      try {
        syncVersionRef.current += 1; // drop answers that were on their way
        const d = await API.getChatMessages(threadId);
        showMessages(threadId, d.messages || []);
        loadThreads();
      } catch { /* the next refresh brings them */ }
      showAgain(); // by now the server's own list says they are deleted
    }, UNDO_MS + 200);
    waitingDeletes.current.add(waiting);
    setDeleting((ids) => [...ids, ...live]);
    setRemoving((ids) => [...ids, ...notes]);
    toast.undoable(messages.length > 1 ? `${messages.length} messages deleted` : "Message deleted", () => {
      if (!waitingDeletes.current.delete(waiting)) return; // sent already
      clearTimeout(waiting.timer);
      showAgain();
    });
  };

  // Leaving the chat or closing the page does not cancel a deletion
  useEffect(() => {
    const waiting = waitingDeletes.current;
    const sendNow = () => {
      waiting.forEach(({ timer, request }) => { clearTimeout(timer); request(); });
      waiting.clear();
    };
    window.addEventListener("pagehide", sendNow);
    return () => {
      window.removeEventListener("pagehide", sendNow);
      sendNow();
    };
  }, []);

  const toggleSelected = (id) => setSelected((ids) => (ids.includes(id) ? ids.filter((i) => i !== id) : [...ids, id]));

  const handleSendChat = async (e) => {
    e.preventDefault();
    if (!activeThread) return;
    setShowEmojis(false);
    syncVersionRef.current += 1;

    if (editingMsg) {
      if (!chatInput.trim()) return;
      setSendingChat(true);
      try {
        await API.editChatMessage(editingMsg.id, chatInput.trim());
        setEditingMsg(null);
        setChatInput("");
        const d = await API.getChatMessages(activeThread);
        showMessages(activeThread, d.messages || []);
        loadThreads();
      } catch (err) {
        toast.failed("Could not change the message", err);
      } finally {
        setSendingChat(false);
      }
      return;
    }

    const body = chatInput.trim();
    if (!body && !attachedFile) return;
    if (!attachedFile) {
      sendText(activeThread, body, replyingTo);
      return;
    }
    setSendingChat(true);
    try {
      await API.sendChatMedia(activeThread, attachedFile, body, replyingTo?.id);
      clearAttachment();
      setReplyingTo(null);
      setChatInput("");
      const d = await API.getChatMessages(activeThread);
      showMessages(activeThread, d.messages || []);
      loadThreads();
    } catch (err) {
      toast.failed("Could not send the message", err);
    } finally {
      setSendingChat(false);
    }
  };

  // The message appears at once and is sent behind it, one after another to keep the order.
  const sendText = (threadId, body, answered = null) => {
    const draft = newDraft(threadId, body, currentUser, effectiveRole, answered?.id);
    setChatInput("");
    setReplyingTo(null);
    setOutgoing((prev) => [...prev, draft]);
    unsentRef.current += 1;
    sendQueueRef.current = sendQueueRef.current.then(async () => {
      try {
        const { id } = await API.sendChatMessage(threadId, body, answered?.id);
        const before = cache.messages.get(threadId) || [];
        if (!before.some((m) => m.id === id)) showMessages(threadId, [...before, { ...draft, id, sending: false }]);
      } catch (err) {
        toast.failed("Could not send the message", err);
        if (activeThreadRef.current === threadId) { // to try again
          setChatInput((text) => text || body);
          setReplyingTo((m) => m || answered);
        }
      } finally {
        syncVersionRef.current += 1; // drop answers that were on their way
        unsentRef.current -= 1;
        setOutgoing((prev) => prev.filter((m) => m.id !== draft.id));
      }
      loadThreads();
    });
  };

  const activeThreadObj = chatThreads.find((t) => t.thread_id === activeThread);
  // In a chat between two sides the header already says who writes
  const namesOnMessages = /^lost_tip_|_desk$/.test(activeThread || "");
  const studentEmail = isStaff && !namesOnMessages ? (activeThread || "").replace(/^(guard|admin|support)_/, "") : "";
  const writerOf = (m) => (isOwn(m) ? "You" : m.sender_name);
  const wordsOf = (m) => (m.is_deleted || deleting.includes(m.id) ? "Deleted message" : m.body ? tx(m.body) : "Photo");
  // Notes of deleted messages can be removed by anyone, from their own view
  const canDelete = (m) => Boolean(m.is_deleted) || isOwn(m) || effectiveRole === "admin";
  const shownMessages = [...chatMessages, ...outgoing.filter((m) => m.threadId === activeThread)]
    .filter((m) => !m.hidden && !removing.includes(m.id))
    .map((m) => (deleting.includes(m.id) ? { ...m, is_deleted: 1, body: "", image_filename: null } : m));
  const picked = shownMessages.filter((m) => selected?.includes(m.id) && !deleting.includes(m.id));
  // While a student waits for an answer and nothing is being written
  const offerReplies = effectiveRole === "guard" && studentEmail && !editingMsg && !attachedFile && !chatInput && shownMessages.at(-1)?.sender_role === "student";
  const emptyChat = EMPTY_CHATS.find((c) => (activeThread || "").startsWith(c.prefix));
  const deskPhone = isStaff ? "" : DESK_PHONES[(activeThread || "").match(/^(guard_|admin_)/)?.[0]];
  const shownThreads = chatThreads.filter((t) =>
    `${formatThreadTitle(t)} ${t.last_msg}`.toLowerCase().includes(threadSearch.trim().toLowerCase()));

  const startWith = (words) => {
    setChatInput(words);
    inputRef.current?.focus();
  };

  // Opens the chat with security, unless a desk's chat is open already, with the question ready to send
  const askSecurity = (words) => {
    if (!/^(guard|admin)_/.test(activeThread || "")) {
      const desk = chatThreads.find((t) => t.thread_id.startsWith("guard_"));
      if (!desk) return;
      selectThread(desk.thread_id);
    }
    setChatInput(words);
    setTimeout(() => inputRef.current?.focus(), 0); // the box may only just have appeared
  };

  return (
    <div className={`animate-slide-up campus-chat ${isStaff ? "max-w-4xl mx-auto" : `student-chat view-${mobileChatView}`}`}>
      {!isStaff && <PageBanner scene="chat" title="Chat & Support" />}
      {effectiveRole === "guard" && <PageBanner scene="guard-chat" title={t("chat")} line={t("chatSubtitleGuard")} />}
      {effectiveRole === "admin" && <PageBanner scene="admin-chat" title="Chat" />}

      <div
        className={`chat-workspace view-${mobileChatView}`}
        onClick={() => setOpenMenuId(null)}
      >
        {/* Left Sidebar: Thread List */}
        <div className="chat-list-pane">
          <div className="chat-list-top">
            <h3>
              {showUserPicker ? "New chat" : "Chats"}
            </h3>
            {isStaff && (
              <button
                type="button"
                onClick={() => {
                  const next = !showUserPicker;
                  setShowUserPicker(next);
                  if (next) {
                    API.getUsers().then((d) => setPlatformUsers((d.users || []).slice().reverse())).catch(() => {});
                  }
                }}
                className={showUserPicker ? "btn-secondary" : "btn-primary"}
              >
                <i className={`fas ${showUserPicker ? "fa-times" : "fa-plus"}`}></i>
                {showUserPicker ? "Cancel" : "New Chat"}
              </button>
            )}
            {!isStaff && (
              <button
                type="button"
                className="chat-icon-btn"
                aria-label={showSearch ? "Close search" : "Search chats"}
                aria-expanded={showSearch}
                onClick={() => { setShowSearch(!showSearch); setThreadSearch(""); }}
              >
                {showSearch ? <i className="fas fa-times"></i> : <SearchIcon size={20} />}
              </button>
            )}
          </div>
          {showSearch && (
            <div className="search-field">
              <SearchIcon />
              <input type="text" autoFocus aria-label="Search chats" placeholder="Search chats..." value={threadSearch} onChange={(e) => setThreadSearch(e.target.value)} />
            </div>
          )}

          {showUserPicker && isStaff ? (
            <div className="chat-picker">
              <div style={{ padding: "10px 12px", borderBottom: "1px solid var(--c-line)" }}>
                <input
                  type="text"
                  aria-label="Search students"
                  placeholder="Name, email or roll number"
                  value={userSearch}
                  onChange={(e) => setUserSearch(e.target.value)}
                  style={{ padding: "10px 12px", borderRadius: 10, background: "var(--c-grey)" }}
                />
              </div>
              <div style={{ flex: 1, overflowY: "auto" }}>
                {platformUsers
                  .filter((u) => u.role === "student") // staff cannot open a student's kind of chat
                  .filter((u) => {
                    const q = userSearch.trim().toLowerCase();
                    if (!q) return true;
                    return (
                      (u.name || "").toLowerCase().includes(q) ||
                      (u.email || "").toLowerCase().includes(q) ||
                      (u.roll_number || "").toLowerCase().includes(q)
                    );
                  })
                  .map((u) => (
                    <div
                      key={u.email}
                      onClick={() => startChatWithUser(u)}
                      className="flex items-center gap-3"
                      style={{ padding: "10px 14px", cursor: "pointer", borderBottom: "1px solid var(--c-line)" }}
                    >
                      <div style={{
                        width: 38, height: 38, borderRadius: "50%", background: "#047857", color: "#fff",
                        display: "flex", alignItems: "center", justifyContent: "center", fontWeight: 700, fontSize: "0.85rem", flexShrink: 0
                      }}>
                        {(u.name || u.email || "U").charAt(0).toUpperCase()}
                      </div>
                      <div style={{ minWidth: 0, flex: 1 }}>
                        <div className="truncate" style={{ fontWeight: 700, fontSize: "0.84rem", color: "var(--c-ink)" }}>{u.name || u.email}</div>
                        <div className="truncate" style={{ fontSize: "0.72rem", color: "var(--c-ink-muted)" }}>
                          {u.email}
                        </div>
                      </div>
                    </div>
                  ))}
              </div>
            </div>
          ) : (
            <div className="chat-threads">
              {!threadsReady && [1, 2].map((i) => (
                <div key={i} className="chat-thread" aria-hidden="true">
                  <span className="chat-avatar skeleton"></span>
                  <span className="chat-thread-text"><span className="skeleton skeleton-text"></span><span className="skeleton skeleton-text-sm"></span></span>
                </div>
              ))}
              {shownThreads.length === 0 && threadSearch && <p>No chats match your search</p>}
              {shownThreads.map((t) => {
                const active = activeThread === t.thread_id;
                const unreadCount = active ? 0 : Math.max(0, (t.count || 0) - (seenCounts[t.thread_id] || 0));
                return (
                  <button
                    key={t.thread_id}
                    type="button"
                    className="chat-thread"
                    aria-current={active || undefined}
                    onClick={() => selectThread(t.thread_id)}
                  >
                    <span className="chat-avatar">{(formatThreadTitle(t) || "C").charAt(0).toUpperCase()}</span>
                    <span className="chat-thread-text">
                      <strong>{formatThreadTitle(t)}</strong>
                      <span>{t.count ? t.last_msg : "Start a conversation"}</span>
                    </span>
                    {unreadCount > 0 && <span className="chat-unread" aria-label={`${unreadCount} unread`}>{unreadCount}</span>}
                    <ChevronRightIcon />
                  </button>
                );
              })}
            </div>
          )}
          {!isStaff && laptop && openItems.length > 0 && !threadSearch && (
            <div className="chat-items">
              <h3>Ask about your items</h3>
              <ItemRows rows={openItems.map(([item, status]) => {
                const name = item.description || item.category || "Unnamed item";
                return { id: item.filename, item, title: name, text: status, onOpen: () => askSecurity(`About "${name}": `) };
              })} />
            </div>
          )}
        </div>

        {/* Right Window: Active Chat */}
        <div className="chat-window-pane">
          {!activeThread && !isStaff ? (
            <div className="chat-start">
              {threadsReady && (
                <>
                  <img src="/banners/chat-security.webp" alt="" />
                  <h3>What do you need help with?</h3>
                  <p>Pick a question to ask security, or choose a chat on the left.</p>
                  <div>
                    {COMMON_QUESTIONS.map((q) => (
                      <button key={q} type="button" onClick={() => askSecurity(q)}>{q}<ChevronRightIcon /></button>
                    ))}
                  </div>
                </>
              )}
            </div>
          ) : !activeThread ? (
            <div style={{
              flex: 1,
              display: "flex",
              flexDirection: "column",
              alignItems: "center",
              justifyContent: "center",
              padding: 32,
              background: "var(--c-soft)",
              textAlign: "center",
              color: "var(--c-ink-muted)",
            }}>
              <div style={{
                width: 64,
                height: 64,
                borderRadius: "50%",
                background: "var(--c-mint)",
                color: "var(--c-green)",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                fontSize: "1.6rem",
                marginBottom: 14,
              }}>
                <i className="fas fa-comments"></i>
              </div>
              <h3 style={{ margin: "0 0 6px", fontSize: "1.05rem", fontWeight: 700, color: "var(--c-ink)" }}>
                Select a conversation
              </h3>
              <p style={{ margin: 0, fontSize: "0.82rem", maxWidth: 280 }}>
                Choose a chat from the left list or click New Chat to start messaging.
              </p>
            </div>
          ) : (
            <>
          {selected ? (
          <div className="chat-head">
            <button type="button" className="chat-icon-btn" aria-label="Stop selecting" onClick={() => setSelected(null)}><CloseIcon size={20} /></button>
            <div className="chat-picked" role="status">
              <strong>{picked.length} selected</strong>
              {!picked.every(canDelete) && <span>Only your own can be deleted</span>}
            </div>
            <button type="button" className="chat-icon-btn" aria-label="Copy selected messages" disabled={!picked.some((m) => m.body)} onClick={() => copyMessages(picked)}><CopyIcon size={20} /></button>
            <button type="button" className="chat-icon-btn is-danger" aria-label="Delete selected messages" disabled={!picked.length || !picked.every(canDelete)} onClick={() => deleteMessages(picked)}><TrashIcon size={20} /></button>
          </div>
          ) : (
          <div className="chat-head">
            <button type="button" onClick={backToList} className="chat-back-btn" aria-label="Back to chats">
              <ArrowLeftIcon size={18} />
            </button>
            <span className="chat-avatar">{(formatThreadTitle(activeThreadObj) || "C").charAt(0).toUpperCase()}</span>
            <div className="chat-head-text">
              <strong>{formatThreadTitle(activeThreadObj).replace(" (Direct)", "")}</strong>
              {typeof activeThreadObj?.online === "boolean" && (
                <span className={activeThreadObj.online ? "online" : undefined}>{activeThreadObj.online ? "Online" : "Offline"}{studentEmail && ` · ${studentEmail}`}</span>
              )}
            </div>
            {deskPhone && <a className="chat-call" href={`tel:${deskPhone}`} aria-label="Call"><PhoneIcon size={20} /></a>}
            {!isStaff && (
              <button type="button" className="chat-icon-btn" aria-label="About this chat" aria-expanded={showInfo} onClick={() => setShowInfo(!showInfo)}>
                <InfoIcon size={20} />
              </button>
            )}
          </div>
          )}

          {showInfo && !isStaff && (
            <div className="chat-info">
              <p>
                {activeThread.startsWith("lost_tip_")
                  ? "Only you and the other person can read this chat."
                  : activeThread.startsWith("guard_")
                    ? "Only you and the security guards can read this chat."
                    : "Only you and the campus admins can read this chat."}{" "}
                If they are offline, leave a message. You get an alert when they reply.
              </p>
            </div>
          )}

          <div className={`chat-messages-area no-scrollbar ${shownMessages.length === 0 && !loadingChat ? "is-empty" : ""}`}>
            {loadingChat && shownMessages.length === 0 ? (
              <div className="chat-loading" role="status" aria-label="Loading messages">
                <span className="skeleton"></span><span className="skeleton"></span><span className="skeleton"></span>
              </div>
            ) : shownMessages.length === 0 ? (
              isStaff ? (
                <p className="chat-note"><LockIcon /><span>Messages are private to this support channel. Say hello or share a photo!</span></p>
              ) : (
                <>
                  <div className="chat-welcome">
                    <img src={`/banners/${emptyChat.art}.webp`} alt="" />
                    <h3>{emptyChat.title}</h3>
                    <p>Messages are private to this {activeThread.startsWith("lost_tip_") ? "chat" : "support channel"}.</p>
                    <p className="chat-note"><LockIcon size={20} /><span>You can ask about lost items, found items, or report a new update here.</span></p>
                    <div className="chat-starters">
                      <button type="button" onClick={() => startWith("Update on my report: ")}><PencilIcon size={16} />Report update</button>
                      <button type="button" onClick={() => fileInputRef.current?.click()}><ImageIcon size={16} />Share photo</button>
                      <button type="button" onClick={() => startWith("I have a question about ")}><QuestionIcon size={16} />Ask a question</button>
                    </div>
                  </div>
                  <img className="chat-scene" src={`/banners/${emptyChat.scene}.webp`} alt="" />
                </>
              )
            ) : (
              shownMessages.map((m, idx) => {
                const sameEmail = isOwn(m);
                const isMine = portalRole
                  ? m.sender_role === portalRole && (sameEmail || portalRole !== "student")
                  : sameEmail;
                const pickable = !m.sending && !deleting.includes(m.id);
                const hasMenu = pickable && !selected;
                const isPicked = Boolean(selected?.includes(m.id));
                const dayLabel = formatDayLabel(m.created_at);
                const prevDayLabel = idx > 0 ? formatDayLabel(shownMessages[idx - 1].created_at) : null;
                const answered = m.reply_to && !m.is_deleted && chatMessages.find((o) => o.id === m.reply_to);
                const showDatePill = dayLabel !== prevDayLabel;

                return (
                  <div key={m.id} style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                    {showDatePill && (
                      <div style={{ display: "flex", justifyContent: "center", margin: "6px 0" }}>
                        <span style={{
                          background: "var(--c-surface)",
                          color: "var(--c-ink-muted)",
                          fontSize: "0.7rem",
                          fontWeight: 600,
                          padding: "4px 12px",
                          borderRadius: 8,
                          boxShadow: "0 1px 2px rgba(11, 20, 26, 0.08)",
                        }}>
                          {dayLabel}
                        </span>
                      </div>
                    )}

                    <div
                      id={`message-${m.id}`}
                      className={`chat-row ${selected && pickable ? "is-picking" : ""} ${isPicked ? "is-picked" : ""}`}
                      onClickCapture={selected && pickable ? (e) => { e.stopPropagation(); toggleSelected(m.id); } : undefined}
                    >
                    {selected && (
                      <button type="button" role="checkbox" className="chat-check" aria-checked={isPicked} disabled={!pickable}
                        aria-label={`Select: ${m.is_deleted ? "deleted message" : m.body || "photo"}`}>
                        {isPicked && <CheckIcon size={15} />}
                      </button>
                    )}
                    <div
                      className={`chat-bubble ${m.sending ? "is-sending" : isMine ? "" : "is-theirs"} ${openMenuId === m.id ? "is-held" : ""}`}
                      {...(hasMenu && holdToOpen(m))}
                      style={{
                        position: "relative",
                        marginLeft: isMine ? "auto" : 0,
                        background: isMine ? "var(--c-mint-strong)" : "var(--c-surface)",
                        color: "var(--c-ink)",
                        padding: "7px 11px 6px",
                        borderRadius: isMine ? "12px 3px 12px 12px" : "3px 12px 12px 12px",
                        maxWidth: "78%",
                        boxShadow: "0 1px 2px rgba(11, 20, 26, 0.11)",
                      }}
                    >
                      {/* Incoming Sender Name */}
                      {!isMine && namesOnMessages && (
                        <div style={{ fontSize: "0.68rem", fontWeight: 700, color: "var(--c-green)", marginBottom: 2, paddingRight: 18 }}>
                          {m.sender_name}{m.sender_role !== "student" && ` · ${m.sender_role}`}
                        </div>
                      )}

                      {/* For a mouse or a keyboard; fingers press and hold */}
                      {hasMenu && (
                        <button
                          type="button"
                          className={`chat-msg-menu-btn ${openMenuId === m.id ? "is-open" : ""}`}
                          onClick={(e) => {
                            e.stopPropagation();
                            setOpenMenuId(openMenuId === m.id ? null : m.id);
                          }}
                          style={{
                            position: "absolute",
                            top: 5,
                            right: 6,
                            background: isMine ? "var(--c-mint-strong)" : "var(--c-surface)",
                            border: "none",
                            borderRadius: 999,
                            color: "var(--c-ink-muted)",
                            cursor: "pointer",
                            padding: "2px 4px",
                            fontSize: "0.68rem",
                            lineHeight: 1,
                            zIndex: 5,
                          }}
                          data-tooltip="Message options"
                          aria-label="Message options"
                        >
                          <i className="fas fa-chevron-down"></i>
                        </button>
                      )}

                      {openMenuId === m.id && hasMenu && (
                        <div
                          ref={placeMenu}
                          className={`chat-msg-menu ${isMine ? "is-mine" : ""}`}
                          onClick={(e) => e.stopPropagation()}
                        >
                          {!m.is_deleted && <button type="button" onClick={() => startReply(m)}><ReplyIcon size={16} /> Reply</button>}
                          {m.body && <button type="button" onClick={() => copyMessages([m])}><CopyIcon size={16} /> Copy</button>}
                          {m.image_filename && (
                            <button type="button" onClick={() => { setOpenMenuId(null); setLightboxUrl(API.getChatMediaUrl(m.image_filename)); }}><ImageIcon size={16} /> Open photo</button>
                          )}
                          {sameEmail && m.body && (
                            <button type="button" onClick={() => startEdit(m)}><PencilIcon size={16} /> Edit</button>
                          )}
                          <button type="button" onClick={() => { setOpenMenuId(null); setSelected([m.id]); }}><CheckCircleIcon size={16} /> Select</button>
                          {canDelete(m) && (
                            <button type="button" className="is-danger" onClick={() => deleteMessages([m])}><TrashIcon size={16} /> {m.is_deleted ? "Remove" : "Delete"}</button>
                          )}
                        </div>
                      )}

                      {answered && (
                        <button type="button" className="chat-answered" onClick={() => goToMessage(answered.id)}>
                          <strong>{writerOf(answered)}</strong><span>{wordsOf(answered)}</span>
                        </button>
                      )}

                      {/* Message Content + Inline Meta (WhatsApp style) */}
                      {m.is_deleted ? (
                        <div style={{ display: "inline-flex", flexWrap: "wrap", alignItems: "flex-end", gap: 8 }}>
                          <span style={{ fontSize: "0.82rem", fontStyle: "italic", color: "var(--c-ink-muted)" }}>
                            <i className="fas fa-ban mr-1" style={{ fontSize: "0.72rem" }}></i>
                            This message was deleted
                          </span>
                          <span style={{ fontSize: "0.62rem", color: "var(--c-ink-soft)", whiteSpace: "nowrap", marginLeft: "auto" }}>
                            {new Date(m.created_at * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
                          </span>
                        </div>
                      ) : (
                        <>
                          {m.image_filename && (
                            <div style={{ marginTop: 2, marginBottom: m.body ? 5 : 2 }}>
                              <img
                                src={API.getChatMediaUrl(m.image_filename)}
                                alt="Shared attachment"
                                onClick={() => setLightboxUrl(API.getChatMediaUrl(m.image_filename))}
                                onError={(e) => {
                                  e.target.style.display = "none";
                                }}
                                style={{
                                  maxWidth: 230,
                                  maxHeight: 210,
                                  borderRadius: 8,
                                  objectFit: "cover",
                                  cursor: "zoom-in",
                                  display: "block",
                                }}
                              />
                            </div>
                          )}
                          <div style={{ display: "inline-flex", flexWrap: "wrap", alignItems: "flex-end", gap: 8, width: "100%" }}>
                            {m.body && (
                              <span style={{ fontSize: "0.86rem", lineHeight: 1.38, wordBreak: "break-word" }}>
                                {tx(m.body)}
                              </span>
                            )}
                            <span style={{
                              fontSize: "0.62rem",
                              color: "var(--c-ink-soft)",
                              display: "inline-flex",
                              alignItems: "center",
                              gap: 4,
                              marginLeft: "auto",
                              whiteSpace: "nowrap",
                              lineHeight: 1.1,
                            }}>
                              {m.edited_at && <span style={{ fontStyle: "italic" }}>edited</span>}
                              {new Date(m.created_at * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
                              {isMine && (
                                <i className={`fas ${m.sending ? "fa-clock" : m.seen ? "fa-check-double" : "fa-check"}`} role="img" aria-label={m.sending ? "Sending" : m.seen ? "Seen" : "Sent"} style={{ fontSize: "0.62rem", color: "var(--c-green)" }}></i>
                              )}
                            </span>
                          </div>
                        </>
                      )}
                    </div>
                    </div>
                  </div>
                );
              })
            )}
            <div ref={messagesEndRef} />
          </div>

          {/* Editing / Attachment Preview Bars */}
          {editingMsg && (
            <AboutMessage title="Editing message" text={editingMsg.body} label="Stop editing" onStop={() => { setEditingMsg(null); setChatInput(""); }} />
          )}
          {replyingTo && (
            <AboutMessage title={`Replying to ${isOwn(replyingTo) ? "yourself" : replyingTo.sender_name}`} text={wordsOf(replyingTo)} label="Stop replying" onStop={() => setReplyingTo(null)} />
          )}

          {attachedPreview && (
            <div style={{
              padding: "8px 14px",
              background: "var(--c-surface)",
              borderTop: "1px solid var(--c-line)",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 10,
            }}>
              <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                <img src={attachedPreview} alt="Preview" style={{ width: 44, height: 44, borderRadius: 8, objectFit: "cover" }} />
                <div>
                  <div style={{ fontSize: "0.76rem", fontWeight: 600, color: "var(--c-ink)" }}>Photo ready to send</div>
                  <div style={{ fontSize: "0.68rem", color: "var(--c-ink-muted)" }}>Add a caption below or hit send</div>
                </div>
              </div>
              <button
                type="button"
                aria-label="Remove the photo"
                onClick={clearAttachment}
                style={{ width: 36, height: 36, flexShrink: 0, background: "none", color: "var(--c-red)" }}
              >
                <i className="fas fa-times"></i>
              </button>
            </div>
          )}

          {showEmojis && (
            <div className="chat-emojis" role="group" aria-label="Emoji">
              {EMOJIS.map((emoji) => (
                <button key={emoji} type="button" onClick={() => { setChatInput((text) => text + emoji); inputRef.current?.focus(); }}>{emoji}</button>
              ))}
            </div>
          )}

          {offerReplies && (
            <div className="chat-quick" role="group" aria-label={t("quickReplies")}>
              {QUICK_REPLIES.map((key) => <button key={key} type="button" className="soft-btn" onClick={() => sendText(activeThread, t(key))}>{t(key)}</button>)}
            </div>
          )}

          <form onSubmit={handleSendChat} className="chat-input-bar">
            <input ref={fileInputRef} type="file" accept="image/*" onChange={handleFilePick} style={{ display: "none" }} />
            {!editingMsg && (
              <button type="button" className="chat-add" onClick={() => fileInputRef.current?.click()} data-tooltip="Share photo" aria-label="Share photo">
                <i className="fas fa-plus"></i>
              </button>
            )}
            <div className="chat-field">
              <input
                ref={inputRef}
                type="text"
                aria-label="Message"
                placeholder={editingMsg ? "Update your message..." : attachedFile ? "Add a caption (optional)..." : t("typeMessage")}
                autoComplete="off"
                value={chatInput}
                onChange={(e) => setChatInput(e.target.value)}
              />
              <button type="button" aria-label="Emoji" aria-expanded={showEmojis} onClick={() => setShowEmojis(!showEmojis)}><SmileIcon size={22} /></button>
            </div>
            <button type="submit" className="chat-send" aria-label={editingMsg ? "Save message" : "Send"} disabled={sendingChat || (!chatInput.trim() && !attachedFile)}>
              <i className={`fas ${editingMsg ? "fa-check" : "fa-paper-plane"}`}></i>
            </button>
          </form>
            </>
          )}
        </div>
      </div>

      {/* Image Lightbox */}
      {lightboxUrl && (
        <div
          className="modal-overlay"
          style={{ background: "rgba(15, 23, 42, 0.82)", zIndex: 2000 }}
          onClick={() => setLightboxUrl("")}
        >
          <img
            src={lightboxUrl}
            alt="Full preview"
            style={{ maxWidth: "92vw", maxHeight: "88vh", borderRadius: 12, objectFit: "contain" }}
            onClick={(e) => e.stopPropagation()}
          />
        </div>
      )}
    </div>
  );
}
