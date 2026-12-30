import { useState, useEffect, useRef } from "react";
import API from "../api/apiClient";
import { useToast } from "./ToastContext";
import { useLanguage, LanguageToggle } from "./LanguageContext";

export default function CampusChat({ portalRole = "" }) {
  const toast = useToast();
  const { lang, t, tx, translateBatch } = useLanguage();
  const currentUser = API.getCurrentUser() || { email: "anonymous" };
  const effectiveRole = portalRole || currentUser.role || "student";
  const isStaff = effectiveRole === "admin" || effectiveRole === "guard";
  const [mobileChatView, setMobileChatView] = useState("list");
  const [chatThreads, setChatThreads] = useState([]);
  const [activeThread, setActiveThread] = useState(null);
  const [chatMessages, setChatMessages] = useState([]);
  const [chatInput, setChatInput] = useState("");
  const [sendingChat, setSendingChat] = useState(false);
  const [showUserPicker, setShowUserPicker] = useState(false);
  const [platformUsers, setPlatformUsers] = useState([]);
  const [userSearch, setUserSearch] = useState("");

  // Rich WhatsApp features: Image attach, Edit, Delete, Lightbox, Action Menu
  const [attachedFile, setAttachedFile] = useState(null);
  const [attachedPreview, setAttachedPreview] = useState("");
  const [editingMsg, setEditingMsg] = useState(null);
  const [openMenuId, setOpenMenuId] = useState(null);
  const [lightboxUrl, setLightboxUrl] = useState("");
  const seenStorageKey = `chat_seen_${effectiveRole}_${currentUser.email}`;
  const [seenCounts, setSeenCounts] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem(`chat_seen_${effectiveRole}_${currentUser.email}`) || "{}");
    } catch {
      return {};
    }
  });

  const markThreadSeen = (tid, count) => {
    if (!tid) return;
    setSeenCounts((prev) => {
      if ((prev[tid] || 0) >= count) return prev;
      const next = { ...prev, [tid]: count };
      try { localStorage.setItem(seenStorageKey, JSON.stringify(next)); } catch {}
      return next;
    });
  };

  const messagesEndRef = useRef(null);
  const fileInputRef = useRef(null);
  const syncVersionRef = useRef(0);
  const activeThreadRef = useRef(null);

  useEffect(() => {
    activeThreadRef.current = activeThread;
  }, [activeThread]);

  const loadThreads = async () => {
    try {
      const d = await API.getChatThreads();
      const threads = d.threads || [];
      setChatThreads(threads);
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
        if (ver === syncVersionRef.current) {
          setChatMessages(d.messages || []);
        }
      } catch {}
    }, 2500);
    return () => clearInterval(timer);
  }, [activeThread]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [chatMessages.length]);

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
    return (thread.name || "").replace(/^(Guard|Admin|Support):\s*/i, "");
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
    activeThreadRef.current = threadId;
    setActiveThread(threadId);
    setMobileChatView("chat");
    setEditingMsg(null);
    setOpenMenuId(null);
    const tObj = chatThreads.find((t) => t.thread_id === threadId);
    if (tObj) markThreadSeen(threadId, tObj.count || 0);
    try {
      const d = await API.getChatMessages(threadId);
      const list = d.messages || [];
      setChatMessages(list);
      markThreadSeen(threadId, Math.max(tObj?.count || 0, list.length));
    } catch {}
  };

  const handleFilePick = (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    setAttachedFile(f);
    setAttachedPreview(URL.createObjectURL(f));
    e.target.value = "";
  };

  const clearAttachment = () => {
    if (attachedPreview) URL.revokeObjectURL(attachedPreview);
    setAttachedFile(null);
    setAttachedPreview("");
  };

  const startEdit = (m) => {
    setEditingMsg(m);
    setChatInput(m.body || "");
    setOpenMenuId(null);
    clearAttachment();
  };

  const handleDelete = async (msgId) => {
    setOpenMenuId(null);
    syncVersionRef.current += 1;
    setChatMessages((prev) =>
      prev.map((m) => (m.id === msgId ? { ...m, is_deleted: 1, body: "", image_filename: null } : m))
    );
    try {
      await API.deleteChatMessage(msgId);
      const d = await API.getChatMessages(activeThread);
      setChatMessages(d.messages || []);
      loadThreads();
    } catch (err) {
      toast.error(err.message);
      try {
        const d = await API.getChatMessages(activeThread);
        setChatMessages(d.messages || []);
      } catch {}
    }
  };

  const handleSendChat = async (e) => {
    e.preventDefault();
    if (!activeThread) return;
    syncVersionRef.current += 1;

    if (editingMsg) {
      if (!chatInput.trim()) return;
      setSendingChat(true);
      try {
        await API.editChatMessage(editingMsg.id, chatInput.trim());
        setEditingMsg(null);
        setChatInput("");
        const d = await API.getChatMessages(activeThread);
        setChatMessages(d.messages || []);
        loadThreads();
      } catch (err) {
        toast.error(err.message);
      } finally {
        setSendingChat(false);
      }
      return;
    }

    if (!chatInput.trim() && !attachedFile) return;
    setSendingChat(true);
    try {
      if (attachedFile) {
        await API.sendChatMedia(activeThread, attachedFile, chatInput.trim());
        clearAttachment();
      } else {
        await API.sendChatMessage(activeThread, chatInput.trim());
      }
      setChatInput("");
      const d = await API.getChatMessages(activeThread);
      setChatMessages(d.messages || []);
      loadThreads();
    } catch (err) {
      toast.error(err.message);
    } finally {
      setSendingChat(false);
    }
  };

  const activeThreadObj = chatThreads.find((t) => t.thread_id === activeThread);

  return (
    <div className="animate-slide-up max-w-4xl mx-auto">
      <div className="mb-4 desktop-only-block">
        <h2 style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "1.6rem", margin: 0, display: "flex", alignItems: "center", gap: 10 }}>
          <i className="fas fa-comments" style={{ color: "#008069" }}></i>
          Chat &amp; Support
        </h2>
        <p style={{ color: "var(--text-muted)", fontSize: "0.85rem", marginTop: 4 }}>
          {currentUser.role === "guard"
            ? "Security Guard desk and direct guard support conversations."
            : currentUser.role === "admin"
            ? "Campus Admin desk and direct admin support conversations."
            : "Message either the Security Guard Desk or Campus Admin separately."}
        </p>
      </div>

      <div
        className={`card chat-workspace view-${mobileChatView}`}
        style={{ borderRadius: 16, overflow: "hidden", border: "1px solid #d1d7db", boxShadow: "0 8px 28px rgba(15, 23, 42, 0.08)" }}
        onClick={() => setOpenMenuId(null)}
      >
        {/* Left Sidebar: Thread List */}
        <div className="chat-list-pane" style={{ background: "#ffffff", borderRight: "1px solid #e9edef" }}>
          <div style={{ padding: "12px 16px", background: "#f0f2f5", borderBottom: "1px solid #e9edef", display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
            <h3 style={{ fontSize: "1rem", fontWeight: 700, margin: 0, color: "#111b21" }}>
              {showUserPicker ? "Message User" : "Chats"}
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
                style={{ padding: "5px 10px", fontSize: "0.72rem", borderRadius: 999, background: showUserPicker ? undefined : "#008069" }}
              >
                <i className={`fas ${showUserPicker ? "fa-times" : "fa-plus"} mr-1`}></i>
                {showUserPicker ? "Cancel" : "New Chat"}
              </button>
            )}
          </div>

          {showUserPicker && isStaff ? (
            <div style={{ flex: 1, minHeight: 0, display: "flex", flexDirection: "column", overflow: "hidden" }}>
              <div style={{ padding: "10px 12px", borderBottom: "1px solid #e9edef" }}>
                <input
                  type="text"
                  placeholder="Search user name, email, or roll..."
                  value={userSearch}
                  onChange={(e) => setUserSearch(e.target.value)}
                  style={{ padding: "7px 12px", fontSize: "0.78rem", borderRadius: 8, background: "#f0f2f5" }}
                />
              </div>
              <div style={{ flex: 1, overflowY: "auto" }}>
                {platformUsers
                  .filter((u) => u.email !== currentUser.email)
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
                      style={{ padding: "10px 14px", cursor: "pointer", borderBottom: "1px solid #f0f2f5" }}
                    >
                      <div style={{
                        width: 38, height: 38, borderRadius: "50%", background: "#008069", color: "#fff",
                        display: "flex", alignItems: "center", justifyContent: "center", fontWeight: 700, fontSize: "0.85rem", flexShrink: 0
                      }}>
                        {(u.name || u.email || "U").charAt(0).toUpperCase()}
                      </div>
                      <div style={{ minWidth: 0, flex: 1 }}>
                        <div className="truncate" style={{ fontWeight: 700, fontSize: "0.84rem", color: "#111b21" }}>{u.name || u.email}</div>
                        <div className="truncate" style={{ fontSize: "0.72rem", color: "#667781" }}>
                          {u.email} · {u.role}
                        </div>
                      </div>
                    </div>
                  ))}
              </div>
            </div>
          ) : (
            <div style={{ flex: 1, overflowY: "auto" }}>
              {chatThreads.map((t) => {
                const active = activeThread === t.thread_id;
                const unreadCount = active ? 0 : Math.max(0, (t.count || 0) - (seenCounts[t.thread_id] || 0));
                return (
                  <div
                    key={t.thread_id}
                    onClick={() => selectThread(t.thread_id)}
                    className="flex items-center gap-3"
                    style={{
                      padding: "12px 14px",
                      background: active ? "#f0f2f5" : "transparent",
                      cursor: "pointer",
                      borderBottom: "1px solid #f0f2f5",
                      transition: "background 140ms ease",
                    }}
                  >
                    <div style={{
                      width: 44, height: 44, borderRadius: "50%",
                      background: (t.thread_id || "").startsWith("admin") ? "#0f766e" : "#008069",
                      color: "#ffffff",
                      display: "flex", alignItems: "center", justifyContent: "center", fontWeight: 700, fontSize: "0.95rem", flexShrink: 0
                    }}>
                      {(formatThreadTitle(t) || "C").charAt(0).toUpperCase()}
                    </div>
                    <div style={{ flex: 1, minWidth: 0 }}>
                      <div className="flex justify-between items-center gap-2">
                        <span className="truncate" style={{ fontSize: "0.88rem", fontWeight: 700, color: "#111b21" }}>
                          {formatThreadTitle(t)}
                        </span>
                        {unreadCount > 0 && (
                          <span style={{
                            fontSize: "0.65rem", fontWeight: 700, background: "#25d366", color: "#ffffff",
                            padding: "1px 7px", borderRadius: 999, flexShrink: 0
                          }}>
                            {unreadCount}
                          </span>
                        )}
                      </div>
                      <p style={{ fontSize: "0.76rem", color: "#667781", margin: "2px 0 0" }} className="truncate">{t.last_msg}</p>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Right Window: Active Chat */}
        <div className="chat-window-pane">
          {!activeThread ? (
            <div style={{
              flex: 1,
              display: "flex",
              flexDirection: "column",
              alignItems: "center",
              justifyContent: "center",
              padding: 32,
              background: "#f8fafc",
              textAlign: "center",
              color: "#64748b",
            }}>
              <div style={{
                width: 64,
                height: 64,
                borderRadius: "50%",
                background: "#e6f7f5",
                color: "#008069",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                fontSize: "1.6rem",
                marginBottom: 14,
              }}>
                <i className="fas fa-comments"></i>
              </div>
              <h3 style={{ margin: "0 0 6px", fontSize: "1.05rem", fontWeight: 700, color: "#0f172a" }}>
                Select a conversation
              </h3>
              <p style={{ margin: 0, fontSize: "0.82rem", maxWidth: 280 }}>
                Choose a chat from the left list{isStaff ? " or click New Chat" : ""} to start messaging.
              </p>
            </div>
          ) : (
            <>
          {/* WhatsApp Header */}
          <div style={{ padding: "10px 16px", borderBottom: "1px solid #e9edef", display: "flex", alignItems: "center", gap: 12, background: "#f0f2f5" }}>
            <button onClick={() => setMobileChatView("list")} className="chat-back-btn">
              <i className="fas fa-arrow-left"></i>
            </button>
            <div style={{
              width: 38, height: 38, borderRadius: "50%", background: "#008069", color: "#ffffff",
              display: "flex", alignItems: "center", justifyContent: "center", fontWeight: 700, fontSize: "0.9rem", flexShrink: 0
            }}>
              {(formatThreadTitle(activeThreadObj) || "C").charAt(0).toUpperCase()}
            </div>
            <div style={{ minWidth: 0, flex: 1 }}>
              <span className="truncate" style={{ fontSize: "0.92rem", fontWeight: 700, color: "#111b21", display: "block" }}>
                {formatThreadTitle(activeThreadObj)}
              </span>
              <span style={{ fontSize: "0.72rem", color: "#008069", fontWeight: 600 }}>● Online</span>
            </div>
            <LanguageToggle compact />
          </div>

          {/* WhatsApp Wallpaper Body */}
          <div
            className="chat-messages-area no-scrollbar"
            style={{
              flex: 1,
              overflowY: "auto",
              padding: "14px 16px",
              display: "flex",
              flexDirection: "column",
              gap: 4,
              backgroundColor: "#efeae2",
              backgroundImage: "radial-gradient(rgba(17, 27, 33, 0.055) 1px, transparent 1px)",
              backgroundSize: "18px 18px",
            }}
          >
            {chatMessages.length === 0 ? (
              <div style={{
                margin: "auto",
                maxWidth: 300,
                padding: "10px 14px",
                borderRadius: 10,
                background: "#ffeecd",
                color: "#54656f",
                fontSize: "0.76rem",
                textAlign: "center",
                boxShadow: "0 1px 2px rgba(11, 20, 26, 0.08)",
              }}>
                <i className="fas fa-lock mr-1" style={{ fontSize: "0.7rem" }}></i>
                Messages are private to this support channel. Say hello or share a photo!
              </div>
            ) : (
              chatMessages.map((m, idx) => {
                const sameEmail =
                  (m.sender_email || "").trim().toLowerCase() ===
                  (currentUser.email || "").trim().toLowerCase();
                const isMine = portalRole
                  ? m.sender_role === portalRole && (sameEmail || portalRole !== "student")
                  : sameEmail;
                const canDelete = isMine || effectiveRole === "admin";
                const dayLabel = formatDayLabel(m.created_at);
                const prevDayLabel = idx > 0 ? formatDayLabel(chatMessages[idx - 1].created_at) : null;
                const showDatePill = dayLabel !== prevDayLabel;

                return (
                  <div key={m.id} style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                    {showDatePill && (
                      <div style={{ display: "flex", justifyContent: "center", margin: "6px 0" }}>
                        <span style={{
                          background: "#ffffff",
                          color: "#54656f",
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
                      className="chat-bubble"
                      style={{
                        position: "relative",
                        alignSelf: isMine ? "flex-end" : "flex-start",
                        background: isMine ? "#d9fdd3" : "#ffffff",
                        color: "#111b21",
                        padding: "7px 11px 6px",
                        borderRadius: isMine ? "12px 3px 12px 12px" : "3px 12px 12px 12px",
                        maxWidth: "78%",
                        boxShadow: "0 1px 2px rgba(11, 20, 26, 0.11)",
                      }}
                    >
                      {/* Incoming Sender Name */}
                      {!isMine && (
                        <div style={{ fontSize: "0.68rem", fontWeight: 700, color: "#008069", marginBottom: 2, paddingRight: 18 }}>
                          {m.sender_name} · {m.sender_role}
                        </div>
                      )}

                      {/* Floating Hover Chevron */}
                      {!m.is_deleted && (isMine || canDelete) && (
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
                            background: isMine ? "rgba(217, 253, 211, 0.9)" : "rgba(255, 255, 255, 0.9)",
                            border: "none",
                            borderRadius: 999,
                            color: "#667781",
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

                      {/* Dropdown Menu */}
                      {openMenuId === m.id && !m.is_deleted && (
                        <div
                          onClick={(e) => e.stopPropagation()}
                          style={{
                            position: "absolute",
                            top: 24,
                            right: isMine ? 6 : "auto",
                            left: isMine ? "auto" : 6,
                            background: "#ffffff",
                            border: "1px solid #e9edef",
                            borderRadius: 10,
                            boxShadow: "0 6px 20px rgba(11, 20, 26, 0.16)",
                            zIndex: 20,
                            minWidth: 120,
                            overflow: "hidden",
                          }}
                        >
                          {isMine && m.body && (
                            <button
                              type="button"
                              onClick={() => startEdit(m)}
                              style={{
                                width: "100%", textAlign: "left", padding: "8px 12px", border: "none",
                                background: "#ffffff", color: "#111b21", fontSize: "0.78rem", cursor: "pointer",
                                display: "flex", alignItems: "center", gap: 8,
                              }}
                            >
                              <i className="fas fa-pen" style={{ color: "#008069", fontSize: "0.7rem" }}></i> Edit
                            </button>
                          )}
                          {canDelete && (
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                handleDelete(m.id);
                              }}
                              style={{
                                width: "100%", textAlign: "left", padding: "8px 12px", border: "none",
                                background: "#ffffff", color: "#dc2626", fontSize: "0.78rem", cursor: "pointer",
                                display: "flex", alignItems: "center", gap: 8,
                              }}
                            >
                              <i className="fas fa-trash-can" style={{ fontSize: "0.7rem" }}></i> Delete
                            </button>
                          )}
                        </div>
                      )}

                      {/* Message Content + Inline Meta (WhatsApp style) */}
                      {m.is_deleted ? (
                        <div style={{ display: "inline-flex", flexWrap: "wrap", alignItems: "flex-end", gap: 8 }}>
                          <span style={{ fontSize: "0.82rem", fontStyle: "italic", color: "#667781" }}>
                            <i className="fas fa-ban mr-1" style={{ fontSize: "0.72rem" }}></i>
                            This message was deleted
                          </span>
                          <span style={{ fontSize: "0.62rem", color: "#667781", whiteSpace: "nowrap", marginLeft: "auto" }}>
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
                              color: "#667781",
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
                                <i className="fas fa-check-double" style={{ fontSize: "0.62rem", color: "#53bdeb" }}></i>
                              )}
                            </span>
                          </div>
                        </>
                      )}
                    </div>
                  </div>
                );
              })
            )}
            <div ref={messagesEndRef} />
          </div>

          {/* Editing / Attachment Preview Bars */}
          {editingMsg && (
            <div style={{
              padding: "8px 14px",
              background: "#f0f2f5",
              borderTop: "1px solid #e9edef",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 10,
            }}>
              <div style={{ borderLeft: "3px solid #008069", paddingLeft: 10, minWidth: 0, flex: 1 }}>
                <div style={{ fontSize: "0.7rem", fontWeight: 700, color: "#008069" }}>Editing message</div>
                <div className="truncate" style={{ fontSize: "0.76rem", color: "#54656f" }}>{editingMsg.body}</div>
              </div>
              <button
                type="button"
                onClick={() => { setEditingMsg(null); setChatInput(""); }}
                style={{ background: "none", border: "none", color: "#54656f", cursor: "pointer", padding: 4 }}
              >
                <i className="fas fa-times"></i>
              </button>
            </div>
          )}

          {attachedPreview && (
            <div style={{
              padding: "8px 14px",
              background: "#f0f2f5",
              borderTop: "1px solid #e9edef",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 10,
            }}>
              <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                <img src={attachedPreview} alt="Preview" style={{ width: 44, height: 44, borderRadius: 8, objectFit: "cover" }} />
                <div>
                  <div style={{ fontSize: "0.76rem", fontWeight: 600, color: "#111b21" }}>Photo ready to send</div>
                  <div style={{ fontSize: "0.68rem", color: "#667781" }}>Add a caption below or hit send</div>
                </div>
              </div>
              <button
                type="button"
                onClick={clearAttachment}
                style={{ background: "none", border: "none", color: "#dc2626", cursor: "pointer", padding: 4 }}
              >
                <i className="fas fa-times"></i>
              </button>
            </div>
          )}

          {/* WhatsApp Composer */}
          <form
            onSubmit={handleSendChat}
            className="chat-input-bar"
            style={{ padding: "10px 14px", borderTop: "1px solid #e9edef", display: "flex", gap: 10, background: "#f0f2f5", alignItems: "center" }}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              onChange={handleFilePick}
              style={{ display: "none" }}
            />
            {!editingMsg && (
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                data-tooltip="Share photo"
                aria-label="Share photo"
                style={{
                  width: 38,
                  height: 38,
                  borderRadius: "50%",
                  border: "none",
                  background: "#ffffff",
                  color: "#54656f",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  cursor: "pointer",
                  flexShrink: 0,
                  boxShadow: "0 1px 2px rgba(11, 20, 26, 0.08)",
                }}
              >
                <i className="fas fa-image"></i>
              </button>
            )}
            <input
              type="text"
              placeholder={editingMsg ? "Update your message..." : attachedFile ? "Add a caption (optional)..." : t("typeMessage")}
              autoComplete="off"
              style={{
                flex: 1,
                minWidth: 0,
                borderRadius: 999,
                padding: "9px 16px",
                background: "#ffffff",
                border: "1px solid #e2e8f0",
              }}
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
            />
            <button
              type="submit"
              disabled={sendingChat || (!chatInput.trim() && !attachedFile)}
              style={{
                width: 40,
                height: 40,
                borderRadius: "50%",
                border: "none",
                background: "#008069",
                color: "#ffffff",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                cursor: "pointer",
                flexShrink: 0,
                opacity: sendingChat || (!chatInput.trim() && !attachedFile) ? 0.5 : 1,
              }}
            >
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
