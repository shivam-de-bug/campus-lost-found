import { useState, useEffect, useRef } from "react";
import API from "../api/apiClient";
import { useToast } from "./ToastContext";

export default function CampusChat() {
  const toast = useToast();
  const currentUser = API.getCurrentUser() || { email: "anonymous" };
  const isStaff = currentUser.role === "admin" || currentUser.role === "guard";
  const [mobileChatView, setMobileChatView] = useState("list");
  const [chatThreads, setChatThreads] = useState([]);
  const [activeThread, setActiveThread] = useState(null);
  const [chatMessages, setChatMessages] = useState([]);
  const [chatInput, setChatInput] = useState("");
  const [sendingChat, setSendingChat] = useState(false);
  const [showUserPicker, setShowUserPicker] = useState(false);
  const [platformUsers, setPlatformUsers] = useState([]);
  const [userSearch, setUserSearch] = useState("");
  const messagesEndRef = useRef(null);

  const loadThreads = async () => {
    try {
      const d = await API.getChatThreads();
      const threads = d.threads || [];
      setChatThreads(threads);
      if (threads.length > 0 && !activeThread) {
        const firstId = threads[0].thread_id;
        setActiveThread(firstId);
        try {
          const msgs = await API.getChatMessages(firstId);
          setChatMessages(msgs.messages || []);
        } catch {}
      }
    } catch {}
  };

  useEffect(() => {
    loadThreads();
    if (isStaff) {
      API.getUsers().then((d) => setPlatformUsers(d.users || [])).catch(() => {});
    }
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
      try {
        const d = await API.getChatMessages(activeThread);
        setChatMessages(d.messages || []);
      } catch {}
    }, 5000);
    return () => clearInterval(timer);
  }, [activeThread]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [chatMessages]);

  const formatThreadTitle = (thread) => {
    if (!thread) return "Campus Desk";
    const tid = thread.thread_id || "";
    if (currentUser.role === "student" || !currentUser.role) {
      if (tid.startsWith("guard_")) return "Security Guard (Direct)";
      if (tid.startsWith("admin_") || tid.startsWith("support_")) return "Campus Admin (Direct)";
      if (tid === "gate_desk") return "Gate 1 Guard Desk";
    }
    return thread.name;
  };

  const selectThread = async (threadId) => {
    setActiveThread(threadId);
    setMobileChatView("chat");
    try {
      const d = await API.getChatMessages(threadId);
      setChatMessages(d.messages || []);
    } catch {}
  };

  const handleSendChat = async (e) => {
    e.preventDefault();
    if (!chatInput.trim() || !activeThread) return;
    setSendingChat(true);
    try {
      await API.sendChatMessage(activeThread, chatInput.trim());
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

  return (
    <div className="animate-slide-up max-w-4xl mx-auto">
      <div className="mb-4 desktop-only-block">
        <h2 style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "1.6rem", margin: 0, display: "flex", alignItems: "center", gap: 10 }}>
          <i className="fas fa-comments" style={{ color: "var(--primary)" }}></i>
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

      <div className={`card chat-workspace view-${mobileChatView}`} style={{ borderRadius: "var(--radius-xl)" }}>
        <div className="chat-list-pane" style={{ background: "#f8fafc" }}>
          <div style={{ padding: "12px var(--space-4)", borderBottom: "1px solid var(--border)", display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
            <h3 style={{ fontSize: "1rem", fontWeight: 700, margin: 0 }}>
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
                style={{ padding: "5px 10px", fontSize: "0.72rem", borderRadius: 999, background: showUserPicker ? undefined : "#0f766e" }}
              >
                <i className={`fas ${showUserPicker ? "fa-times" : "fa-plus"} mr-1`}></i>
                {showUserPicker ? "Cancel" : "New Chat"}
              </button>
            )}
          </div>

          {showUserPicker && isStaff ? (
            <div style={{ flex: 1, minHeight: 0, display: "flex", flexDirection: "column", overflow: "hidden" }}>
              <div style={{ padding: "10px 12px", borderBottom: "1px solid var(--border-subtle)" }}>
                <input
                  type="text"
                  placeholder="Search user name, email, or roll..."
                  value={userSearch}
                  onChange={(e) => setUserSearch(e.target.value)}
                  style={{ padding: "7px 10px", fontSize: "0.78rem" }}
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
                      style={{
                        padding: "10px 14px",
                        cursor: "pointer",
                        borderBottom: "1px solid var(--border-subtle)",
                      }}
                    >
                      <div style={{
                        width: 34, height: 34, borderRadius: "50%", background: "#0f766e", color: "#fff",
                        display: "flex", alignItems: "center", justifyContent: "center", fontWeight: 700, fontSize: "0.8rem", flexShrink: 0
                      }}>
                        {(u.name || u.email || "U").charAt(0).toUpperCase()}
                      </div>
                      <div style={{ minWidth: 0, flex: 1 }}>
                        <div className="truncate" style={{ fontWeight: 700, fontSize: "0.82rem" }}>{u.name || u.email}</div>
                        <div className="truncate" style={{ fontSize: "0.7rem", color: "var(--text-muted)" }}>
                          {u.email} · {u.role}
                        </div>
                      </div>
                    </div>
                  ))}
              </div>
            </div>
          ) : (
            <div style={{ flex: 1, overflowY: "auto" }}>
              {chatThreads.map((t) => (
                <div
                  key={t.thread_id}
                  onClick={() => selectThread(t.thread_id)}
                  className="flex items-center gap-3"
                  style={{
                    padding: "12px var(--space-4)",
                    background: activeThread === t.thread_id ? "#f0fdfa" : "transparent",
                    cursor: "pointer",
                    borderBottom: "1px solid var(--border-subtle)",
                    borderLeft: activeThread === t.thread_id ? "3px solid var(--primary)" : "3px solid transparent",
                    transition: "background var(--transition-fast)",
                  }}
                >
                  <div style={{
                    width: 40, height: 40, borderRadius: "50%", background: "#0f766e", color: "#ffffff",
                    display: "flex", alignItems: "center", justifyContent: "center", fontWeight: 700, fontSize: "0.9rem", flexShrink: 0
                  }}>
                    {(t.name || "C").charAt(0).toUpperCase()}
                  </div>
                  <div style={{ flex: 1, minWidth: 0 }}>
                    <div className="flex justify-between items-center gap-2">
                      <span className="truncate" style={{ fontSize: "0.86rem", fontWeight: 700, color: activeThread === t.thread_id ? "var(--primary)" : "var(--text-primary)" }}>
                        {formatThreadTitle(t)}
                      </span>
                      <span className="badge badge-info" style={{ fontSize: "0.62rem", flexShrink: 0 }}>{t.count}</span>
                    </div>
                    <p style={{ fontSize: "0.75rem", color: "var(--text-muted)", margin: "2px 0 0" }} className="truncate">{t.last_msg}</p>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="chat-window-pane">
          <div style={{ padding: "10px 14px", borderBottom: "1px solid var(--border)", display: "flex", alignItems: "center", gap: 10, background: "#ffffff" }}>
            <button onClick={() => setMobileChatView("list")} className="chat-back-btn">
              <i className="fas fa-arrow-left"></i>
            </button>
            <div style={{
              width: 34, height: 34, borderRadius: "50%", background: "#0f766e", color: "#ffffff",
              display: "flex", alignItems: "center", justifyContent: "center", fontWeight: 700, fontSize: "0.82rem", flexShrink: 0
            }}>
              {(chatThreads.find((t) => t.thread_id === activeThread)?.name || "C").charAt(0).toUpperCase()}
            </div>
            <div style={{ minWidth: 0, flex: 1 }}>
              <span className="truncate" style={{ fontSize: "0.9rem", fontWeight: 700, color: "var(--text-primary)", display: "block" }}>
                {formatThreadTitle(chatThreads.find((t) => t.thread_id === activeThread))}
              </span>
              <span style={{ fontSize: "0.7rem", color: "var(--success)", fontWeight: 600 }}>● Online</span>
            </div>
          </div>

          <div className="chat-messages-area" style={{ flex: 1, overflowY: "auto", padding: "14px", display: "flex", flexDirection: "column", gap: 10, background: "#ffffff" }}>
            {chatMessages.length === 0 ? (
              <div style={{
                margin: "auto",
                maxWidth: 280,
                padding: "10px 14px",
                borderRadius: 12,
                background: "rgba(255, 255, 255, 0.92)",
                color: "var(--text-secondary)",
                fontSize: "0.78rem",
                textAlign: "center",
                boxShadow: "0 1px 3px rgba(15, 23, 42, 0.08)",
              }}>
                <i className="fas fa-shield-halved mr-1" style={{ color: "#0f766e" }}></i>
                Message IIITD Security &amp; Admin Desk for help with lost or found items.
              </div>
            ) : chatMessages.map((m) => {
              const isMine = m.sender_email === currentUser.email;
              return (
                <div
                  key={m.id}
                  style={{
                    alignSelf: isMine ? "flex-end" : "flex-start",
                    background: isMine ? "#0f766e" : "#ffffff",
                    color: isMine ? "#ffffff" : "#0f172a",
                    padding: "9px 13px",
                    borderRadius: isMine ? "14px 2px 14px 14px" : "2px 14px 14px 14px",
                    maxWidth: "80%",
                    boxShadow: "0 1px 2px rgba(15,23,42,0.08)",
                  }}
                >
                  {!isMine && (
                    <p style={{ fontSize: "0.66rem", fontWeight: 700, color: "#0f766e", margin: "0 0 2px" }}>
                      {m.sender_name} ({m.sender_role})
                    </p>
                  )}
                  <p style={{ fontSize: "0.86rem", margin: 0, lineHeight: 1.4 }}>{m.body}</p>
                  <span style={{ fontSize: "0.6rem", opacity: 0.78, display: "flex", alignItems: "center", justifyContent: "flex-end", gap: 4, marginTop: 4 }}>
                    {new Date(m.created_at * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
                    {isMine && <i className="fas fa-check-double" style={{ fontSize: "0.58rem" }}></i>}
                  </span>
                </div>
              );
            })}
            <div ref={messagesEndRef} />
          </div>

          <form onSubmit={handleSendChat} className="chat-input-bar" style={{ padding: "var(--space-4)", borderTop: "1px solid var(--border)", display: "flex", gap: 12, background: "#f8fafc", alignItems: "center" }}>
            <input
              type="text"
              placeholder="Type a message..."
              autoComplete="off"
              style={{ flex: 1, minWidth: 0 }}
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
            />
            <button type="submit" disabled={sendingChat || !chatInput.trim()} className="btn-primary chat-send-btn" style={{ width: 42, height: 42, padding: 0, flexShrink: 0 }}>
              <i className={sendingChat ? "fas fa-circle-notch fa-spin" : "fas fa-paper-plane"}></i>
            </button>
          </form>
        </div>
      </div>
    </div>
  );
}
