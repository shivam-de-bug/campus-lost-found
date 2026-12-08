import { useState, useEffect } from "react";
import API from "../api/apiClient";
import { useToast } from "./ToastContext";

export default function CampusChat() {
  const toast = useToast();
  const currentUser = API.getCurrentUser() || { email: "anonymous" };
  const [mobileChatView, setMobileChatView] = useState("list");
  const [chatThreads, setChatThreads] = useState([]);
  const [activeThread, setActiveThread] = useState(null);
  const [chatMessages, setChatMessages] = useState([]);
  const [chatInput, setChatInput] = useState("");
  const [sendingChat, setSendingChat] = useState(false);

  const loadThreads = async () => {
    try {
      const d = await API.getChatThreads();
      const threads = d.threads || [];
      setChatThreads(threads);
      if (threads.length > 0 && !activeThread) {
        selectThread(threads[0].thread_id);
      }
    } catch {}
  };

  useEffect(() => {
    loadThreads();
  }, []);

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
      <div className={`card chat-workspace view-${mobileChatView}`}>
        <div className="chat-list-pane">
          <div style={{ padding: "0 var(--space-4) var(--space-3)", borderBottom: "1px solid var(--border-subtle)" }}>
            <h3 style={{ fontSize: "1.1rem", margin: 0 }}>Conversations</h3>
          </div>
          <div style={{ flex: 1, overflowY: "auto", marginTop: "var(--space-2)" }}>
            {chatThreads.map((t) => (
              <div
                key={t.thread_id}
                onClick={() => selectThread(t.thread_id)}
                style={{
                  padding: "var(--space-3) var(--space-4)",
                  background: activeThread === t.thread_id ? "var(--bg-hover)" : "transparent",
                  cursor: "pointer",
                  borderBottom: "1px solid var(--border-subtle)",
                  transition: "background var(--transition-fast)",
                }}
              >
                <div className="flex justify-between items-center">
                  <span style={{ fontSize: "0.8rem", fontWeight: 700, color: activeThread === t.thread_id ? "var(--primary-light)" : "var(--text-primary)" }}>
                    {t.name}
                  </span>
                  <span className="badge badge-info" style={{ fontSize: "0.6rem" }}>{t.count}</span>
                </div>
                <p style={{ fontSize: "0.7rem", color: "var(--text-muted)", marginTop: 4 }} className="truncate">{t.last_msg}</p>
              </div>
            ))}
          </div>
        </div>

        <div className="chat-window-pane">
          <div style={{ padding: "var(--space-4)", borderBottom: "1px solid var(--border)", display: "flex", alignItems: "center", gap: 12 }}>
            <button onClick={() => setMobileChatView("list")} className="chat-back-btn">
              <i className="fas fa-arrow-left"></i>
            </button>
            <div style={{ width: 10, height: 10, borderRadius: "50%", background: "var(--success)" }}></div>
            <span style={{ fontSize: "0.85rem", fontWeight: 700, color: "var(--text-primary)" }}>
              {chatThreads.find((t) => t.thread_id === activeThread)?.name || "Campus Desk"}
            </span>
          </div>

          <div style={{ flex: 1, overflowY: "auto", padding: "var(--space-4)", display: "flex", flexDirection: "column", gap: 12 }}>
            {chatMessages.length === 0 ? (
              <p style={{ textAlign: "center", color: "var(--text-muted)", fontSize: "0.82rem", marginTop: 24 }}>
                No messages yet. Start the conversation below!
              </p>
            ) : chatMessages.map((m) => {
              const isMine = m.sender_email === currentUser.email;
              return (
                <div
                  key={m.id}
                  style={{
                    alignSelf: isMine ? "flex-end" : "flex-start",
                    background: isMine ? "var(--primary-subtle)" : "var(--bg-surface)",
                    padding: "10px 14px",
                    borderRadius: isMine ? "var(--radius-lg) 0 var(--radius-lg) var(--radius-lg)" : "0 var(--radius-lg) var(--radius-lg) var(--radius-lg)",
                    maxWidth: "80%",
                    border: isMine ? "1px solid rgba(59,130,246,0.3)" : "1px solid var(--border)",
                  }}
                >
                  <p style={{ fontSize: "0.68rem", fontWeight: 700, color: "var(--primary-light)", margin: "0 0 2px" }}>
                    {m.sender_name} ({m.sender_role})
                  </p>
                  <p style={{ fontSize: "0.82rem", margin: 0, color: "var(--text-primary)" }}>{m.body}</p>
                  <span style={{ fontSize: "0.6rem", color: "var(--text-muted)", display: "block", marginTop: 4, textAlign: "right" }}>
                    {new Date(m.created_at * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
                  </span>
                </div>
              );
            })}
          </div>

          <form onSubmit={handleSendChat} style={{ padding: "var(--space-4)", borderTop: "1px solid var(--border)", display: "flex", gap: 12 }}>
            <input
              type="text"
              placeholder="Type a message..."
              style={{ flex: 1 }}
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
            />
            <button type="submit" disabled={sendingChat || !chatInput.trim()} className="btn-primary" style={{ padding: "0 var(--space-4)" }}>
              <i className={sendingChat ? "fas fa-circle-notch fa-spin" : "fas fa-paper-plane"}></i>
            </button>
          </form>
        </div>
      </div>
    </div>
  );
}
