import { useState } from "react";
import API from "../api/apiClient";
import { useToast } from "./ToastContext";

export default function ClaimVerifyModal({ item, onClose, onSubmitted }) {
  const toast = useToast();
  const [step, setStep] = useState("init"); // init -> questions -> result | blocked
  const [blockedReason, setBlockedReason] = useState("");
  const [claimId, setClaimId] = useState(null);
  const [questions, setQuestions] = useState([]);
  const [answers, setAnswers] = useState([]);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const handleStart = async () => {
    setLoading(true);
    try {
      const data = await API.startClaim(item.filename);
      setClaimId(data.claim_id);
      setQuestions(data.questions || []);
      setAnswers((data.questions || []).map(() => ""));
      setStep("questions");
    } catch (err) {
      if ((err.message || "").toLowerCase().includes("already attempted") || (err.message || "").toLowerCase().includes("guard")) {
        setBlockedReason(err.message);
        setStep("blocked");
      } else {
        toast.error(err.message);
      }
    } finally {
      setLoading(false);
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (answers.some((a) => !a.trim())) {
      toast.warning("Please answer all verification questions");
      return;
    }
    setLoading(true);
    try {
      const res = await API.submitClaim(claimId, answers);
      setResult(res);
      setStep("result");
      toast.success("Claim submitted for Admin review!");
      if (onSubmitted) onSubmitted();
    } catch (err) {
      if ((err.message || "").toLowerCase().includes("already attempted") || (err.message || "").toLowerCase().includes("guard")) {
        setBlockedReason(err.message);
        setStep("blocked");
      } else {
        toast.error(err.message);
      }
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{
      position: "fixed", inset: 0, background: "rgba(0,0,0,0.7)", zIndex: 9999,
      display: "flex", alignItems: "center", justifyContent: "center", padding: 16
    }}>
      <div className="card" style={{ maxWidth: 520, width: "100%", maxHeight: "90vh", overflowY: "auto", borderRadius: "var(--radius-2xl)" }}>
        <div className="card-body" style={{ padding: "var(--space-6)" }}>
          <div className="flex justify-between items-center mb-4">
            <h3 style={{ margin: 0, fontWeight: 800 }}>
              <i className="fas fa-shield-check" style={{ color: "var(--primary-light)", marginRight: 8 }}></i>
              AI Ownership Verification
            </h3>
            <button onClick={onClose} className="btn-icon"><i className="fas fa-times"></i></button>
          </div>

          {step === "init" && (
            <div className="space-y-4">
              <p style={{ fontSize: "0.9rem", color: "var(--text-secondary)" }}>
                To claim <strong>{item.description || item.filename}</strong>, our AI Verification Agent will ask you 3-5 ownership questions. A human admin makes the final approval decision.
              </p>
              <button onClick={handleStart} disabled={loading} className="btn-primary btn-full">
                {loading ? "Generating Questions..." : "Start Ownership Interview"}
              </button>
            </div>
          )}

          {step === "questions" && (
            <form onSubmit={handleSubmit} className="space-y-4">
              {questions.map((q, idx) => (
                <div key={idx}>
                  <label style={{ display: "block", fontSize: "0.8rem", fontWeight: 700, marginBottom: 6 }}>
                    {idx + 1}. {q}
                  </label>
                  <textarea
                    rows="2"
                    required
                    value={answers[idx] || ""}
                    onChange={(e) => {
                      const next = [...answers];
                      next[idx] = e.target.value;
                      setAnswers(next);
                    }}
                    placeholder="Your answer..."
                  />
                </div>
              ))}
              <button type="submit" disabled={loading} className="btn-primary btn-full">
                {loading ? "Evaluating..." : "Submit Answers for Review"}
              </button>
            </form>
          )}

          {step === "blocked" && (
            <div className="space-y-4">
              <div style={{
                padding: 16,
                borderRadius: 12,
                background: "#fef2f2",
                border: "1px solid #fecaca",
                color: "#991b1b",
              }}>
                <p style={{ margin: 0, fontWeight: 700, fontSize: "0.95rem" }}>
                  <i className="fas fa-user-shield mr-2"></i>In-Person Verification Required
                </p>
                <p style={{ margin: "6px 0 0", fontSize: "0.85rem", lineHeight: 1.5 }}>
                  {blockedReason || "You have already attempted the AI interview for this item. Please claim it by meeting a Security Guard in person with your campus ID."}
                </p>
              </div>
              <button onClick={onClose} className="btn-primary btn-full" style={{ background: "#0f766e" }}>Close</button>
            </div>
          )}

          {step === "result" && result && (
            <div className="space-y-4">
              <div style={{
                padding: 14,
                borderRadius: 12,
                background: result.auto_approved ? "var(--success-subtle)" : result.recommendation === "reject" ? "#fef2f2" : "rgba(59,130,246,0.1)",
                border: result.auto_approved ? "1px solid var(--success)" : result.recommendation === "reject" ? "1px solid #fecaca" : "1px solid rgba(59,130,246,0.3)"
              }}>
                <p style={{ margin: 0, fontWeight: 700, color: result.auto_approved ? "#065f46" : result.recommendation === "reject" ? "#991b1b" : "#1e3a8a" }}>
                  {result.auto_approved ? "AI can surely say" : "AI cannot surely say"}
                </p>
              </div>
              {(result.auto_approved || result.recommendation === "accept") && item.filename && (
                <div style={{
                  padding: 12,
                  borderRadius: 12,
                  border: "1px solid var(--border)",
                  background: "#f8fafc",
                }}>
                  <div style={{ fontSize: "0.78rem", fontWeight: 700, color: "#0f172a", marginBottom: 8 }}>
                    Confirm this is your item before visiting the Security Desk:
                  </div>
                  <img
                    src={API.getImageUrl(item.filename)}
                    alt={item.description || "Verified item"}
                    style={{
                      width: "100%",
                      maxHeight: 220,
                      objectFit: "contain",
                      borderRadius: 10,
                      background: "#ffffff",
                      border: "1px solid #e2e8f0",
                    }}
                  />
                </div>
              )}
              <p style={{ fontSize: "0.82rem", color: result.recommendation === "reject" ? "#991b1b" : "var(--text-muted)", fontWeight: result.recommendation === "reject" ? 600 : 400 }}>
                {result.auto_approved
                  ? "Your ownership verification is approved! Please visit the Security Desk with your student ID for physical handover."
                  : result.recommendation === "reject"
                  ? "Please claim this item in person by meeting a Security Guard with your campus ID."
                  : "Your claim has been routed to the Security Guard for verification."}
              </p>
              <button onClick={onClose} className="btn-primary btn-full" style={{ background: "#0f766e" }}>
                {(result.auto_approved || result.recommendation === "accept") ? "Yes, That's Mine — Done" : "Done"}
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
