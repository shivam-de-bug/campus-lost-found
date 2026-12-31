import { useState } from "react";
import API from "../api/apiClient";
import { useToast } from "./ToastContext";

const HANDOVER_POINT = "Gate 1 Security Desk";

export default function ClaimVerifyModal({ item, onClose, onSubmitted }) {
  const toast = useToast();
  const [step, setStep] = useState("init"); // init -> questions -> result | blocked
  const [blockedReason, setBlockedReason] = useState("");
  const [claimId, setClaimId] = useState(null);
  const [questions, setQuestions] = useState([]);
  const [answers, setAnswers] = useState([]);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const isBlockedError = (message) => {
    const m = (message || "").toLowerCase();
    return m.includes("already attempted") || m.includes("guard");
  };

  const handleStart = async () => {
    setLoading(true);
    try {
      const data = await API.startClaim(item.filename);
      setClaimId(data.claim_id);
      setQuestions(data.questions || []);
      setAnswers((data.questions || []).map(() => ""));
      setStep("questions");
    } catch (err) {
      if (isBlockedError(err.message)) {
        setBlockedReason(err.message);
        setStep("blocked");
      } else {
        toast.error(`Could not start the check: ${err.message}. Please try again.`);
      }
    } finally {
      setLoading(false);
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (answers.some((a) => !a.trim())) {
      toast.warning("Please answer all questions before submitting");
      return;
    }
    setLoading(true);
    try {
      const res = await API.submitClaim(claimId, answers);
      setResult(res);
      setStep("result");
      toast.success("Your answers were submitted.");
      if (onSubmitted) onSubmitted();
    } catch (err) {
      if (isBlockedError(err.message)) {
        setBlockedReason(err.message);
        setStep("blocked");
      } else {
        toast.error(`Your answers were not submitted: ${err.message}. Please try again.`);
      }
    } finally {
      setLoading(false);
    }
  };

  const answeredCount = answers.filter((a) => a.trim()).length;
  const total = questions.length;
  const verified = result && !result.contested && (result.auto_approved || result.recommendation === "accept");

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="claim-verify-title"
      style={{
        position: "fixed", inset: 0, background: "rgba(0,0,0,0.7)", zIndex: 9999,
        display: "flex", alignItems: "center", justifyContent: "center", padding: 16
      }}
    >
      <div className="card" style={{ maxWidth: 520, width: "100%", maxHeight: "90vh", overflowY: "auto", borderRadius: "var(--radius-2xl)" }}>
        <div className="card-body" style={{ padding: "var(--space-6)" }}>
          <div className="flex justify-between items-center mb-4">
            <h3 id="claim-verify-title" style={{ margin: 0, fontWeight: 800 }}>
              <i className="fas fa-shield-check" style={{ color: "var(--primary-light)", marginRight: 8 }}></i>
              Verify you own this item
            </h3>
            <button onClick={onClose} className="btn-icon" aria-label="Close verification">
              <i className="fas fa-times"></i>
            </button>
          </div>

          {step === "init" && (
            <div className="space-y-4">
              <p style={{ fontSize: "0.9rem", color: "var(--text-secondary)", margin: 0 }}>
                To claim <strong>{item.description || item.filename}</strong>, answer 3–5 short questions about it. Use what only the owner would know.
              </p>
              <ul style={{ margin: 0, paddingLeft: 18, fontSize: "0.82rem", color: "var(--text-muted)", lineHeight: 1.6 }}>
                <li>Takes about 2 minutes.</li>
                <li>A guard makes the final decision, so answer honestly.</li>
              </ul>
              <button onClick={handleStart} disabled={loading} className="btn-primary btn-full">
                {loading ? "Preparing your questions…" : "Start verification"}
              </button>
            </div>
          )}

          {step === "questions" && (
            <form onSubmit={handleSubmit} className="space-y-4">
              <div>
                <div className="flex justify-between" style={{ fontSize: "0.78rem", fontWeight: 700, marginBottom: 6 }}>
                  <span>Answered {answeredCount} of {total}</span>
                  <span style={{ color: "var(--text-muted)", fontWeight: 600 }}>{total - answeredCount} left</span>
                </div>
                <div
                  role="progressbar"
                  aria-valuemin={0}
                  aria-valuemax={total}
                  aria-valuenow={answeredCount}
                  style={{ height: 6, borderRadius: 999, background: "var(--bg-elevated)", overflow: "hidden" }}
                >
                  <div style={{
                    width: total ? `${(answeredCount / total) * 100}%` : "0%",
                    height: "100%",
                    background: "#0f766e",
                    transition: "width 200ms ease",
                  }} />
                </div>
              </div>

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
                    placeholder="Type your answer"
                  />
                </div>
              ))}
              <button type="submit" disabled={loading} className="btn-primary btn-full">
                {loading ? "Checking your answers…" : "Submit answers"}
              </button>
            </form>
          )}

          {step === "blocked" && (
            <div className="space-y-4">
              <div style={{ padding: 16, borderRadius: 12, background: "#fef2f2", border: "1px solid #fecaca", color: "#991b1b" }}>
                <p style={{ margin: 0, fontWeight: 700, fontSize: "0.95rem" }}>
                  <i className="fas fa-user-shield mr-2"></i>Claim this item in person
                </p>
                <p style={{ margin: "6px 0 0", fontSize: "0.85rem", lineHeight: 1.5 }}>
                  {blockedReason || "You've already completed the online check for this item."}
                </p>
              </div>
              <p style={{ fontSize: "0.85rem", color: "var(--text-secondary)", margin: 0 }}>
                <strong>Next step:</strong> go to the {HANDOVER_POINT} with your student ID. A guard will hand it over.
              </p>
              <button onClick={onClose} className="btn-primary btn-full" style={{ background: "#0f766e" }}>Close</button>
            </div>
          )}

          {step === "result" && result && (
            <div className="space-y-4">
              <div style={{
                padding: 14,
                borderRadius: 12,
                background: verified ? "var(--success-subtle)" : result.recommendation === "reject" ? "#fef2f2" : "rgba(59,130,246,0.1)",
                border: verified ? "1px solid var(--success)" : result.recommendation === "reject" ? "1px solid #fecaca" : "1px solid rgba(59,130,246,0.3)"
              }}>
                <p style={{ margin: 0, fontWeight: 700, color: verified ? "#065f46" : result.recommendation === "reject" ? "#991b1b" : "#1e3a8a" }}>
                  {verified
                    ? "Your answers match this item"
                    : result.recommendation === "reject"
                    ? "We couldn't confirm ownership online"
                    : "Your claim is with a guard"}
                </p>
              </div>

              {result.auto_approved && item.filename && (
                <div style={{ padding: 12, borderRadius: 12, border: "1px solid var(--border)", background: "#f8fafc" }}>
                  <div style={{ fontSize: "0.78rem", fontWeight: 700, color: "#0f172a", marginBottom: 8 }}>
                    Check the photo matches your item:
                  </div>
                  <img
                    src={API.getImageUrl(item.filename)}
                    alt={item.description || "Item to verify"}
                    style={{ width: "100%", maxHeight: 220, objectFit: "contain", borderRadius: 10, background: "#ffffff", border: "1px solid #e2e8f0" }}
                  />
                </div>
              )}

              <div style={{ padding: 12, borderRadius: 12, background: "#f8fafc", border: "1px solid var(--border)", fontSize: "0.85rem", color: "var(--text-secondary)", lineHeight: 1.5 }}>
                <strong style={{ color: "#0f172a" }}>Next step: </strong>
                {verified
                  ? <>visit the {HANDOVER_POINT} with your student ID to collect the item.</>
                  : result.recommendation === "reject"
                  ? <>visit the {HANDOVER_POINT} with your student ID. A guard will verify it with you in person.</>
                  : <>a guard will review your answers. You'll get a notification when it's decided.</>}
              </div>

              <button onClick={onClose} className="btn-primary btn-full" style={{ background: "#0f766e" }}>
                {verified ? "Got it" : "Done"}
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
