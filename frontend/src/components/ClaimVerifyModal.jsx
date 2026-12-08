import { useState } from "react";
import API from "../api/apiClient";
import { useToast } from "./ToastContext";

export default function ClaimVerifyModal({ item, onClose, onSubmitted }) {
  const toast = useToast();
  const [step, setStep] = useState("init"); // init -> questions -> result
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
      toast.error(err.message);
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
      toast.error(err.message);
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

          {step === "result" && result && (
            <div className="space-y-4">
              <div style={{
                padding: 14,
                borderRadius: 12,
                background: result.auto_approved ? "var(--success-subtle)" : "rgba(59,130,246,0.1)",
                border: result.auto_approved ? "1px solid var(--success)" : "1px solid rgba(59,130,246,0.3)"
              }}>
                <p style={{ margin: 0, fontWeight: 700 }}>
                  {result.auto_approved ? "Auto-Approved (≥ 90% Gate)" : `Agent Assessment: ${String(result.recommendation || "").toUpperCase()}`} ({Math.round((result.confidence || 0) * 100)}% confidence)
                </p>
                <p style={{ margin: "6px 0 0", fontSize: "0.85rem", color: "var(--text-secondary)" }}>{result.reasoning}</p>
              </div>
              <p style={{ fontSize: "0.8rem", color: "var(--text-muted)" }}>
                {result.auto_approved
                  ? "Your claim passed the 90% confidence gate! Please visit the Security Desk with your student ID for physical handover."
                  : "Your claim is below the 90% auto-approve threshold and has been routed to the Campus Admin for final review."}
              </p>
              <button onClick={onClose} className="btn-secondary btn-full">Done</button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
