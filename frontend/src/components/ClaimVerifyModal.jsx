import { useEffect, useState } from "react";
import API from "../api/apiClient";
import { useToast } from "./ToastContext";
import Form, { FieldNote, SubmitButton } from "./Form";
import PickupCode from "./PickupCode";
import { CheckCircleIcon, SearchIcon } from "./Icons";
import { useBackCloses } from "../utils/back";
import { fadeInPhoto } from "../utils/motion";

const HANDOVER_POINT = "Gate 1 Security Desk";

// Shows who passed the check the clear photo and asks if the item is theirs.
// "Yes" says where to collect it, "No" where to look next.
function PhotoCheck({ claimId, filename, photo, name, confirmed, pickup: known, notReceived, onChat, onAnswered, onClose, onBrowse, onReportLost }) {
  const toast = useToast();
  const [answer, setAnswer] = useState(confirmed ? "yes" : null);
  const [busy, setBusy] = useState(false);
  const [pickup, setPickup] = useState(known); // null = a guard has to decide; undefined from an older server

  const [coming, setComing] = useState(notReceived); // approved, but its finder still has it

  const reply = async (isMine) => {
    setBusy(true);
    try {
      const saved = await API.confirmClaim(claimId, isMine);
      setPickup(saved.pickup);
      setComing(saved.not_received);
      onAnswered?.();
      toast.clear();
      setAnswer(isMine ? "yes" : "no");
    } catch (err) {
      toast.failed("Could not save your answer", err);
    } finally {
      setBusy(false);
    }
  };

  if (answer === "no") {
    return (
      <div key="no" className="photo-check">
        <SearchIcon size={34} />
        <h4>Not your item, thanks for checking</h4>
        <p>Yours may be another item in the list. If you can&apos;t find it, it may not be on the site yet. Report it as lost and we&apos;ll alert you when something similar turns up.</p>
        <div className="photo-check-buttons">
          <button type="button" className="btn-primary" onClick={onBrowse}>See other items</button>
          <button type="button" className="line-btn" onClick={onReportLost}>Report it as lost</button>
        </div>
      </div>
    );
  }
  return (
    <div key={answer || "ask"} className="photo-check">
      {photo && <img src={photo} alt={name} onLoad={fadeInPhoto} />}
      {answer === "yes" && pickup ? (
        <>
          <h4><CheckCircleIcon size={20} /> Ready to collect</h4>
          <PickupCode pickup={pickup} filename={filename} onChat={onChat} />
          <div className="photo-check-buttons"><button type="button" className="btn-primary" onClick={onClose}>Got it</button></div>
        </>
      ) : answer === "yes" && coming ? (
        <>
          <h4><CheckCircleIcon size={20} /> Approved, it&apos;s yours</h4>
          <p>Its finder hasn&apos;t handed it in yet. We asked them to, and we&apos;ll tell you as soon as you can collect it.</p>
          <div className="photo-check-buttons"><button type="button" className="btn-primary" onClick={onClose}>Got it</button></div>
        </>
      ) : answer === "yes" && pickup === null ? (
        <>
          <h4>A guard will check your claim</h4>
          <p>Your answers match, but someone else has asked for this item too. Visit the {HANDOVER_POINT} with your student ID.</p>
          <div className="photo-check-buttons"><button type="button" className="btn-primary" onClick={onClose}>Got it</button></div>
        </>
      ) : answer === "yes" ? (
        <>
          <h4><CheckCircleIcon size={20} /> Collect it from the {HANDOVER_POINT}</h4>
          <p>Bring your student ID. A guard will make a final check and hand it over.</p>
          <div className="photo-check-buttons"><button type="button" className="btn-primary" onClick={onClose}>Got it</button></div>
        </>
      ) : (
        <>
          <h4>Is this your item?</h4>
          <p>Your answers match. Look at the photo closely before you answer.</p>
          <div className="photo-check-buttons">
            <button type="button" className="btn-primary" disabled={busy} onClick={() => reply(true)}>Yes, it&apos;s mine</button>
            <button type="button" className="line-btn" disabled={busy} onClick={() => reply(false)}>No, it&apos;s not</button>
          </div>
        </>
      )}
    </div>
  );
}

// `resume` goes on with a claim that was started before, without the introduction.
export default function ClaimVerifyModal({ item, resume = false, onClose, onSubmitted, onChat, onBrowse, onReportLost }) {
  const toast = useToast();
  useBackCloses(onClose);
  const [step, setStep] = useState("init"); // init -> questions -> photo | result | blocked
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
    toast.clear();
    setLoading(true);
    try {
      const data = await API.startClaim(item.filename);
      setClaimId(data.claim_id);
      if (data.check_photo) { // passed earlier
        setResult(data);
        setStep("photo");
        return;
      }
      setQuestions(data.questions || []);
      setAnswers((data.questions || []).map(() => ""));
      setStep("questions");
    } catch (err) {
      if (isBlockedError(err.message)) {
        setBlockedReason(err.message);
        setStep("blocked");
      } else {
        toast.failed("Could not start the check", err);
      }
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (!resume) return;
    const timer = setTimeout(handleStart, 0);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- once, when it opens
  }, []);

  const handleSubmit = async (e) => {
    e.preventDefault();
    toast.clear();
    setLoading(true);
    try {
      const res = await API.submitClaim(claimId, answers);
      setResult(res);
      setStep(res.check_photo ? "photo" : "result");
      if (onSubmitted) onSubmitted();
    } catch (err) {
      if (isBlockedError(err.message)) {
        setBlockedReason(err.message);
        setStep("blocked");
      } else {
        toast.failed("Could not send your answers", err);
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
      className="claim-overlay"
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
              <i className="fas fa-shield-halved" style={{ color: "var(--primary-light)", marginRight: 8 }}></i>
              Verify you own this item
            </h3>
            <button onClick={onClose} className="btn-icon" aria-label="Close verification">
              <i className="fas fa-times"></i>
            </button>
          </div>

          {step === "init" && (resume ? (
            <button type="button" onClick={handleStart} disabled={loading} className="btn-primary btn-full">{loading ? "Opening your claim…" : "Continue your claim"}</button>
          ) : (
            <div className="space-y-4">
              <p style={{ fontSize: "0.9rem", color: "var(--text-secondary)", margin: 0 }}>
                To claim <strong>{item.description || "this item"}</strong>, answer 3–5 short questions about it. Use what only the owner would know.
              </p>
              <ul style={{ margin: 0, paddingLeft: 18, fontSize: "0.82rem", color: "var(--text-muted)", lineHeight: 1.6 }}>
                <li>Takes about 2 minutes.</li>
                <li>The guard checks your college ID when you collect it, so answer honestly.</li>
              </ul>
              <button onClick={handleStart} disabled={loading} className="btn-primary btn-full">
                {loading ? "Preparing your questions…" : "Start verification"}
              </button>
            </div>
          ))}

          {step === "questions" && (
            <Form onSubmit={handleSubmit} className="space-y-4">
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
                    background: "#047857",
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
                    name={`answer-${idx}`}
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
                  <FieldNote name={`answer-${idx}`}>Answer this question</FieldNote>
                </div>
              ))}
              <SubmitButton disabled={loading} className="btn-primary btn-full">
                {loading ? "Checking your answers…" : "Submit answers"}
              </SubmitButton>
            </Form>
          )}

          {step === "blocked" && (
            <div className="space-y-4">
              <div style={{ padding: 16, borderRadius: 12, background: "var(--c-red-soft)", border: "1px solid var(--c-line-red)", color: "var(--c-red)" }}>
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
              <button onClick={onClose} className="btn-primary btn-full" style={{ background: "#047857" }}>Close</button>
            </div>
          )}

          {step === "photo" && (
            <PhotoCheck claimId={claimId} filename={item.filename} photo={result.clearPhoto} name={item.description || "The item"} confirmed={result.confirmed} pickup={result.pickup} notReceived={result.confirmed && result.not_received} onChat={onChat} onAnswered={onSubmitted} onClose={onClose} onBrowse={onBrowse} onReportLost={onReportLost} />
          )}

          {step === "result" && result && (
            <div className="space-y-4">
              <div style={{
                padding: 14,
                borderRadius: 12,
                background: verified ? "var(--success-subtle)" : result.recommendation === "reject" ? "var(--c-red-soft)" : "rgba(59,130,246,0.1)",
                border: verified ? "1px solid var(--success)" : result.recommendation === "reject" ? "1px solid var(--c-line-red)" : "1px solid rgba(59,130,246,0.3)"
              }}>
                <p style={{ margin: 0, fontWeight: 700, color: verified ? "var(--c-green-deep)" : result.recommendation === "reject" ? "var(--c-red)" : "var(--c-blue)" }}>
                  {verified
                    ? "Your answers match this item"
                    : result.recommendation === "reject"
                    ? "We couldn't confirm ownership online"
                    : "Your claim is with a guard"}
                </p>
              </div>

              <div style={{ padding: 12, borderRadius: 12, background: "var(--c-soft)", border: "1px solid var(--border)", fontSize: "0.85rem", color: "var(--text-secondary)", lineHeight: 1.5 }}>
                <strong style={{ color: "var(--c-ink)" }}>Next step: </strong>
                {verified
                  ? <>visit the {HANDOVER_POINT} with your student ID to collect the item.</>
                  : result.recommendation === "reject"
                  ? <>visit the {HANDOVER_POINT} with your student ID. A guard will verify it with you in person.</>
                  : <>a guard will review your answers. You'll get a notification when it's decided.</>}
              </div>

              <button onClick={onClose} className="btn-primary btn-full" style={{ background: "#047857" }}>
                {verified ? "Got it" : "Done"}
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
