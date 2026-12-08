import { useState, useEffect, useRef } from "react";
import { useNavigate } from "react-router-dom";
import API from "../api/apiClient";
import { useToast } from "../components/ToastContext";

export default function Login() {
  const navigate = useNavigate();
  const toast = useToast();
  const googleBtnRef = useRef(null);
  const googleClientId = import.meta.env.VITE_GOOGLE_CLIENT_ID || "";
  const [isRegister, setIsRegister] = useState(false);
  const [role, setRole] = useState("student");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [name, setName] = useState("");
  const [rollNumber, setRollNumber] = useState("");
  const [loading, setLoading] = useState(false);

  const handlePreFill = (selectedRole) => {
    setRole(selectedRole);
    if (selectedRole === "student") {
      setEmail("student@iiitd.ac.in");
      setPassword("student123");
      setName("Demo Student");
      setRollNumber("2023504");
    } else if (selectedRole === "guard") {
      setEmail("guard@iiitd.ac.in");
      setPassword("guard123");
      setName("Demo Guard");
      setRollNumber("N/A");
    } else {
      setEmail("admin@iiitd.ac.in");
      setPassword("admin123");
      setName("Demo Admin");
      setRollNumber("N/A");
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!email || !password || (isRegister && (!name || (role === "student" && !rollNumber)))) {
      toast.warning("Please fill in all required fields");
      return;
    }

    setLoading(true);
    try {
      if (isRegister) {
        const data = await API.register(email, password, name, rollNumber, role);
        toast.success("Registration successful! Redirecting...");
        setTimeout(() => redirectUser(data.user.role), 800);
      } else {
        const data = await API.login(email, password);
        toast.success("Login successful! Redirecting...");
        setTimeout(() => redirectUser(data.user.role), 800);
      }
    } catch (err) {
      toast.error(err.message || "An error occurred during authentication");
    } finally {
      setLoading(false);
    }
  };

  const redirectUser = (userRole) => {
    if (userRole === "admin") navigate("/admin");
    else if (userRole === "guard") navigate("/guard");
    else navigate("/");
  };

  useEffect(() => {
    if (!googleClientId) return;
    const script = document.createElement("script");
    script.src = "https://accounts.google.com/gsi/client";
    script.async = true;
    script.defer = true;
    script.onload = () => {
      if (window.google?.accounts?.id && googleBtnRef.current) {
        window.google.accounts.id.initialize({
          client_id: googleClientId,
          callback: async (resp) => {
            setLoading(true);
            try {
              const data = await API.googleLogin(resp.credential);
              toast.success("Signed in with @iiitd.ac.in!");
              setTimeout(() => redirectUser(data.user.role), 600);
            } catch (err) {
              toast.error(err.message || "Google sign-in failed");
            } finally {
              setLoading(false);
            }
          },
        });
        window.google.accounts.id.renderButton(googleBtnRef.current, {
          theme: "outline",
          size: "large",
          width: 360,
          text: "continue_with",
        });
      }
    };
    document.body.appendChild(script);
    return () => {
      if (script.parentNode) script.parentNode.removeChild(script);
    };
  }, [googleClientId]);

  return (
    <div style={{
      minHeight: "100vh",
      background: "#f4f7fb",
      display: "flex",
      alignItems: "center",
      justifyContent: "center",
      padding: "24px 16px",
    }}>
      <div className="card animate-slide-up" style={{
        width: "100%",
        maxWidth: 980,
        borderRadius: 20,
        overflow: "hidden",
        display: "grid",
        gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))",
        padding: 0,
      }}>
        {/* Left Visual Campus Panel */}
        <div style={{
          position: "relative",
          minHeight: 280,
          backgroundImage: "url('/iiitd-campus.jpg')",
          backgroundSize: "cover",
          backgroundPosition: "center",
          display: "flex",
          flexDirection: "column",
          justifyContent: "flex-end",
          padding: 28,
        }}>
          <div style={{
            position: "absolute",
            inset: 0,
            background: "linear-gradient(180deg, rgba(15,23,42,0.12) 0%, rgba(15,23,42,0.82) 100%)",
          }} />
          <div style={{ position: "relative", zIndex: 1, color: "#ffffff" }}>
            <div className="flex items-center gap-2 mb-3">
              <img src="/logo.png" alt="404 Found" style={{ width: 34, height: 34, borderRadius: 8, background: "white", padding: 2 }} />
              <span style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontWeight: 800, fontSize: "1.15rem" }}>
                404 Found
              </span>
            </div>
            <h2 style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", color: "#ffffff", fontSize: "1.55rem", fontWeight: 800, margin: "0 0 8px", lineHeight: 1.2 }}>
              IIITD Smart Lost &amp; Found
            </h2>
            <p style={{ color: "rgba(255,255,255,0.85)", fontSize: "0.84rem", margin: "0 0 16px" }}>
              AI-assisted multimodal item recovery, QR belongings registry, and verified Security Desk handovers.
            </p>
            <div className="flex flex-wrap gap-2">
              {["SigLIP2 + Gemini VLM", "QR Registry", "AI Verification"].map((tag) => (
                <span key={tag} style={{
                  fontSize: "0.7rem",
                  fontWeight: 600,
                  padding: "4px 10px",
                  borderRadius: 999,
                  background: "rgba(255,255,255,0.16)",
                  backdropFilter: "blur(6px)",
                  border: "1px solid rgba(255,255,255,0.25)",
                }}>
                  {tag}
                </span>
              ))}
            </div>
          </div>
        </div>

        {/* Right Auth Form Panel */}
        <div style={{ padding: "32px 28px", background: "#ffffff" }}>
          <div className="tab-switcher mb-5" style={{ width: "100%", maxWidth: "100%" }}>
            <button
              type="button"
              onClick={() => { setIsRegister(false); setEmail(""); setPassword(""); setName(""); setRollNumber(""); }}
              className={!isRegister ? "active" : ""}
            >
              Sign In
            </button>
            <button
              type="button"
              onClick={() => { setIsRegister(true); setEmail(""); setPassword(""); setName(""); setRollNumber(""); }}
              className={isRegister ? "active" : ""}
            >
              Create Account
            </button>
          </div>

          <div style={{ marginBottom: 18 }}>
            <h3 style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "1.3rem", margin: "0 0 4px", color: "#0f172a" }}>
              {isRegister ? "Create your campus account" : "Welcome back"}
            </h3>
            <p style={{ color: "var(--text-muted)", fontSize: "0.82rem", margin: 0 }}>
              {isRegister ? "Register to report or recover belongings on campus" : "Sign in to access your portal"}
            </p>
          </div>

          {/* Role Selector */}
          <div className="mb-4">
            <label style={{ display: "block", fontSize: "0.72rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.04em", color: "var(--text-muted)", marginBottom: 8 }}>
              Role
            </label>
            <div className="grid gap-2" style={{ gridTemplateColumns: "repeat(3, 1fr)" }}>
              {[
                { id: "student", label: "Student", icon: "fa-user-graduate" },
                { id: "guard", label: "Guard", icon: "fa-user-shield" },
                { id: "admin", label: "Admin", icon: "fa-shield-halved" },
              ].map((r) => (
                <button
                  key={r.id}
                  type="button"
                  onClick={() => setRole(r.id)}
                  className={role === r.id ? "btn-primary" : "btn-secondary"}
                  style={{ padding: "8px 6px", fontSize: "0.78rem", display: "flex", alignItems: "center", justifyContent: "center", gap: 6 }}
                >
                  <i className={`fas ${r.icon}`}></i>
                  <span>{r.label}</span>
                </button>
              ))}
            </div>
          </div>

          {/* Quick Demo Fill */}
          <div style={{
            display: "flex", alignItems: "center", justifyContent: "space-between",
            padding: "8px 12px", borderRadius: 10, background: "#f8fafc", border: "1px solid var(--border)",
            marginBottom: 16
          }}>
            <span style={{ fontSize: "0.75rem", color: "var(--text-secondary)", fontWeight: 600 }}>
              Quick Demo ({role})
            </span>
            <button
              type="button"
              onClick={() => handlePreFill(role)}
              className="btn-secondary"
              style={{ padding: "4px 10px", fontSize: "0.72rem" }}
            >
              <i className="fas fa-magic mr-1"></i> Auto Fill
            </button>
          </div>

          <form onSubmit={handleSubmit} className="space-y-3">
            {isRegister && (
              <div>
                <label style={{ display: "block", fontSize: "0.75rem", fontWeight: 700, marginBottom: 4 }}>Full Name</label>
                <input type="text" placeholder="Enter your name" value={name} onChange={(e) => setName(e.target.value)} required />
              </div>
            )}

            <div>
              <label style={{ display: "block", fontSize: "0.75rem", fontWeight: 700, marginBottom: 4 }}>Email Address</label>
              <input
                type="email"
                placeholder={role === "student" ? "username@iiitd.ac.in" : "staff@iiitd.ac.in"}
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                required
              />
            </div>

            {isRegister && role === "student" && (
              <div>
                <label style={{ display: "block", fontSize: "0.75rem", fontWeight: 700, marginBottom: 4 }}>Roll Number</label>
                <input type="text" placeholder="E.g., 2023504" value={rollNumber} onChange={(e) => setRollNumber(e.target.value)} required />
              </div>
            )}

            <div>
              <label style={{ display: "block", fontSize: "0.75rem", fontWeight: 700, marginBottom: 4 }}>Password</label>
              <input type="password" placeholder="••••••••" value={password} onChange={(e) => setPassword(e.target.value)} required />
            </div>

            <button type="submit" disabled={loading} className="btn-primary btn-full" style={{ height: 42, marginTop: 10 }}>
              {loading ? (
                <>
                  <i className="fas fa-circle-notch fa-spin"></i>
                  <span>Processing...</span>
                </>
              ) : (
                <>
                  <i className={`fas ${isRegister ? "fa-user-plus" : "fa-sign-in-alt"}`}></i>
                  <span>{isRegister ? "Create Account" : "Access Platform"}</span>
                </>
              )}
            </button>
          </form>

          {googleClientId && (
            <div style={{ marginTop: 18, paddingTop: 14, borderTop: "1px solid var(--border)" }}>
              <p style={{ textAlign: "center", fontSize: "0.72rem", color: "var(--text-muted)", marginBottom: 8 }}>
                Or sign in with your @iiitd.ac.in Google account
              </p>
              <div ref={googleBtnRef} style={{ display: "flex", justifyContent: "center" }} />
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
