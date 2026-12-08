import { useState, useEffect, useRef } from "react";
import { useNavigate } from "react-router-dom";
import API from "../api/apiClient";
import { useToast } from "../components/ToastContext";

export default function Login() {
  const navigate = useNavigate();
  const toast = useToast();
  const googleBtnRef = useRef(null);
  const googleClientId = import.meta.env.VITE_GOOGLE_CLIENT_ID || "";
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [loading, setLoading] = useState(false);

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!email || !password) {
      toast.warning("Please enter your email and password");
      return;
    }

    setLoading(true);
    try {
      const data = await API.login(email, password);
      toast.success("Signed in! Redirecting...");
      setTimeout(() => redirectUser(data.user.role), 700);
    } catch (err) {
      toast.error(err.message || "Invalid email or password");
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
      background: "transparent",
      display: "flex",
      alignItems: "center",
      justifyContent: "center",
      padding: "24px 16px",
    }}>
      <div className="card animate-slide-up" style={{
        width: "100%",
        maxWidth: 1140,
        borderRadius: 20,
        overflow: "hidden",
        display: "grid",
        gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))",
        padding: 0,
      }}>
        {/* Left Campus Image Panel */}
        <div style={{
          background: "#e8f2fc",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          borderRight: "1px solid var(--border)",
        }}>
          <img
            src="/iiitd-campus.jpg"
            alt="IIIT Delhi Campus"
            style={{ width: "100%", height: "auto", maxHeight: "100%", objectFit: "contain", display: "block" }}
          />
        </div>

        {/* Right Campus Sign-In Panel */}
        <div style={{ padding: "36px 32px", background: "#ffffff", display: "flex", flexDirection: "column", justifyContent: "center" }}>
          <div style={{ marginBottom: 24 }}>
            <span className="badge badge-info" style={{ marginBottom: 10 }}>IIIT Delhi · Campus Only</span>
            <h3 style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "1.45rem", margin: "6px 0 4px", color: "#1f2937" }}>
              Sign in to 404 Found
            </h3>
            <p style={{ color: "var(--text-muted)", fontSize: "0.84rem", margin: 0 }}>
              Use your @iiitd.ac.in Google account or staff credentials.
            </p>
          </div>

          {googleClientId && (
            <div style={{ marginBottom: 20 }}>
              <div ref={googleBtnRef} style={{ display: "flex", justifyContent: "center" }} />
              <div style={{ display: "flex", alignItems: "center", gap: 10, margin: "18px 0 0" }}>
                <div style={{ flex: 1, height: 1, background: "var(--border)" }} />
                <span style={{ fontSize: "0.72rem", color: "var(--text-muted)", fontWeight: 600 }}>OR SIGN IN WITH EMAIL</span>
                <div style={{ flex: 1, height: 1, background: "var(--border)" }} />
              </div>
            </div>
          )}

          <form onSubmit={handleSubmit} className="space-y-4">
            <div>
              <label style={{ display: "block", fontSize: "0.78rem", fontWeight: 600, marginBottom: 6 }}>Email Address</label>
              <input
                type="email"
                placeholder="name@iiitd.ac.in"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                required
              />
            </div>

            <div>
              <label style={{ display: "block", fontSize: "0.78rem", fontWeight: 600, marginBottom: 6 }}>Password</label>
              <input type="password" placeholder="••••••••" value={password} onChange={(e) => setPassword(e.target.value)} required />
            </div>

            <button type="submit" disabled={loading} className="btn-primary btn-full" style={{ height: 44, marginTop: 8 }}>
              {loading ? (
                <>
                  <i className="fas fa-circle-notch fa-spin"></i>
                  <span>Signing in...</span>
                </>
              ) : (
                <>
                  <i className="fas fa-sign-in-alt"></i>
                  <span>Sign In</span>
                </>
              )}
            </button>
          </form>
        </div>
      </div>
    </div>
  );
}
