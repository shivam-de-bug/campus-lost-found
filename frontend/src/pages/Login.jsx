import { useState, useEffect, useRef } from "react";
import { useNavigate } from "react-router-dom";
import Form, { FieldNote, SubmitButton } from "../components/Form";
import API, { clearReturnPath, getReturnPath } from "../api/apiClient";
import { keepPush } from "../utils/push";
import { MapIcon } from "../components/Icons";
import { useToast } from "../components/ToastContext";

export default function Login() {
  const navigate = useNavigate();
  const toast = useToast();
  const googleBtnRef = useRef(null);
  const [googleClientId, setGoogleClientId] = useState(import.meta.env.VITE_GOOGLE_CLIENT_ID || "");
  const [oauthFlow, setOauthFlow] = useState(false);
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [loading, setLoading] = useState(false);
  const [showPassword, setShowPassword] = useState(false);
  const [formError, setFormError] = useState("");

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!email || !password) {
      setFormError("Enter your email and password to sign in.");
      return;
    }

    setFormError("");
    setLoading(true);
    try {
      const data = await API.login(email, password);
      toast.clear();
      redirectUser(data.user.role);
    } catch (err) {
      setFormError(err.message || "That email and password don't match. Check them and try again.");
    } finally {
      setLoading(false);
    }
  };

  // In place of this page, so that Back does not show the sign-in form again
  const redirectUser = (userRole) => {
    keepPush().catch(() => {});
    const returnPath = getReturnPath();
    clearReturnPath();
    if (returnPath) navigate(returnPath, { replace: true });
    else if (userRole === "admin") navigate("/admin", { replace: true });
    else if (userRole === "guard") navigate("/guard", { replace: true });
    else navigate("/", { replace: true });
  };

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const oauthToken = params.get("oauth_token");
    const oauthError = params.get("oauth_error");

    if (oauthError) {
      toast.error(oauthError);
      window.history.replaceState({}, "", "/login");
    } else if (oauthToken) {
      setLoading(true);
      localStorage.setItem("token", oauthToken);
      window.history.replaceState({}, "", "/login");
      API.getMe()
        .then((res) => {
          if (res?.user) {
            localStorage.setItem("user", JSON.stringify(res.user));
            redirectUser(res.user.role);
          } else {
            throw new Error("Could not load user profile");
          }
        })
        .catch((err) => {
          localStorage.removeItem("token");
          localStorage.removeItem("user");
          toast.failed("Could not sign in with Google", err);
        })
        .finally(() => setLoading(false));
    }

    API.getGoogleAuthConfig().then((cfg) => {
      if (cfg?.client_id && !googleClientId) setGoogleClientId(cfg.client_id);
      if (cfg?.oauth_flow) setOauthFlow(true);
    });
  }, []);

  useEffect(() => {
    if (!googleClientId || oauthFlow) return;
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
              toast.clear();
              redirectUser(data.user.role);
            } catch (err) {
              toast.failed("Could not sign in with Google", err);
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
  }, [googleClientId, oauthFlow]);

  return (
    <div className="login-page">
      <div className="card animate-slide-up" style={{
        width: "100%",
        maxWidth: 1140,
        borderRadius: 22,
        overflow: "hidden",
        display: "grid",
        gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))",
        padding: 0,
        boxShadow: "0 20px 50px rgba(15, 23, 42, 0.1), 0 4px 14px rgba(4, 120, 87, 0.06)",
        border: "1px solid var(--c-line)",
      }}>
        {/* Left Campus Image Panel */}
        <div className="login-photo">
          <img
            src="/iiitd-campus.webp"
            alt="IIIT Delhi Campus"
            style={{ width: "100%", height: "100%", objectFit: "cover", objectPosition: "center", display: "block" }}
          />
          <div style={{
            position: "absolute",
            inset: 0,
            background: "linear-gradient(180deg, rgba(4, 120, 87, 0.04) 0%, rgba(15, 23, 42, 0.25) 100%)",
            pointerEvents: "none",
          }} />
        </div>

        {/* Right Campus Sign-In Panel */}
        <div className="login-panel">
          <div style={{ marginBottom: 24 }}>
            <h3 style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "1.45rem", margin: "0 0 4px", color: "var(--c-ink)" }}>
              Sign in to 404 Found
            </h3>
            <p style={{ color: "var(--text-muted)", fontSize: "0.84rem", margin: 0 }}>
              {getReturnPath() && (getReturnPath().startsWith("/qr/") ? "Sign in to tell the owner you found their item. " : getReturnPath().startsWith("/item/") ? "Sign in to see the shared item. " : "")}
              Use your @iiitd.ac.in Google account. Staff can use the Gmail address an admin added.
            </p>
          </div>

          {(oauthFlow || googleClientId) && (
            <div style={{ marginBottom: 20 }}>
              {oauthFlow ? (
                <button
                  type="button"
                  disabled={loading}
                  onClick={() => {
                    setLoading(true);
                    window.location.href = API.getGoogleAuthorizeUrl();
                  }}
                  style={{
                    width: "100%",
                    height: 44,
                    borderRadius: 10,
                    border: "1px solid var(--border)",
                    background: "var(--c-surface)",
                    color: "var(--c-ink)",
                    fontWeight: 600,
                    fontSize: "0.88rem",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    gap: 10,
                    cursor: "pointer",
                    boxShadow: "0 1px 2px rgba(15, 23, 42, 0.05)",
                  }}
                >
                  <svg width="18" height="18" viewBox="0 0 24 24">
                    <path fill="#4285F4" d="M23.745 12.27c0-.7-.06-1.4-.19-2.07H12v4.51h6.6c-.29 1.52-1.14 2.82-2.4 3.68v3.05h3.88c2.27-2.09 3.665-5.17 3.665-9.17z" />
                    <path fill="#34A853" d="M12 24c3.24 0 5.95-1.08 7.93-2.91l-3.88-3.05c-1.08.72-2.45 1.16-4.05 1.16-3.12 0-5.77-2.11-6.72-4.96H1.29v3.14C3.26 21.3 7.31 24 12 24z" />
                    <path fill="#FBBC05" d="M5.28 14.24c-.24-.72-.38-1.49-.38-2.24s.14-1.52.38-2.24V6.62H1.29C.47 8.24 0 10.06 0 12s.47 3.76 1.29 5.38l3.99-3.14z" />
                    <path fill="#EA4335" d="M12 4.75c1.77 0 3.35.61 4.6 1.8l3.42-3.42C17.95 1.19 15.24 0 12 0 7.31 0 3.26 2.7 1.29 6.62l3.99 3.14c.95-2.85 3.6-4.96 6.72-4.96z" />
                  </svg>
                  <span>Continue with Google</span>
                </button>
              ) : (
                <div ref={googleBtnRef} style={{ display: "flex", justifyContent: "center" }} />
              )}
              <div style={{ display: "flex", alignItems: "center", gap: 10, margin: "18px 0 0" }}>
                <div style={{ flex: 1, height: 1, background: "var(--border)" }} />
                <span style={{ fontSize: "0.72rem", color: "var(--text-muted)", fontWeight: 600 }}>OR SIGN IN WITH EMAIL</span>
                <div style={{ flex: 1, height: 1, background: "var(--border)" }} />
              </div>
            </div>
          )}

          <Form onSubmit={handleSubmit} className="space-y-4">
            <div>
              <label style={{ display: "block", fontSize: "0.78rem", fontWeight: 600, marginBottom: 6 }}>Email Address</label>
              <input
                type="email"
                name="email"
                placeholder="name@iiitd.ac.in"
                value={email}
                onChange={(e) => { setEmail(e.target.value); setFormError(""); }}
                autoComplete="username"
                required
              />
              <FieldNote name="email">Enter your full email address</FieldNote>
            </div>

            <div>
              <label htmlFor="login-password" style={{ display: "block", fontSize: "0.78rem", fontWeight: 600, marginBottom: 6 }}>Password</label>
              <div style={{ position: "relative" }}>
                <input
                  id="login-password"
                  name="password"
                  type={showPassword ? "text" : "password"}
                  placeholder="••••••••"
                  value={password}
                  onChange={(e) => { setPassword(e.target.value); setFormError(""); }}
                  autoComplete="current-password"
                  required
                  style={{ paddingRight: 44 }}
                />
                <button
                  type="button"
                  onClick={() => setShowPassword((v) => !v)}
                  aria-label={showPassword ? "Hide password" : "Show password"}
                  aria-pressed={showPassword}
                  style={{
                    position: "absolute", right: 4, top: "50%", transform: "translateY(-50%)",
                    width: 36, height: 36, border: "none", background: "transparent",
                    color: "var(--text-muted)", cursor: "pointer", borderRadius: 8,
                    display: "flex", alignItems: "center", justifyContent: "center",
                  }}
                >
                  <i className={`fas ${showPassword ? "fa-eye-slash" : "fa-eye"}`}></i>
                </button>
              </div>
            </div>

            {formError && (
              <div role="alert" style={{
                padding: "10px 12px", borderRadius: 10, background: "var(--c-red-soft)",
                border: "1px solid var(--c-line-red)", color: "var(--c-red)", fontSize: "0.82rem", fontWeight: 600,
                display: "flex", alignItems: "flex-start", gap: 8,
              }}>
                <i className="fas fa-circle-exclamation" style={{ marginTop: 2 }}></i>
                <span>{formError}</span>
              </div>
            )}

            <SubmitButton disabled={loading} className="btn-primary btn-full" style={{ height: 44, marginTop: 8 }}>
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
            </SubmitButton>
          </Form>
          <button type="button" className="login-map" onClick={() => navigate("/campus-map")}><MapIcon size={17} />Explore the campus map</button>
        </div>
      </div>
    </div>
  );
}
