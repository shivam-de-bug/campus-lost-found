import { Suspense, lazy, useEffect } from "react";
import { BrowserRouter, Routes, Route, Navigate, useNavigate } from "react-router-dom";
import { ToastProvider } from "./components/ToastContext";
import { LanguageProvider } from "./components/LanguageContext";
import Toast from "./components/Toast";
import { keepPush } from "./utils/push";
import OfflineBar from "./components/OfflineBar";
import Progress from "./components/Progress";
import Home from "./pages/Home";
import Admin from "./pages/Admin";
import Guard from "./pages/Guard";
import Login from "./pages/Login";
import ItemLink from "./pages/ItemLink";
import QrLanding from "./pages/QrLanding";
import Profile from "./pages/Profile";
import Notifications from "./pages/Notifications";
import ProtectedRoute from "./components/ProtectedRoute";
import "./App.css";
import "./styles/shell.css";
import "./styles/details.css";
import "./styles/staff.css";
import "./styles/motion.css";

// Loaded only when the map is opened. Anybody may see the buildings; the page itself keeps the items for those signed in
const CampusMapPage = lazy(() => import("./pages/CampusMapPage"));

// A tapped notification opens its page here, when the site is already open
function OpenFromNotification() {
  const navigate = useNavigate();
  useEffect(() => {
    keepPush().catch(() => {}); // it is tried again the next time
    const onMessage = (e) => { if (e.data?.open === "/notifications") navigate("/notifications"); };
    navigator.serviceWorker?.addEventListener("message", onMessage);
    return () => navigator.serviceWorker?.removeEventListener("message", onMessage);
  }, [navigate]);
  return null;
}

function App() {
  return (
    <LanguageProvider>
      <ToastProvider>
      <BrowserRouter>
        <OpenFromNotification />
        <Routes>
          {/* Login, and the QR tag page for any signed-in user */}
          <Route path="/login" element={<Login />} />
          <Route path="/qr/:token" element={<ProtectedRoute><QrLanding /></ProtectedRoute>} />
          <Route path="/item/:filename" element={<ProtectedRoute><ItemLink /></ProtectedRoute>} />

          <Route path="/campus-map" element={<Suspense fallback={null}><CampusMapPage /></Suspense>} />

          {/* User / Student Home route */}
          <Route
            path="/"
            element={
              <ProtectedRoute allowedRoles={["student"]}>
                <Home />
              </ProtectedRoute>
            }
          />

          {/* Security Guard inventory management route */}
          <Route
            path="/guard"
            element={
              <ProtectedRoute allowedRoles={["guard", "admin"]}>
                <Guard />
              </ProtectedRoute>
            }
          />

          {/* Platform Control Panel / Admin route */}
          <Route
            path="/admin"
            element={
              <ProtectedRoute allowedRoles={["admin"]}>
                <Admin />
              </ProtectedRoute>
            }
          />

          {/* Common Profile & Mobile Notifications routes */}
          <Route
            path="/profile"
            element={
              <ProtectedRoute allowedRoles={["student", "guard", "admin"]}>
                <Profile />
              </ProtectedRoute>
            }
          />
          <Route
            path="/notifications"
            element={
              <ProtectedRoute allowedRoles={["student", "guard", "admin"]}>
                <Notifications />
              </ProtectedRoute>
            }
          />

          {/* Fallback route */}
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </BrowserRouter>
      <OfflineBar />
      <Toast />
      <Progress />
    </ToastProvider>
    </LanguageProvider>
  );
}

export default App;
