import { useEffect, useState } from "react";
import { Navigate, useNavigate } from "react-router-dom";
import API from "../api/apiClient";
import AlertsPanel from "../components/AlertsPanel";
import Header from "../components/Header";
import PageBanner from "../components/PageBanner";

// Where the phone's bell leads. Students have Alerts inside their own page; this one is for staff.
export default function Notifications() {
  const navigate = useNavigate();
  const role = API.getCurrentUser()?.role;
  const [notifications, setNotifications] = useState([]);
  const isStaff = role === "admin" || role === "guard";
  const dashboard = role === "admin" ? "/admin" : "/guard";

  useEffect(() => {
    if (isStaff) API.getNotifications().then((d) => setNotifications(d.notifications || [])).catch(() => {});
  }, [isStaff]);

  if (!isStaff) return <Navigate to="/" state={{ tab: "alerts" }} replace />;

  return (
    <div className="page page-standalone animate-fade-in">
      <Header title="Alerts" />
      <main style={{ maxWidth: 680, margin: "0 auto", padding: "14px 14px 40px", width: "100%" }}>
        <PageBanner scene="alerts" as="h1" title="Alerts" />
        <AlertsPanel
          notifications={notifications}
          setNotifications={setNotifications}
          canOpen={() => true}
          onOpenItem={() => navigate(dashboard)}
        >
          <button type="button" className="btn-secondary" onClick={() => navigate(dashboard)}>Back to dashboard</button>
        </AlertsPanel>
      </main>
    </div>
  );
}
