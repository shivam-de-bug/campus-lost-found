import { Navigate } from "react-router-dom";
import API from "../api/apiClient";

const HOME = { admin: "/admin", guard: "/guard" };

// Where the bell leads: everyone has Alerts inside their own page.
export default function Notifications() {
  return <Navigate to={HOME[API.getCurrentUser()?.role] || "/"} state={{ tab: "alerts" }} replace />;
}
