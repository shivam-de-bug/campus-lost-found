import { Navigate, Link } from "react-router-dom";
import API, { rememberReturnPath } from "../api/apiClient";

export default function ProtectedRoute({ children, allowedRoles }) {
  const user = API.getCurrentUser();
  const token = localStorage.getItem("token");

  if (!token || !user) {
    rememberReturnPath();
    return <Navigate to="/login" replace />;
  }

  if (allowedRoles && !allowedRoles.includes(user.role)) {
    const target = user.role === "guard" ? "/guard" : user.role === "admin" ? "/admin" : "/";
    return <Navigate to={target} replace />;
  }

  return children;
}
