import { Navigate, useParams } from "react-router-dom";
import API from "../api/apiClient";

const HOME = { admin: "/admin", guard: "/guard" };

// A shared link to one item: opens it inside the person's own page.
export default function ItemLink() {
  const { filename } = useParams();
  return <Navigate to={HOME[API.getCurrentUser()?.role] || "/"} state={{ item: filename }} replace />;
}
