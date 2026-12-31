import { Link, useNavigate } from "react-router-dom";
import API from "../api/apiClient";
import {
  DashboardIcon,
  BoxIcon,
  GavelIcon,
  TrendingUpIcon,
  FileTextIcon,
  ChatIcon,
  UsersIcon,
} from "./Icons";

export default function Sidebar({ activeSection, onSectionChange }) {
  const navigate = useNavigate();
  const user = API.getCurrentUser() || { name: "Admin", email: "admin@iiitd.ac.in", role: "admin" };

  const sections = [
    { id: "dashboard", Icon: DashboardIcon, title: "Dashboard" },
    { id: "items", Icon: BoxIcon, title: "Items" },
    { id: "disputes", Icon: GavelIcon, title: "Disputes" },
    { id: "analytics", Icon: TrendingUpIcon, title: "Trends" },
    { id: "reports", Icon: FileTextIcon, title: "Reports" },
    { id: "chat", Icon: ChatIcon, title: "Chat" },
    { id: "staff", Icon: UsersIcon, title: "Staff" },
  ];

  const handleLogout = () => {
    API.logout();
    navigate("/login");
  };

  return (
    <nav className="bottom-nav">
      {/* Brand Logo - Desktop Only */}
      <div className="sidebar-brand" style={{ alignItems: "center", gap: 10 }}>
        <img src="/logo.png" alt="404 Found" style={{ width: 32, height: 32, borderRadius: 8, objectFit: "contain", flexShrink: 0 }} />
        <div>
          <h1 style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: "1.02rem", fontWeight: 800, margin: 0, color: "#0f172a" }}>
            404 Found
          </h1>
          <span style={{ fontSize: "0.66rem", color: "var(--text-muted)", display: "block" }}>IIITD Lost &amp; Found</span>
        </div>
      </div>

      {/* Navigation Links */}
      <div className="sidebar-nav-links">

        {/* Admin Sections */}
        {sections.map((section) => {
          const IconComp = section.Icon;
          return (
            <button
              key={section.id}
              onClick={() => onSectionChange(section.id)}
              className={`nav-item ${activeSection === section.id ? "active" : ""}`}
            >
              <IconComp />
              <span>{section.title}</span>
            </button>
          );
        })}
      </div>

      {/* User Profile & Logout - Desktop Only */}
      <div className="sidebar-user">
        <div className="flex items-center gap-3" style={{ padding: "4px 0" }}>
          <div style={{
            width: 32,
            height: 32,
            borderRadius: "var(--radius-md)",
            background: "linear-gradient(135deg, var(--primary), #047857)",
            color: "white",
            fontWeight: 700,
            fontSize: "0.85rem",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            flexShrink: 0,
          }}>
            {user.name.charAt(0).toUpperCase()}
          </div>
          <div style={{ minWidth: 0 }}>
            <span style={{ fontWeight: 700, color: "var(--text-primary)", fontSize: "0.8rem", display: "block", lineHeight: 1.2 }} className="truncate">
              {user.name}
            </span>
            <span style={{ fontSize: "0.6rem", color: "var(--text-muted)", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.05em", display: "block", marginTop: 2 }}>
              {user.role}
            </span>
          </div>
        </div>
        <button
          onClick={handleLogout}
          className="btn-danger btn-full"
          style={{ padding: "8px", fontSize: "0.75rem", marginTop: "var(--space-2)" }}
        >
          <i className="fas fa-sign-out-alt"></i>
          <span>Sign Out</span>
        </button>
      </div>
    </nav>
  );
}
