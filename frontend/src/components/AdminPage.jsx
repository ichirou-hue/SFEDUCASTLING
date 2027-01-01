import { NavLink, Outlet } from "react-router-dom";
import SiteFooter from "./SiteFooter.jsx";
import "./AdminPage.css";

/*
 * Layout админки: табы секций + место для активной секции.
 * Сами секции подключаются вложенными роутами в app.jsx:
 *   /admin             -> AdminUsersPanel (index)
 *   /admin/chats       -> AdminChatsPanel
 *   /admin/documents   -> AdminDocumentsPanel
 *   /admin/analytics   -> AdminAnalyticsPanel
 *   /admin/database    -> AdminDatabasePanel
 *   /admin/ai          -> AdminAiPanel
 *   /admin/logs        -> AdminLogsPanel
 * Выбранный пользователь хранится в query (?user=), см. AdminUsersPanel.
 */

const ADMIN_SECTIONS = [
  { to: "/admin", label: "Пользователи", end: true },
  { to: "/admin/chats", label: "Чаты" },
  { to: "/admin/documents", label: "Внутренние документы" },
  { to: "/admin/analytics", label: "Аналитика" },
  { to: "/admin/database", label: "База данных" },
  { to: "/admin/ai", label: "ИИ" },
  { to: "/admin/consents", label: "Согласия" },
  { to: "/admin/logs", label: "Логи" },
];

export default function AdminPage() {
  return (
    <main className="admin-page">
      <nav className="admin-section-nav" aria-label="Разделы администрирования">
        {ADMIN_SECTIONS.map(({ to, label, end }) => (
          <NavLink
            key={to}
            to={to}
            end={end}
            className={({ isActive }) =>
              `admin-section-tab${isActive ? " admin-section-tab--active" : ""}`
            }
          >
            {label}
          </NavLink>
        ))}
      </nav>
      <Outlet />
      <SiteFooter />
    </main>
  );
}
