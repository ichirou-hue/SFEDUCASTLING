import { Link, NavLink, useLocation } from "react-router-dom";

export default function Sidebar({ isOpen, onClose, user }) {
  const isAdmin = user?.is_admin === true || user?.role === "admin";
  const location = useLocation();
  const reviewActive = location.pathname === "/mistakes"
    || location.pathname.startsWith("/mistakes/")
    || location.pathname === "/review"
    || location.pathname.startsWith("/review/");

  return (
    <>
      {isOpen && <div className="sidebar-overlay" onClick={onClose} />}
      <div className={`sidebar ${isOpen ? "sidebar--open" : ""}`}>
        <div className="sidebar-header">
          <span className="sidebar-title">Меню</span>
          <button className="sidebar-close" onClick={onClose}>
            ✕
          </button>
        </div>
        <nav className="sidebar-nav">
          <NavLink
            to="/"
            end
            className={({ isActive }) =>
              `sidebar-link ${isActive ? "sidebar-link--active" : ""}`
            }
            onClick={onClose}
          >
            <span className="sidebar-icon">♟</span>
            Основная страница
          </NavLink>
          <NavLink
            to="/play"
            className={({ isActive }) =>
              `sidebar-link ${isActive ? "sidebar-link--active" : ""}`
            }
            onClick={onClose}
          >
            <span className="sidebar-icon">♟</span>
            Игра
          </NavLink>
          <NavLink
            to="/puzzles"
            className={({ isActive }) =>
              `sidebar-link ${isActive ? "sidebar-link--active" : ""}`
            }
            onClick={onClose}
          >
            <span className="sidebar-icon">♜</span>
            Шахматные задачи
          </NavLink>
          <NavLink
            to="/training"
            className={({ isActive }) =>
              `sidebar-link ${isActive ? "sidebar-link--active" : ""}`
            }
            onClick={onClose}
          >
            <span className="sidebar-icon">♘</span>
            Обучение
          </NavLink>
          {user && <Link
            to="/mistakes"
            className={`sidebar-link ${reviewActive ? "sidebar-link--active" : ""}`}
            aria-current={reviewActive ? "page" : undefined}
            onClick={onClose}
          >
            <span className="sidebar-icon">♖</span>
            Разбор партий
          </Link>}
          {isAdmin && (
            <NavLink
              to="/admin"
              className={({ isActive }) =>
                `sidebar-link ${isActive ? "sidebar-link--active" : ""}`
              }
              onClick={onClose}
            >
              <span className="sidebar-icon">⚙</span>
              Администрирование
            </NavLink>
          )}
        </nav>
      </div>
    </>
  );
}
