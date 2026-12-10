import { useCallback, useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";

/*
 * Общие UI-элементы админки: карточки показателей, тосты и скелетоны.
 * Используются всеми тремя секциями (/admin, /admin/documents, /admin/analytics).
 */

export function StatCard({ label, value, hint, lg = false, accent = false, action = null }) {
  const classes = [
    "admin-stat",
    lg ? "admin-stat--lg" : "",
    accent ? "admin-stat--accent" : "",
  ].filter(Boolean).join(" ");
  return (
    <div className={classes}>
      <span className="admin-stat__label">
        {label}
        {action}
      </span>
      <strong className="admin-stat__value">{value ?? 0}</strong>
      {hint != null && hint !== "" && <span className="admin-stat__hint">{hint}</span>}
    </div>
  );
}

/* ===== Тосты ===== */

// Успех исчезает быстрее, ошибка висит дольше, чтобы успеть прочитать.
const TOAST_TTL = { success: 5000, error: 8000 };
// Больше трёх тостов одновременно не показываем: старые отпадают.
const TOAST_LIMIT = 3;

let toastSeq = 0;

export function useAdminToasts() {
  const [toasts, setToasts] = useState([]);
  const timers = useRef(new Map());

  const dismiss = useCallback((id) => {
    setToasts((prev) => prev.filter((toast) => toast.id !== id));
    const timer = timers.current.get(id);
    if (timer) {
      clearTimeout(timer);
      timers.current.delete(id);
    }
  }, []);

  // Размонтирование панели не должно оставлять висящие таймеры.
  useEffect(() => {
    const map = timers.current;
    return () => map.forEach((timer) => clearTimeout(timer));
  }, []);

  const push = useCallback(
    (kind, text) => {
      const id = ++toastSeq;
      setToasts((prev) => [...prev.slice(-(TOAST_LIMIT - 1)), { id, kind, text }]);
      timers.current.set(id, setTimeout(() => dismiss(id), TOAST_TTL[kind] || TOAST_TTL.success));
    },
    [dismiss],
  );

  return { toasts, push, dismiss };
}

export function AdminToastStack({ toasts, dismiss }) {
  if (typeof document === "undefined") return null;
  return createPortal(
    <div className="admin-toast-stack" role="log" aria-live="polite">
      {toasts.map((toast) => (
        <div
          key={toast.id}
          className={`admin-toast admin-toast--${toast.kind}`}
          role={toast.kind === "error" ? "alert" : "status"}
        >
          <span className="admin-toast__text">{toast.text}</span>
          <button
            type="button"
            className="admin-toast__close"
            aria-label="Закрыть уведомление"
            onClick={() => dismiss(toast.id)}
          >
            ×
          </button>
        </div>
      ))}
    </div>,
    document.body,
  );
}

/* ===== Скелетоны загрузки ===== */

export function Skeleton({ h = 14, w = "100%", mb = 0 }) {
  return (
    <div
      className="admin-skeleton"
      style={{ height: h, width: w, ...(mb ? { marginBottom: mb } : null) }}
      aria-hidden="true"
    />
  );
}

/* Скелетон всей секции пользователей: сводка + список + пустые детали. */
export function UsersSkeleton() {
  return (
    <>
      <section className="admin-summary" aria-hidden="true">
        {Array.from({ length: 6 }, (_, index) => (
          <div key={index} className="admin-stat admin-stat--lg admin-stat--accent">
            <Skeleton h={11} w="55%" />
            <Skeleton h={30} w="38%" />
          </div>
        ))}
      </section>
      <div className="admin-layout" aria-hidden="true">
        <aside className="admin-users-panel">
          {Array.from({ length: 8 }, (_, index) => (
            <div key={index} className="admin-skeleton-row">
              <span className="admin-skeleton-row__avatar"><Skeleton h={14} w={14} /></span>
              <span style={{ flex: 1, minWidth: 0 }}>
                <Skeleton h={13} w="70%" mb={6} />
                <Skeleton h={9} w="38%" />
              </span>
            </div>
          ))}
        </aside>
        <div className="admin-detail">
          <section className="admin-card">
            <div className="admin-user-profile-head">
              <span className="admin-user-profile-avatar"><Skeleton h={22} w={22} /></span>
              <div style={{ flex: 1, minWidth: 0 }}>
                <Skeleton h={17} w="40%" mb={14} />
                <div className="admin-stats" style={{ margin: 0 }}>
                  {Array.from({ length: 3 }, (_, index) => (
                    <div key={index} className="admin-stat">
                      <Skeleton h={10} w="52%" mb={6} />
                      <Skeleton h={13} w="68%" />
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </section>
        </div>
      </div>
    </>
  );
}

/* Скелетон колонки деталей: пока грузится профиль выбранного пользователя. */
export function DetailSkeleton() {
  return (
    <section className="admin-card" aria-hidden="true">
      <div className="admin-user-profile-head">
        <span className="admin-user-profile-avatar"><Skeleton h={22} w={22} /></span>
        <div style={{ flex: 1, minWidth: 0 }}>
          <Skeleton h={17} w="40%" mb={14} />
          <div className="admin-stats" style={{ margin: 0 }}>
            {Array.from({ length: 3 }, (_, index) => (
              <div key={index} className="admin-stat">
                <Skeleton h={10} w="52%" mb={6} />
                <Skeleton h={13} w="68%" />
              </div>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}
