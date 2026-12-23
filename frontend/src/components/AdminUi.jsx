import { useCallback, useEffect, useId, useRef, useState } from "react";
import { createPortal } from "react-dom";

/*
 * Общие UI-элементы админки: заголовок раздела, сегмент-контрол,
 * карточки показателей, тосты и скелетоны. Доступны всем секциям.
 */

/* Шапка раздела: по центру заголовок, подзаголовок, пилюли состава и действия. */
export function AdminPageHeading({ title, subtitle, pills = [], actions = null }) {
  const visiblePills = (pills || []).filter(Boolean);
  return (
    <header className="admin-heading">
      <h1>{title}</h1>
      {subtitle && <p className="admin-heading__subtitle">{subtitle}</p>}
      {visiblePills.length > 0 && (
        <div className="admin-heading-pills">
          {visiblePills.map((pill, index) => (
            <span key={index} className="admin-heading-pill">{pill}</span>
          ))}
        </div>
      )}
      {actions && <div className="admin-heading-actions">{actions}</div>}
    </header>
  );
}

/* Сегмент-контрол для переключения периода/источника (единый для всех секций). */
export function AdminSegment({ options, value, onChange, ariaLabel, disabled = false }) {
  return (
    <div className="admin-segment" role="group" aria-label={ariaLabel}>
      {options.map((option) => {
        const active = option.value === value;
        return (
          <button
            key={option.value}
            type="button"
            className={`admin-segment__btn${active ? " admin-segment__btn--active" : ""}`}
            aria-pressed={active}
            disabled={disabled}
            onClick={() => onChange(option.value)}
          >
            {option.label}
          </button>
        );
      })}
    </div>
  );
}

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

/* Прогресс-бар админки: полоса заполнения + подпись «N из M». */
export function AdminProgressBar({ label, value = 0, total = 0, percent = 0, unit = "" }) {
  const clamped = Math.max(0, Math.min(100, Math.round(Number(percent) || 0)));
  return (
    <div className="admin-progress">
      <div className="admin-progress__head">
        <span className="admin-progress__label">{label}</span>
        <span className="admin-progress__count">
          {value} / {total}
          {unit ? ` ${unit}` : ""} · {clamped}%
        </span>
      </div>
      <div
        className="admin-progress__track"
        role="meter"
        aria-label={`${label}: ${value} из ${total}${unit ? ` ${unit}` : ""}, ${clamped}%`}
        aria-valuemin={0}
        aria-valuemax={Math.max(Number(total) || 100, 1)}
        aria-valuenow={Number(value) || 0}
      >
        <div className="admin-progress__fill" style={{ width: `${clamped}%` }} />
      </div>
    </div>
  );
}

/* Кольцо-индикатор (donut) с процентом в центре. */
export function AdminRing({ percent = 0, size = 112, stroke = 11, caption = "" }) {
  const clamped = Math.max(0, Math.min(100, Math.round(Number(percent) || 0)));
  const radius = (size - stroke) / 2;
  const circumference = 2 * Math.PI * radius;
  const filled = (circumference * clamped) / 100;
  const half = size / 2;
  return (
    <div
      className="admin-ring"
      style={{ width: size, height: size }}
      role="img"
      aria-label={`${caption}: ${clamped}%`}
    >
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} aria-hidden="true">
        <circle className="admin-ring__track" cx={half} cy={half} r={radius} fill="none" strokeWidth={stroke} />
        <circle
          className="admin-ring__fill"
          cx={half}
          cy={half}
          r={radius}
          fill="none"
          strokeWidth={stroke}
          strokeLinecap="round"
          strokeDasharray={`${filled} ${circumference - filled}`}
          transform={`rotate(-90 ${half} ${half})`}
        />
      </svg>
      <span className="admin-ring__center">
        <strong>{clamped}%</strong>
        {caption && <small>{caption}</small>}
      </span>
    </div>
  );
}

/* ===== Кастомный выпадающий список (в стилистике сайта) ===== */

/*
 * Нативный <select> не даёт стилизовать раскрытый список - его рисует ОС.
 * Поэтому свой listbox: кнопка-триггер + панель опций. Паттерн поведения
 * как у PositionMenu (закрытие по клику вне), фокус остаётся на кнопке,
 * активная опция подсвечивается через aria-activedescendant.
 */
export function AdminSelect({ value, onChange, options, ariaLabel = "", disabled = false }) {
  const reactId = useId();
  const listboxId = `${reactId}-listbox`;
  const [open, setOpen] = useState(false);
  const [openUp, setOpenUp] = useState(false);
  const [activeIndex, setActiveIndex] = useState(0);
  const rootRef = useRef(null);
  const buttonRef = useRef(null);
  const panelRef = useRef(null);
  const optionRefs = useRef([]);

  const selectedIndex = options.findIndex((option) => option.value === value);
  const selectedLabel = selectedIndex >= 0 ? options[selectedIndex].label : "";

  // Клик/тап вне списка - закрыть, не съедая событие.
  useEffect(() => {
    if (!open) return undefined;
    const onPointerDown = (event) => {
      const target = event.target;
      if (target instanceof Node && rootRef.current?.contains(target)) return;
      setOpen(false);
    };
    document.addEventListener("mousedown", onPointerDown);
    document.addEventListener("touchstart", onPointerDown);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      document.removeEventListener("touchstart", onPointerDown);
    };
  }, [open]);

  // Активная опция при клавиатурной навигации остаётся в видимой части
  // прокручиваемого списка (в аудите событий опций бывает много).
  useEffect(() => {
    if (!open) return;
    const panel = panelRef.current;
    const node = optionRefs.current[activeIndex];
    if (!panel || !node) return;
    const panelRect = panel.getBoundingClientRect();
    const nodeRect = node.getBoundingClientRect();
    if (nodeRect.top < panelRect.top) {
      panel.scrollTop -= panelRect.top - nodeRect.top + 6;
    } else if (nodeRect.bottom > panelRect.bottom) {
      panel.scrollTop += nodeRect.bottom - panelRect.bottom + 6;
    }
  }, [open, activeIndex]);

  const openMenu = () => {
    if (disabled) return;
    // Не хватает места под список у нижнего края окна - раскрываем вверх.
    const rect = buttonRef.current?.getBoundingClientRect();
    if (rect) {
      const spaceBelow = window.innerHeight - rect.bottom;
      const spaceAbove = rect.top;
      setOpenUp(spaceBelow < 340 && spaceAbove > spaceBelow);
    }
    setActiveIndex(selectedIndex >= 0 ? selectedIndex : 0);
    setOpen(true);
  };

  const choose = (index) => {
    setOpen(false);
    buttonRef.current?.focus();
    const option = options[index];
    if (option && option.value !== value) onChange?.(option.value);
  };

  const onKeyDown = (event) => {
    if (disabled) return;
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      if (!open) {
        openMenu();
        return;
      }
      setActiveIndex((index) =>
        event.key === "ArrowDown"
          ? Math.min(index + 1, options.length - 1)
          : Math.max(index - 1, 0),
      );
    } else if (event.key === "Home" && open) {
      event.preventDefault();
      setActiveIndex(0);
    } else if (event.key === "End" && open) {
      event.preventDefault();
      setActiveIndex(options.length - 1);
    } else if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      if (open) choose(activeIndex);
      else openMenu();
    } else if (event.key === "Escape" && open) {
      event.preventDefault();
      setOpen(false);
    } else if (event.key === "Tab" && open) {
      setOpen(false);
    }
  };

  const rootClassName = [
    "admin-select",
    open ? "admin-select--open" : "",
    open && openUp ? "admin-select--up" : "",
  ].filter(Boolean).join(" ");

  return (
    <div
      className={rootClassName}
      ref={rootRef}
      onKeyDown={onKeyDown}
    >
      <button
        type="button"
        ref={buttonRef}
        className="admin-select__button"
        role="combobox"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={open ? listboxId : undefined}
        aria-activedescendant={open ? `${reactId}-${activeIndex}` : undefined}
        aria-label={ariaLabel}
        title={ariaLabel || undefined}
        disabled={disabled}
        onClick={() => (open ? setOpen(false) : openMenu())}
      >
        <span className="admin-select__value">{selectedLabel}</span>
        <svg
          className="admin-select__chevron"
          width="10"
          height="6"
          viewBox="0 0 10 6"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.8"
          strokeLinecap="round"
          strokeLinejoin="round"
          aria-hidden="true"
        >
          <path d="M1 1l4 4 4-4" />
        </svg>
      </button>
      {open && (
        <div
          className="admin-select__panel"
          id={listboxId}
          role="listbox"
          aria-label={ariaLabel}
          ref={panelRef}
        >
          {options.map((option, index) => (
            <button
              key={option.value}
              type="button"
              id={`${reactId}-${index}`}
              ref={(node) => { optionRefs.current[index] = node; }}
              role="option"
              aria-selected={option.value === value}
              className={[
                "admin-select__option",
                index === activeIndex ? "admin-select__option--active" : "",
                option.value === value ? "admin-select__option--selected" : "",
              ]
                .filter(Boolean)
                .join(" ")}
              onMouseEnter={() => setActiveIndex(index)}
              onClick={() => choose(index)}
            >
              <span>{option.label}</span>
              {option.value === value && (
                <svg
                  className="admin-select__check"
                  width="12"
                  height="12"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2.6"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <path d="M4 12.5 9.5 18 20 6.5" />
                </svg>
              )}
            </button>
          ))}
        </div>
      )}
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

/* Скелетон секции пользователей: пока грузится таблица. */
export function UsersSkeleton() {
  return (
    <>
      <section className="admin-table-panel" aria-hidden="true">
        <div className="admin-toolbar">
          <Skeleton h={38} w="36%" />
          <Skeleton h={38} w="16%" />
          <Skeleton h={38} w="28%" />
        </div>
        {Array.from({ length: 8 }, (_, rowIndex) => (
          <div key={rowIndex} className="admin-skeleton-row">
            <Skeleton h={14} w="4%" />
            <Skeleton h={14} w="22%" />
            <Skeleton h={14} w="10%" />
            <Skeleton h={14} w="13%" />
            <Skeleton h={14} w="15%" />
            <Skeleton h={14} w="13%" />
          </div>
        ))}
      </section>
    </>
  );
}

/* Скелетон деталей: пока грузится паспорт выбранного пользователя. */
export function DetailSkeleton() {
  return (
    <div className="admin-detail-grid" aria-hidden="true">
      <div className="admin-detail-col">
        <section className="admin-card">
          <div className="admin-player-head">
            <span className="admin-player-avatar"><Skeleton h={26} w={26} /></span>
            <div style={{ flex: 1, minWidth: 0 }}>
              <Skeleton h={20} w="46%" mb={8} />
              <Skeleton h={12} w="58%" mb={6} />
              <Skeleton h={9} w="34%" />
            </div>
          </div>
          <div className="admin-player-metrics">
            {Array.from({ length: 3 }, (_, index) => (
              <div key={index} className="admin-stat">
                <Skeleton h={10} w="52%" mb={5} />
                <Skeleton h={13} w="34%" />
              </div>
            ))}
          </div>
        </section>
      </div>
      <div className="admin-detail-col">
        <section className="admin-card">
          <Skeleton h={16} w="32%" mb={12} />
          <Skeleton h={12} w="100%" mb={6} />
          <Skeleton h={12} w="72%" mb={14} />
          <div className="admin-metric-row">
            {Array.from({ length: 4 }, (_, index) => (
              <div key={index} className="admin-stat">
                <Skeleton h={10} w="50%" mb={5} />
                <Skeleton h={13} w="28%" />
              </div>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
}
