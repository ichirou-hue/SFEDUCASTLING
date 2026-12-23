import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { requestPvpApi } from "../api.js";
import { groupHistoryItems } from "../gigacoinHistoryModel.js";
import "./GigacoinHistory.css";

// Инлайн-SVG в стиле QuestIcon/AchievementIcon: наследуют currentColor
// и не требуют внешних ассетов.
const ICON_PATHS = {
  puzzle: (
    <path d="M4 9h4.2a2.3 2.3 0 1 1 4.6 0H17a1 1 0 0 1 1 1v3.4a2.3 2.3 0 1 1 0 4.6V19a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V9Z" />
  ),
  book: (
    <>
      <path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20" />
      <path d="M6.5 3H20v18H6.5A2.5 2.5 0 0 1 4 18.5v-13A2.5 2.5 0 0 1 6.5 3Z" />
    </>
  ),
  knight: (
    <>
      <path d="M7 21h10" />
      <path d="M8.5 21v-3.5l-1.2-1.5c-1-1.3-.8-3.2.4-4.3L13 7l1-4 1.8 1.2c2.6 1.7 4.2 4.6 4.2 7.7V21" />
    </>
  ),
  bag: (
    <>
      <path d="M5 8h14l-1 12H6L5 8Z" />
      <path d="M9 8V6a3 3 0 0 1 6 0v2" />
    </>
  ),
  user: (
    <>
      <circle cx="12" cy="8" r="3.5" />
      <path d="M5 20a7 7 0 0 1 14 0" />
    </>
  ),
  star: (
    <path d="M12 3l2.7 5.7 6.3.8-4.6 4.3 1.2 6.2L12 17l-5.6 3 1.2-6.2L3 9.5l6.3-.8L12 3Z" />
  ),
  coin: (
    <>
      <circle cx="12" cy="12" r="8.5" />
      <path d="M12 8.2l1.1 2.3 2.5.4-1.8 1.7.4 2.5-2.2-1.2-2.2 1.2.4-2.5-1.8-1.7 2.5-.4L12 8.2Z" />
    </>
  ),
};

function HistoryIcon({ name }) {
  return (
    <svg
      viewBox="0 0 24 24"
      width="22"
      height="22"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
    >
      {ICON_PATHS[name] || ICON_PATHS.coin}
    </svg>
  );
}

const SKELETON_KEYS = [0, 1, 2, 3];

const GigacoinHistory = () => {
  const [items, setItems] = useState([]);
  const [nextCursor, setNextCursor] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [failedCursor, setFailedCursor] = useState(null);
  const sectionRef = useRef(null);
  const moreButtonRef = useRef(null);
  const retryButtonRef = useRef(null);
  const restoreFocusRef = useRef(null);
  const moreWasFocusedRef = useRef(false);
  const requestIdRef = useRef(0);

  const loadHistory = useCallback(async (cursor, { keepError = false } = {}) => {
    const requestId = ++requestIdRef.current;
    setLoading(true);
    if (!keepError) setError("");
    try {
      const query = cursor ? `?limit=30&cursor=${cursor}` : "?limit=30";
      // Журнал читается тем же клиентом, что и магазин: токен и обновление
      // сессии уже внутри него, отдельный fetch этого не умеет.
      const data = await requestPvpApi("GET", `/api/gigacoins/history${query}`);
      if (requestId !== requestIdRef.current) return;
      setItems((previous) => (cursor ? [...previous, ...(data.items || [])] : data.items || []));
      setNextCursor(data.next_cursor ?? null);
      setError("");
      setFailedCursor(null);
    } catch (err) {
      if (requestId !== requestIdRef.current) return;
      setError(err?.message || "Не удалось загрузить историю");
      setFailedCursor(cursor ?? null);
    } finally {
      if (requestId === requestIdRef.current) setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadHistory(null);
    const reload = () => loadHistory(null);
    window.addEventListener("shop-change", reload);
    return () => window.removeEventListener("shop-change", reload);
  }, [loadHistory]);

  // Возвращаем фокус после исчезновения кнопки «Повторить» или последней
  // страницы, чтобы он не падал на body. При ошибке догрузки кнопка
  // «Показать ещё» заменяется на «Повторить» — переводим фокус на неё.
  useEffect(() => {
    if (loading) return;
    if (error) {
      if (moreWasFocusedRef.current) {
        moreWasFocusedRef.current = false;
        if (retryButtonRef.current) retryButtonRef.current.focus();
        else sectionRef.current?.focus();
      }
      restoreFocusRef.current = null;
      return;
    }
    if (restoreFocusRef.current) {
      const target = restoreFocusRef.current;
      restoreFocusRef.current = null;
      moreWasFocusedRef.current = false;
      if (target === "more" && moreButtonRef.current) moreButtonRef.current.focus();
      else sectionRef.current?.focus();
      return;
    }
    if (moreWasFocusedRef.current) {
      moreWasFocusedRef.current = false;
      if (!moreButtonRef.current) sectionRef.current?.focus();
    }
  }, [loading, error, nextCursor]);

  const retry = () => {
    if (loading) return;
    // После повтора догрузки возвращаемся к «Показать ещё», а после
    // первичной ошибки — к началу секции, чтобы не прокручивать ленту вниз.
    restoreFocusRef.current = failedCursor != null ? "more" : "section";
    void loadHistory(failedCursor, { keepError: true });
  };

  const loadMore = () => {
    if (loading || !nextCursor) return;
    moreWasFocusedRef.current = true;
    void loadHistory(nextCursor);
  };

  const groups = useMemo(() => groupHistoryItems(items), [items]);
  const initialLoading = loading && items.length === 0 && !error;

  return (
    <section
      ref={sectionRef}
      tabIndex={-1}
      className="gigacoin-history"
      aria-label="История GigaCoin"
      aria-busy={loading}
    >
      <header className="gigacoin-history__header">
        <div>
          <div className="user-profile-kicker">Кошелёк</div>
          <h2>История GigaCoin</h2>
          <p className="gigacoin-history__subtitle">Начисления и списания</p>
        </div>
      </header>

      {error && items.length === 0 && (
        <div className="gigacoin-history__error-box" role="alert">
          <p className="gigacoin-history__error">{error}</p>
          <button
            ref={retryButtonRef}
            type="button"
            className="gigacoin-history__retry"
            aria-disabled={loading || undefined}
            onClick={retry}
          >
            {loading ? "Загружаем…" : "Повторить"}
          </button>
        </div>
      )}

      {initialLoading && (
        <div className="gigacoin-history__skeleton">
          <span className="gigacoin-history__sr" role="status">Загружаем историю…</span>
          {SKELETON_KEYS.map((key) => (
            <div className="gigacoin-history__skeleton-card" key={key} aria-hidden="true">
              <span className="gigacoin-history__skeleton-icon" />
              <span className="gigacoin-history__skeleton-lines">
                <span className="gigacoin-history__skeleton-line is-title" />
                <span className="gigacoin-history__skeleton-line is-meta" />
              </span>
              <span className="gigacoin-history__skeleton-amount" />
            </div>
          ))}
        </div>
      )}

      {items.length === 0 && !loading && !error && (
        <div className="gigacoin-history__empty" role="status">
          <span className="gigacoin-history__empty-icon" aria-hidden="true">
            <HistoryIcon name="coin" />
          </span>
          <p className="gigacoin-history__empty-title">Пока нет начислений</p>
          <p className="gigacoin-history__empty-hint">
            Решайте задачи и играйте — GigaCoin появятся здесь.
          </p>
        </div>
      )}

      {groups.map((group) => (
        <section className="gigacoin-history__group" key={group.key}>
          <h3 className="gigacoin-history__day">
            {group.isoDate ? (
              <time dateTime={group.isoDate}>{group.label}</time>
            ) : (
              <span>{group.label}</span>
            )}
            {group.dateLabel && group.dateLabel !== group.label && (
              <span className="gigacoin-history__day-date">{group.dateLabel}</span>
            )}
          </h3>
          <ul className="gigacoin-history__grid">
            {group.items.map((item, index) => (
              <li
                className={`gigacoin-history__card is-${item.amountKind}`}
                key={item.id ?? `${group.key}-${item.title}-${index}`}
              >
                <span
                  className={`gigacoin-history__icon gigacoin-history__icon--${item.category.key}`}
                  aria-hidden="true"
                >
                  <HistoryIcon name={item.category.icon} />
                </span>
                <div className="gigacoin-history__body">
                  <span className="gigacoin-history__title">{item.title}</span>
                  <span className="gigacoin-history__meta">
                    {item.category.label && (
                      <span className="gigacoin-history__category">{item.category.label}</span>
                    )}
                    {item.category.label && item.time && (
                      <span className="gigacoin-history__dot" aria-hidden="true">·</span>
                    )}
                    {item.time && (
                      <time className="gigacoin-history__time" dateTime={item.dateTime}>
                        {item.time}
                      </time>
                    )}
                  </span>
                </div>
                <span className={`gigacoin-history__amount is-${item.amountKind}`}>
                  <span className="gigacoin-history__amount-value" aria-hidden="true">
                    {item.amountLabel}
                    {item.amountKind === "credit" && (
                      <span className="gigacoin-history__amount-coin">✦</span>
                    )}
                  </span>
                  <span className="gigacoin-history__sr">{item.amountAria}</span>
                </span>
              </li>
            ))}
          </ul>
        </section>
      ))}

      {error && items.length > 0 && (
        <div className="gigacoin-history__error-box" role="alert">
          <p className="gigacoin-history__error">{error}</p>
          <button
            ref={retryButtonRef}
            type="button"
            className="gigacoin-history__retry"
            aria-disabled={loading || undefined}
            onClick={retry}
          >
            {loading ? "Загружаем…" : "Повторить"}
          </button>
        </div>
      )}

      {!error && nextCursor && (
        <button
          ref={moreButtonRef}
          type="button"
          className="gigacoin-history__more"
          aria-disabled={loading || undefined}
          onClick={loadMore}
        >
          {loading ? "Загружаем…" : "Показать ещё"}
        </button>
      )}
    </section>
  );
};

export default GigacoinHistory;
