import { useCallback, useEffect, useState } from "react";
import { requestPvpApi } from "../api.js";
import "./GigacoinHistory.css";

// Дата в коротком виде: «21 дек 2026, 10:15».
const formatDate = (value) => {
  if (!value) return "";
  const date = new Date(value.endsWith?.("Z") ? value : `${value}Z`);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleString("ru-RU", {
    day: "numeric",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
};

const formatAmount = (amount) => (amount > 0 ? `+${amount}` : String(amount));

const GigacoinHistory = () => {
  const [items, setItems] = useState([]);
  const [nextCursor, setNextCursor] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const loadHistory = useCallback(async (cursor) => {
    setLoading(true);
    setError("");
    try {
      const query = cursor ? `?limit=30&cursor=${cursor}` : "?limit=30";
      // Журнал читается тем же клиентом, что и магазин: токен и обновление
      // сессии уже внутри него, отдельный fetch этого не умеет.
      const data = await requestPvpApi("GET", `/api/gigacoins/history${query}`);
      setItems((previous) => (cursor ? [...previous, ...(data.items || [])] : data.items || []));
      setNextCursor(data.next_cursor ?? null);
    } catch (err) {
      setError(err?.message || "Не удалось загрузить историю");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadHistory(null);
    const reload = () => loadHistory(null);
    window.addEventListener("shop-change", reload);
    return () => window.removeEventListener("shop-change", reload);
  }, [loadHistory]);

  return (
    <section className="gigacoin-history" aria-label="История GigaCoin">
      <h2>История GigaCoin</h2>

      {error && <p className="gigacoin-history__error">{error}</p>}

      {items.length === 0 && !loading && !error && (
        <p className="gigacoin-history__empty">Пока нет начислений</p>
      )}

      {items.length > 0 && (
        <ul className="gigacoin-history__list">
          {items.map((item) => (
            <li key={item.id} className="gigacoin-history__row">
              <span className="gigacoin-history__date">{formatDate(item.created_at)}</span>
              <span className="gigacoin-history__title">{item.title}</span>
              <span
                className={`gigacoin-history__amount${
                  item.amount < 0 ? " is-negative" : ""
                }`}
              >
                {formatAmount(item.amount)}
              </span>
            </li>
          ))}
        </ul>
      )}

      {nextCursor && (
        <button
          type="button"
          className="gigacoin-history__more"
          disabled={loading}
          onClick={() => void loadHistory(nextCursor)}
        >
          {loading ? "Загружаем…" : "Показать ещё"}
        </button>
      )}
    </section>
  );
};

export default GigacoinHistory;