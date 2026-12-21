import { useEffect, useState } from "react";
import { getAccessToken } from "../api.js";
import "./OpeningStats.css";

/**
 * Компактная таблица дебютов: дебют, партия, результат в %,
 * за какую сторону чаще.
 */
function OpeningStats() {
  const [stats, setStats] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    if (!getAccessToken()) {
      setLoading(false);
      setError("Войдите в аккаунт, чтобы загрузить статистику дебютов.");
      return;
    }
    fetch("/api/learning/opening-stats")
      .then((resp) => {
        if (!resp.ok) throw new Error("Ошибка сервера " + resp.status);
        return resp.json();
      })
      .then(setStats)
      .catch((err) => {
        setError(err?.message || "Не удалось загрузить дебюты");
        setStats({
          total_games: 0,
          without_opening: 0,
          families: [],
        });
      })
      .finally(() => setLoading(false));
  }, [getAccessToken()]);

  if (loading) {
    return (
      <section className="opening-stats opening-stats--loading">
        <div>
          <h2>Ваши дебюты</h2>
          <span>Загружаем статистику…</span>
        </div>
      </section>
    );
  }

  if (error) {
    return (
      <section className="opening-stats opening-stats--message">
        <div>
          <h2>Ваши дебюты</h2>
          <span>{error}</span>
        </div>
      </section>
    );
  }

  if (!stats || !stats.families.length) {
    return (
      <section className="opening-stats opening-stats--message">
        <div>
          <h2>Ваши дебюты</h2>
          <span>Пока нет партий с определённым дебютом</span>
        </div>
      </section>
    );
  }

  const winPercents = stats.families.map((f) => f.win_percent);
  const maxWin = Math.max(...winPercents, 0);

  return (
    <section className="opening-stats">
      <header className="opening-stats__header">
        <div>
          <h2>Ваши дебюты</h2>
          <p>Компактный обзор дебютов по завершённым партиям</p>
        </div>
      </header>

      <div className="opening-stats__summary" aria-label="Статистика дебютов">
        {stats.families.map((f) => (
          <div
            key={f.family}
            className={`opening-stats__summary-item${f.games === stats.total_games ? " is-selected" : ""}`}
            style={{ gridTemplateColumns: "auto 1fr auto auto" }}
          >
            <span style={{ fontFamily: "inherit" }}>
              {f.family} ({f.games} партий)
            </span>
            <strong>{f.win_percent}%</strong>
            <span style={{ color: "#6b7a71", fontSize: "11px" }}>
              {f.as_white >= f.as_black ? "+" : "-"} {f.as_white} / {f.as_black}
            </span>
          </div>
        ))}
      </div>

      {stats.total_games > 0 && (
        <div
          className="opening-stats__details"
          aria-live="polite"
          style={{ marginTop: "11px", padding: "11px 13px" }}
        >
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
            <strong>Всего партий:</strong> {stats.total_games}
            <span style={{ color: "#829087", fontSize: "10px" }}>без дебюта: {stats.without_opening}</span>
          </div>
          <div style={{ marginTop: "9px" }}>
            <span style={{ color: "#8b978f", fontSize: "10px" }}>
              Лучший результат: {maxWin}%
            </span>
          </div>
        </div>
      )}
    </section>
  );
}

export default OpeningStats;
