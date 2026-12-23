import { useEffect, useState } from "react";
import { getAccessToken, requestPvpApi } from "../api.js";
import { formatWinPercent, gamesLabel } from "../openingStatsModel.js";
import "./OpeningStats.css";

/**
 * Компактная статистика дебютов: семейство, процент побед,
 * количество партий и распределение по сторонам.
 */
function OpeningStats() {
  const token = getAccessToken();
  const [stats, setStats] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [revision, setRevision] = useState(0);

  useEffect(() => {
    if (!token) {
      setLoading(false);
      setError("Войдите в аккаунт, чтобы загрузить статистику дебютов.");
      return undefined;
    }
    let cancelled = false;
    setLoading(true);
    setError("");
    // requestPvpApi подставляет access token: эндпоинт требует авторизации.
    requestPvpApi("GET", "/api/learning/opening-stats")
      .then((data) => {
        if (cancelled) return;
        setStats(data);
        setError("");
      })
      .catch((err) => {
        if (cancelled) return;
        setError(err?.message || "Не удалось загрузить статистику дебютов.");
        setStats(null);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [revision, token]);

  if (loading) {
    return (
      <section
        className="opening-stats opening-stats--loading"
        aria-label="Ваши дебюты"
        aria-busy="true"
      >
        <div>
          <h2 id="opening-stats-title">Ваши дебюты</h2>
          <span role="status">Загружаем статистику…</span>
        </div>
      </section>
    );
  }

  const families = Array.isArray(stats?.families)
    ? stats.families.filter((item) => item && typeof item === "object")
    : [];

  if (error) {
    return (
      <section className="opening-stats opening-stats--message" role="alert" aria-label="Ваши дебюты">
        <div>
          <h2>Ваши дебюты</h2>
          <span>{error}</span>
        </div>
        {token ? (
          <button type="button" onClick={() => setRevision((value) => value + 1)}>
            Повторить
          </button>
        ) : null}
      </section>
    );
  }

  if (!families.length) {
    return (
      <section
        className="opening-stats opening-stats--message"
        role="status"
        aria-label="Ваши дебюты"
      >
        <div>
          <h2 id="opening-stats-title">Ваши дебюты</h2>
          <span>Пока нет партий с определённым дебютом. Завершите партию с ботом — дебют появится здесь.</span>
        </div>
      </section>
    );
  }

  const totalGames = Number(stats.total_games) || families.reduce((sum, family) => sum + (Number(family.games) || 0), 0);
  const withoutOpening = Number(stats.without_opening) || 0;
  const winValues = families
    .map((family) => family.win_percent)
    .filter((value) => value !== null && value !== undefined && String(value).trim() !== "")
    .map(Number)
    .filter(Number.isFinite);
  const bestResult = winValues.length ? Math.max(...winValues) : null;

  return (
    <section className="opening-stats" aria-label="Ваши дебюты" aria-busy="false">
      <header className="opening-stats__header">
        <div>
          <h2 id="opening-stats-title">Ваши дебюты</h2>
          <p>Компактный обзор дебютов по завершённым партиям</p>
        </div>
      </header>

      <ul className="opening-stats__families" aria-label="Статистика по семействам дебютов">
        {families.map((family, index) => {
          const games = Number(family.games) || 0;
          const wins = Number(family.wins) || 0;
          const draws = Number(family.draws) || 0;
          const losses = Number(family.losses) || 0;
          const asWhite = Number(family.as_white) || 0;
          const asBlack = Number(family.as_black) || 0;
          return (
            <li className="opening-stats__family" key={`${family.family || family.eco || index}-${index}`}>
              <div className="opening-stats__family-head">
                <h3><strong>{family.family || "Без названия"}</strong></h3>
                {family.eco ? <span className="opening-stats__eco">{family.eco}</span> : null}
              </div>
              <div className="opening-stats__family-main">
                <span className="opening-stats__win">{formatWinPercent(family.win_percent)}</span>
                <span className="opening-stats__games">{gamesLabel(games)}</span>
              </div>
              <div className="opening-stats__family-meta">
                <span>Победы {wins} · Ничьи {draws} · Поражения {losses}</span>
                <span>Белыми {asWhite} · Чёрными {asBlack}</span>
              </div>
            </li>
          );
        })}
      </ul>

      <div className="opening-stats__summary-row">
        <span>Всего партий: <b>{totalGames}</b></span>
        <span>Без дебюта: <b>{withoutOpening}</b></span>
        <span>Лучший результат: <b>{formatWinPercent(bestResult)}</b></span>
      </div>
    </section>
  );
}

export default OpeningStats;
