import { useEffect, useMemo, useState } from "react";
import { requestPvpApi } from "../api.js";
import {
  LIMITS,
  PERIODS,
  SCOPES,
  avatarTone,
  barWidth,
  initialOf,
  periodHintFor,
  rankTier,
  scopeById,
  splitLeaderboard,
  unitFor,
} from "../leaderboardModel.js";
import "./Leaderboard.css";

export default function Leaderboard() {
  const [scope, setScope] = useState("elo");
  const [period, setPeriod] = useState("all");
  const [limit, setLimit] = useState(20);
  // Всё, что попадает на экран, берём из загруженного ответа: тогда
  // подписи и единицы не разъезжаются с данными при смене фильтров.
  const [loaded, setLoaded] = useState(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState("");
  const [reloadKey, setReloadKey] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setIsLoading(true);
    setError("");

    requestPvpApi(
      "GET",
      `/api/leaderboard?scope=${scope}&period=${period}&limit=${limit}`,
      null
    )
      .then((data) => {
        if (!cancelled) {
          setLoaded({
            scope: data?.scope ?? scope,
            period: data?.period ?? period,
            periodApplied: data?.period_applied !== false,
            items: Array.isArray(data?.items) ? data.items : [],
          });
          setIsLoading(false);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err?.message || "Ошибка загрузки");
          setIsLoading(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [scope, period, limit, reloadKey]);

  const items = loaded?.items ?? [];
  const loadedScope = scopeById(loaded?.scope);
  const { podium, tableItems, maxValue } = useMemo(
    () => splitLeaderboard(items),
    [items]
  );

  const showSkeleton = isLoading && !loaded;
  const showEmpty = !isLoading && !error && items.length === 0;
  const periodHint = periodHintFor(loaded);

  return (
    <section
      className={`leaderboard${isLoading && loaded ? " is-refreshing" : ""}`}
      aria-labelledby="leaderboard-title"
      aria-busy={isLoading || undefined}
    >
      <header className="leaderboard__header">
        <div className="leaderboard__heading">
          <h2 id="leaderboard-title">Лидерборд</h2>
          <p className="leaderboard__subtitle">Лучшие игроки сообщества</p>
        </div>

        <div className="leaderboard__filters">
          <div className="leaderboard-segment" role="group" aria-label="Метрика">
            {SCOPES.map((option) => (
              <button
                key={option.id}
                type="button"
                className={`leaderboard-segment__btn${
                  scope === option.id ? " is-active" : ""
                }`}
                aria-pressed={scope === option.id}
                onClick={() => setScope(option.id)}
              >
                {option.label}
              </button>
            ))}
          </div>

          <div className="leaderboard-segment" role="group" aria-label="Период">
            {PERIODS.map((option) => (
              <button
                key={option.id}
                type="button"
                className={`leaderboard-segment__btn${
                  period === option.id ? " is-active" : ""
                }`}
                aria-pressed={period === option.id}
                onClick={() => setPeriod(option.id)}
              >
                {option.label}
              </button>
            ))}
          </div>

          <label className="leaderboard-limit">
            <span>Показать</span>
            <select
              className="leaderboard-select"
              value={limit}
              aria-label="Сколько игроков показать"
              onChange={(event) => setLimit(Number(event.target.value))}
            >
              {LIMITS.map((value) => (
                <option key={value} value={value}>
                  {value}
                </option>
              ))}
            </select>
          </label>
        </div>
      </header>

      {error && (
        <div className="leaderboard__error" role="alert">
          <span>{error}</span>
          <button
            type="button"
            className="leaderboard__retry"
            onClick={() => setReloadKey((key) => key + 1)}
          >
            Повторить
          </button>
        </div>
      )}

      {periodHint && <p className="leaderboard__hint">{periodHint}</p>}

      {showSkeleton && (
        <ul className="leaderboard-skeleton" aria-hidden="true">
          {Array.from({ length: 5 }, (_, index) => (
            <li key={index} className="leaderboard-skeleton__row" />
          ))}
        </ul>
      )}

      {showEmpty && (
        <p className="leaderboard__empty">Пока нет игроков в этом рейтинге</p>
      )}

      {podium.length > 0 && (
        <ol className="leaderboard-podium" role="list" aria-label="Призёры">
          {podium.map((item) => {
            const tier = rankTier(item.rank);
            return (
              <li
                key={item.user_id}
                className={`leaderboard-podium__card leaderboard-podium__card--${tier}${
                  item.is_me ? " is-me" : ""
                }`}
              >
                {tier === "gold" && (
                  <svg
                    className="leaderboard-podium__crown"
                    viewBox="0 0 24 16"
                    aria-hidden="true"
                    focusable="false"
                  >
                    <path
                      d="M2 14h20l-2-9-5 4-3-7-3 7-5-4-2 9Z"
                      fill="currentColor"
                    />
                  </svg>
                )}

                <span className="leaderboard-podium__avatar">
                  <span
                    className={`leaderboard-avatar leaderboard-avatar--${avatarTone(
                      item.user_id
                    )} leaderboard-avatar--lg`}
                    aria-hidden="true"
                  >
                    {initialOf(item.nickname)}
                  </span>
                  <span
                    className={`leaderboard-medal leaderboard-medal--${tier}`}
                    aria-hidden="true"
                  >
                    {item.rank}
                  </span>
                </span>

                <span className="leaderboard-podium__name">
                  <span className="leaderboard-sr-only">
                    {item.rank} место:{" "}
                  </span>
                  {item.nickname}
                  {item.is_me && <span className="leaderboard-chip">Вы</span>}
                </span>

                <span className="leaderboard-podium__value">
                  <strong>{item.value}</strong>
                  <span className="leaderboard-podium__unit">
                    {unitFor(loadedScope.id, item.value)}
                  </span>
                </span>
              </li>
            );
          })}
        </ol>
      )}

      {tableItems.length > 0 && (
        <div className="leaderboard-table-wrap">
          <table className="leaderboard-table" aria-label="Таблица лидерборда">
            <thead>
              <tr>
                <th scope="col" className="leaderboard-table__col-rank">
                  Место
                </th>
                <th scope="col">Игрок</th>
                <th scope="col" className="leaderboard-table__col-value">
                  {loadedScope.valueTitle}
                </th>
              </tr>
            </thead>
            <tbody>
              {tableItems.map((item) => {
                const tier = rankTier(item.rank);
                const width = barWidth(item.value, maxValue);
                return (
                  <tr
                    key={item.user_id}
                    className={`leaderboard-row${
                      item.is_me ? " leaderboard-row--me" : ""
                    }`}
                  >
                    <td className="leaderboard-table__rank">
                      {tier ? (
                        <span
                          className={`leaderboard-medal leaderboard-medal--${tier}`}
                        >
                          {item.rank}
                        </span>
                      ) : (
                        <span className="leaderboard-table__rank-num">
                          {item.rank}
                        </span>
                      )}
                    </td>

                    <td>
                      <div className="leaderboard-player">
                        <span
                          className={`leaderboard-avatar leaderboard-avatar--${avatarTone(
                            item.user_id
                          )}`}
                          aria-hidden="true"
                        >
                          {initialOf(item.nickname)}
                        </span>
                        <span className="leaderboard-player__name">
                          {item.nickname}
                        </span>
                        {item.is_me && (
                          <span className="leaderboard-chip">Вы</span>
                        )}
                      </div>
                    </td>

                    <td className="leaderboard-table__value">
                      <div className="leaderboard-value">
                        <span className="leaderboard-value__line">
                          <span className="leaderboard-value__num">
                            {item.value}
                          </span>
                          <span className="leaderboard-value__unit">
                            {unitFor(loadedScope.id, item.value)}
                          </span>
                        </span>
                        <span
                          className="leaderboard-value__bar"
                          aria-hidden="true"
                        >
                          <span style={{ width }} />
                        </span>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
