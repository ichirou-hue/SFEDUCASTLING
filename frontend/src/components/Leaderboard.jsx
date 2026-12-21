import PublicProfileCard from "./PublicProfileCard.jsx";
import { useEffect, useState } from "react";
import { requestPvpApi } from "../api.js";

export default function Leaderboard() {
  const [selected, setSelected] = useState(null);
  const [scope, setScope] = useState("elo");
  const [period, setPeriod] = useState("all");
  const [limit, setLimit] = useState(20);
  const [items, setItems] = useState([]);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState("");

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
          setItems(data.items || []);
          setIsLoading(false);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err?.response?.data?.detail || err?.message || "Ошибка загрузки");
          setIsLoading(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [scope, period, limit]);

  if (isLoading) return null;

  // Подсветка своей строки: тот же визуальный токен,
  // что .gigacoin-shop__item.is-equipped (линейка #d5b476 / тень).
  return (
    <section className="leaderboard" aria-labelledby="leaderboard-title">
      <h2 id="leaderboard-title">Лидерборд</h2>

      <div className="leaderboard-filters">
        <button
          className={`leaderboard-filter-btn ${scope === "elo" ? "active" : ""}`}
          onClick={() => setScope("elo")}
        >
          Elo
        </button>
        <button
          className={`leaderboard-filter-btn ${scope === "puzzles" ? "active" : ""}`}
          onClick={() => setScope("puzzles")}
        >
          Пазлы
        </button>
        <button
          className={`leaderboard-filter-btn ${scope === "streak" ? "active" : ""}`}
          onClick={() => setScope("streak")}
        >
          Серия
        </button>

        <span>Период: </span>
        <button
          className={`leaderboard-filter-btn ${period === "all" ? "active" : ""}`}
          onClick={() => setPeriod("all")}
        >
          Все
        </button>
        <button
          className={`leaderboard-filter-btn ${period === "week" ? "active" : ""}`}
          onClick={() => setPeriod("week")}
        >
          Неделя
        </button>

        <span>Лимит: </span>
        <select
          className="leaderboard-filter-btn"
          value={limit}
          onChange={(e) => setLimit(Number(e.target.value))}
        >
          <option value={10}>10</option>
          <option value={20} selected>{20}</option>
          <option value={50}>50</option>
          <option value={100}>100</option>
        </select>
      </div>

      {error && <p className="leaderboard__error">{error}</p>}

      <table className="leaderboard-table">
        <thead>
          <tr>
            <th>Место</th>
            <th>Никнейм</th>
            <th>Значение</th>
          </tr>
        </thead>
        <tbody>
          {items.map((item) => (
            <tr
              key={item.user_id}
              className={
                item.is_me
                  ? "leaderboard-row leaderboard-row--me"
                  : "leaderboard-row"
              }
            >
              <td>{item.rank}</td>
              <td><button type="button" aria-expanded={selected === item.user_id} onClick={() => setSelected(selected === item.user_id ? null : item.user_id)}>{item.nickname || "Игрок " + item.user_id}</button></td>
              <td>{item.value}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {selected && <PublicProfileCard key={selected} userId={selected} />}
    </section>
  );
}
