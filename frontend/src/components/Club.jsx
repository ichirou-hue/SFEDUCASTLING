import { useState, useEffect } from "react";
import { requestPvpApi as api, fetchCurrentUser } from "../api.js";

function useData(path) {
  const [data, setData] = useState(null);
  useEffect(() => {
    let active = true;
    setData(null);
    api("GET", path)
      .then((value) => {
        if (active) setData(value);
      })
      .catch((e) => {
        if (active) setData({ error: e.message });
      });
    return () => {
      active = false;
    };
  }, [path]);
  return data;
}

function Choice({ items, value, change }) {
  return (
    <div className="club-choice">
      {Object.entries(items).map(([id, label]) => (
        <button key={id} type="button" aria-pressed={value === id} onClick={() => change(id)}>
          {label}
        </button>
      ))}
    </div>
  );
}

export function ProfileTrends() {
  const [period, choose] = useState("all");
  const [days, setDays] = useState("7");
  const [hover, setHover] = useState(null);
  const rating = useData("/api/rating/history?period=" + period + "&limit=120");
  const report = useData("/api/profile/parent-report?days=" + days);
  const rows = rating?.items || [];
  const values = rows.map((p) => p.rating);
  const min = Math.min(...values),
    span = Math.max(1, Math.max(...values) - min);
  const i = hover ?? rows.length - 1,
    point = rows[i];
  const coords = values.map((v, k) => [
    values.length === 1 ? 150 : 8 + (284 * k) / (values.length - 1),
    86 - (72 * (v - min)) / span,
  ]);
  return (
    <div className="club club-grid">
      <section>
        <h2>Рейтинг PvP</h2>
        <Choice
          value={period}
          items={{ week: "Неделя", month: "Месяц", all: "Всё время" }}
          change={(v) => {
            choose(v);
            setHover(null);
          }}
        />
        {point ? (
          <>
            <strong className="club-hero">{point.rating}</strong>
            <span> {new Date(point.created_at).toLocaleDateString("ru-RU")}</span>
            <svg
              viewBox="0 0 300 100"
              className="club-line"
              aria-label="Изменения рейтинга по партиям"
              onPointerMove={(e) => {
                const box = e.currentTarget.getBoundingClientRect();
                setHover(
                  Math.max(
                    0,
                    Math.min(
                      rows.length - 1,
                      Math.round(((e.clientX - box.left) / box.width) * (rows.length - 1)),
                    ),
                  ),
                );
              }}
            >
              {[14, 50, 86].map((y) => (
                <path key={y} d={"M8 " + y + " h284"} stroke="#ffffff22" />
              ))}
              <polyline
                points={coords.map((p) => p.join(",")).join(" ")}
                fill="none"
                stroke="#88d8b2"
                strokeWidth="2.6"
                strokeLinejoin="round"
              />
              <circle cx={coords[i][0]} cy={coords[i][1]} r="5" fill="#ffda91" />
            </svg>
            <input
              aria-label="Выбрать партию"
              type="range"
              min="0"
              max={rows.length - 1}
              value={i}
              onChange={(e) => setHover(+e.target.value)}
            />
            <a href={"/review/game/server-" + point.game_id}>Разобрать партию ↗</a>
          </>
        ) : (
          <p>{rating?.error || (rating ? "В этом периоде пока нет завершённых встреч." : "Загрузка…")}</p>
        )}
      </section>
      <section className="club-report">
        <h2>Отчёт для родителей</h2>
        <Choice items={{ 7: "7 дней", 30: "30 дней" }} value={days} change={setDays} />
        {report?.period_days ? (
          <>
            <p>
              Дней с занятиями {report.active_days} из {days}
            </p>
            <progress value={report.active_days} max={Number(days)} />
            <p>
              Победы {report.wins}　Ничьи {report.draws}　Поражения {report.losses}
            </p>
            <p>
              Без подсказки решено {report.puzzles_solved} из {report.puzzles_total}
            </p>
            {Object.entries(report.accuracy_by_phase).map(([name, value]) => (
              <div key={name}>
                {name} {value}%<progress value={value} max={100} />
              </div>
            ))}
            {report.weakest_phase && (
              <p>На следующем занятии стоит разобрать {report.weakest_phase.toLowerCase()}.</p>
            )}
            <button onClick={() => window.print()}>Распечатать отчёт</button>
          </>
        ) : (
          <p>{report?.error}</p>
        )}
      </section>
    </div>
  );
}

const goods = {
  streak_freeze: [
    "Защита серии",
    "Сохранит серию при первой ошибке в новой задаче или использовании подсказки.",
  ],
  puzzle_hint: ["Подсказка", "В забеге подсветит фигуру, с которой начинается решение."],
  review_credit: ["Ещё одно объяснение", "После дневного лимита можно разобрать с помощником ещё один ход."],
};
export function Supplies({ onUserChange, reload }) {
  const [data, setData] = useState(null),
    [busy, setBusy] = useState(false),
    [msg, setMsg] = useState("");
  useEffect(() => {
    api("GET", "/api/gigacoins/consumables")
      .then(setData)
      .catch((e) => setMsg(e.message));
  }, []);
  async function buy(id) {
    setBusy(true);
    try {
      const response = await api("POST", "/api/gigacoins/consumables/purchase", { consumable_id: id });
      setData(response);
      setMsg("Куплено. Остаток " + response.balance + " GigaCoin");
      window.dispatchEvent(new Event("shop-change"));
      await reload();
      const user = await fetchCurrentUser();
      if (user) onUserChange?.(user);
    } catch (e) {
      setMsg(e.message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="club">
      <h2>Для тренировки</h2>
      <div className="club-grid goods">
        {data?.counts &&
          Object.entries(goods).map(([id, [title, body]]) => (
            <section key={id}>
              <strong>{title}</strong>
              <p>{body}</p>
              <small>В запасе {data.counts[id]}</small>
              <button disabled={busy} onClick={() => buy(id)}>
                Купить за {data.prices[id]} GigaCoin
              </button>
            </section>
          ))}
      </div>
      <p role="status">{msg}</p>
    </div>
  );
}

export function ArchiveImport({ refresh }) {
  const [platform, choose] = useState("lichess"),
    [username, setName] = useState(""),
    [msg, setMsg] = useState(""),
    [busy, setBusy] = useState(false);
  async function load(e) {
    e.preventDefault();
    setBusy(true);
    setMsg("Загружаем партии…");
    try {
      const r = await api("POST", "/api/integrations/lichess/import", {
        platform,
        username: username.trim(),
        limit: 10,
      });
      setMsg("Добавлено " + r.imported + ". Пропущено " + r.skipped + ".");
      refresh();
    } catch {
      setMsg("Не удалось получить партии. Проверьте имя и доступность архива.");
    } finally {
      setBusy(false);
    }
  }
  return (
    <details>
      <summary>Импорт партий</summary>
      <Choice value={platform} change={choose} items={{ lichess: "Lichess", chesscom: "Chess.com" }} />
      <form onSubmit={load}>
        <input
          aria-label="Имя на платформе"
          placeholder="Имя игрока"
          value={username}
          maxLength={64}
          onChange={(e) => setName(e.target.value)}
        />
        <button disabled={!username.trim() || busy}>Загрузить до 10 партий</button>
      </form>
      <p role="status">{msg}</p>
    </details>
  );
}
