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
  const rows = (Array.isArray(rating?.items) ? rating.items : [])
    .filter((item) => (
      item
      && item.rating !== null
      && item.rating !== undefined
      && item.rating !== ""
      && typeof item.rating !== "boolean"
      && Number.isFinite(Number(item.rating))
    ))
    .map((item) => ({ ...item, rating: Number(item.rating) }));
  const values = rows.map((p) => p.rating);
  const min = Math.min(...values),
    span = Math.max(1, Math.max(...values) - min);
  const i = rows.length ? Math.max(0, Math.min(rows.length - 1, hover ?? rows.length - 1)) : 0;
  const point = rows[i];
  const pointDate = point?.created_at ? new Date(point.created_at) : null;
  const pointDateText = pointDate && !Number.isNaN(pointDate.getTime())
    ? pointDate.toLocaleDateString("ru-RU")
    : "";
  const coords = values.map((v, k) => [
    values.length === 1 ? 150 : 8 + (284 * k) / (values.length - 1),
    86 - (72 * (v - min)) / span,
  ]);
  const reportData = report && typeof report === "object" && !Array.isArray(report) ? report : null;
  const reportDays = Number(days) || 0;
  const activeDays = Number(reportData?.active_days) || 0;
  const wins = Number(reportData?.wins) || 0;
  const draws = Number(reportData?.draws) || 0;
  const losses = Number(reportData?.losses) || 0;
  const puzzlesSolved = Number(reportData?.puzzles_solved) || 0;
  const puzzlesTotal = Number(reportData?.puzzles_total) || 0;
  const accuracyEntries = reportData?.accuracy_by_phase
    && typeof reportData.accuracy_by_phase === "object"
    && !Array.isArray(reportData.accuracy_by_phase)
    ? Object.entries(reportData.accuracy_by_phase).filter(([, value]) => Number.isFinite(Number(value)))
    : [];
  const weakestPhase = typeof reportData?.weakest_phase === "string"
    ? reportData.weakest_phase.trim()
    : "";

  const reportError = reportData?.error || report?.error;

  return (
    <div className="club club-grid club--profile">
      <section aria-busy={!rating}>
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
            <div className="club-hero-row" aria-live="polite">
              <strong className="club-hero">{point.rating}</strong>
              <span> {pointDateText}</span>
            </div>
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
                <path key={y} className="club-line__grid" d={"M8 " + y + " h284"} />
              ))}
              <polyline
                className="club-line__plot"
                points={coords.map((p) => p.join(",")).join(" ")}
                fill="none"
                strokeWidth="2.6"
                strokeLinejoin="round"
              />
              <circle className="club-line__point" cx={coords[i][0]} cy={coords[i][1]} r="5" />
            </svg>
            {rows.length > 1 && (
              <input
                aria-label="Выбрать партию"
                aria-valuetext={`${pointDateText}, ${point.rating}`}
                type="range"
                min="0"
                max={rows.length - 1}
                value={i}
                onChange={(e) => setHover(+e.target.value)}
              />
            )}
            {point.game_id != null && (
              <a href={"/review/game/server-" + point.game_id}>Разобрать партию ↗</a>
            )}
          </>
        ) : rating?.error ? (
          <p role="alert">{rating.error}</p>
        ) : rating ? (
          <p role="status">В этом периоде пока нет завершённых встреч.</p>
        ) : (
          <p role="status">Загрузка…</p>
        )}
      </section>
      <section className="club-report" aria-busy={!report}>
        <h2>Отчёт для родителей</h2>
        <Choice items={{ 7: "7 дней", 30: "30 дней" }} value={days} change={setDays} />
        {reportData?.period_days ? (
          <>
            <p>
              Дней с занятиями {activeDays} из {reportDays}
            </p>
            <progress aria-label="Дней с занятиями" value={activeDays} max={reportDays || 1} />
            <div className="club-report__wins">
              <span>Победы <b>{wins}</b></span>
              <span>Ничьи <b>{draws}</b></span>
              <span>Поражения <b>{losses}</b></span>
            </div>
            <p>
              Без подсказки решено {puzzlesSolved} из {puzzlesTotal}
            </p>
            {accuracyEntries.map(([name, value]) => {
              const numeric = Number(value);
              return (
                <div key={name}>
                  {name} {numeric.toLocaleString("ru-RU", { maximumFractionDigits: 1 })}%<progress aria-label={`Точность: ${name}`} value={numeric} max={100} />
                </div>
              );
            })}
            {weakestPhase && (
              <p>На следующем занятии стоит разобрать {weakestPhase.toLowerCase()}.</p>
            )}
            <button onClick={() => window.print()}>Распечатать отчёт</button>
          </>
        ) : reportError ? (
          <p role="alert">{reportError}</p>
        ) : report == null ? (
          <p role="status">Загрузка…</p>
        ) : (
          <p role="status">Нет данных за выбранный период.</p>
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
