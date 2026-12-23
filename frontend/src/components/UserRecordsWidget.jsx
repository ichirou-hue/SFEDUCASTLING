import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { fetchLearningRecords, getAccessToken } from "../api.js";
import "./UserRecordsWidget.css";

const CHART_MODES = {
  puzzles: {
    label: "Задачи",
    total: (day) => day.correct + day.incorrect,
    segments: [
      { key: "correct", label: "Решено верно", color: "#61b393" },
      { key: "incorrect", label: "Ошибки", color: "#e7b968" },
    ],
  },
  games: {
    label: "Партии",
    total: (day) => day.wins + day.draws + day.losses,
    segments: [
      { key: "wins", label: "Победы", color: "#61b393" },
      { key: "draws", label: "Ничьи", color: "#e7b968" },
      { key: "losses", label: "Поражения", color: "#db8376" },
    ],
  },
};

function formatDay(value) {
  if (!value) return "";
  const date = new Date(`${value}T12:00:00`);
  if (Number.isNaN(date.getTime())) return "";
  return new Intl.DateTimeFormat("ru-RU", { day: "numeric", month: "short" })
    .format(date)
    .replace(".", "");
}

function formatRange(start, end) {
  const from = formatDay(start);
  const to = formatDay(end);
  if (!from || !to) return "";
  return `С ${from} по ${to}`;
}

function dayNumber(value) {
  if (!formatDay(value)) return "";
  return new Date(`${value}T12:00:00`).getDate();
}

function toCount(value) {
  const number = Number(value);
  return Number.isFinite(number) && number > 0 ? Math.floor(number) : 0;
}

function compactCount(value) {
  if (value >= 1000) {
    return `${(value / 1000).toLocaleString("ru-RU", { maximumFractionDigits: 1 })}k`;
  }
  return String(value);
}

function normalizeActivityRow(row) {
  if (!row || typeof row !== "object" || typeof row.date !== "string" || !formatDay(row.date)) {
    return null;
  }
  return {
    ...row,
    date: row.date,
    wins: toCount(row.wins),
    draws: toCount(row.draws),
    losses: toCount(row.losses),
    correct: toCount(row.correct),
    incorrect: toCount(row.incorrect),
  };
}

function pluralize(value, forms) {
  const category = new Intl.PluralRules("ru").select(value);
  return `${value} ${forms[category] || forms.other}`;
}

function MetricCard({ icon, label, value, detail, accent }) {
  return (
    <article className={`user-record-card user-record-card--${accent}`}>
      <div className="user-record-card__top">
        <span className="user-record-card__icon" aria-hidden="true">{icon}</span>
        <span className="user-record-card__label">{label}</span>
      </div>
      <strong className="user-record-card__value">{value}</strong>
      <span className="user-record-card__detail">{detail}</span>
    </article>
  );
}

function ActivityChart({ activity, mode, days, compact }) {
  const [picked, setPicked] = useState(null);
  const config = CHART_MODES[mode];
  const source = activity && typeof activity === "object" ? activity : {};
  const rows = (Array.isArray(source[mode]) ? source[mode] : [])
    .map(normalizeActivityRow)
    .filter(Boolean)
    .slice(-days);
  const active = rows.find(row => row.date === picked) || rows.findLast(row => config.total(row)) || rows.at(-1);
  const maxTotal = Math.max(1, ...rows.map(config.total));
  const total = rows.reduce((sum, row) => sum + config.total(row), 0);

  const breakdown = config.segments.map(item => ({
    ...item, amount: rows.reduce((sum, day) => sum + day[item.key], 0),
  }));
  const mainRate = total ? Math.round(breakdown[0].amount / total * 100) : null;
  if (compact && !total) {
    const games = mode === "games";
    return (
      <div className="activity-start">
        <span aria-hidden="true">{games ? "♜" : "♞"}</span>
        <div>
          <strong>{games ? "За этот период нет партий с ботом" : "За этот период нет попыток"}</strong>
          <p>{games ? "Заверши партию, чтобы увидеть результат на графике." : "Реши задачу, чтобы начать серию."}</p>
          <Link to={games ? "/play" : "/puzzles"}>{games ? "Выбрать соперника" : "К задачам"} →</Link>
        </div>
      </div>
    );
  }
  let offset = 0;
  return (
    <div className="record-inspector" role="group" aria-label={`Активность за последние ${days} дней`}>
      <aside className="record-mix">
        <div className="record-dial">
          <svg viewBox="0 0 120 120" aria-hidden="true">
            <circle cx="60" cy="60" r="52" stroke="currentColor" opacity=".1" />
            {breakdown.map(item => {
              const length = total ? item.amount / total * 100 : 0;
              const start = offset;
              offset += length;
              return <circle key={item.key} cx="60" cy="60" r="52" pathLength="100"
                stroke={item.color} strokeDasharray={`${length} ${100-length}`} strokeDashoffset={-start} />;
            })}
          </svg>
          <strong>{mainRate == null ? "Нет данных" : `${mainRate}%`}</strong>
          <small>{mode === "games" ? "побед" : "верных ответов"}</small>
        </div>
        <div className="record-split">{breakdown.map(item => (
          <span key={item.key}><i style={{background:item.color}} />{item.label}<b>{item.amount}</b></span>
        ))}</div>
      </aside>
      <div className="user-record-chart">
      {active && <div className="record-day" aria-live="polite">
        <time dateTime={active.date}>{formatDay(active.date)}</time>
        {config.segments.map(item => <span key={item.key}>{item.label} <b>{active[item.key]}</b></span>)}
      </div>}
      <div className="user-record-chart__plot" style={{gridTemplateColumns: `repeat(${days}, minmax(0, 1fr))`}}>
        {total === 0 && (
          <div className="user-record-chart__empty" role="status">
            За выбранный период нет записей
          </div>
        )}
        {total === 0 && rows.map((row) => (
          <div className="user-record-chart__column" key={row.date} aria-hidden="true">
            <span className="user-record-chart__count" />
            <div className="user-record-chart__track" />
            <span className="user-record-chart__date">{dayNumber(row.date)}</span>
          </div>
        ))}
        {total > 0 && rows.map((row) => {
          const dayTotal = config.total(row);
          const title = `${formatDay(row.date)}, ${config.segments
            .map((segment) => `${segment.label.toLowerCase()}: ${row[segment.key]}`)
            .join(", ")}`;
          return (
            <button type="button" className="user-record-chart__column" key={row.date}
              aria-label={title} aria-pressed={active?.date === row.date}
              onPointerEnter={() => setPicked(row.date)} onFocus={() => setPicked(row.date)}
              onClick={() => setPicked(row.date)}>
              <span className="user-record-chart__count">
                {dayTotal > 0 ? compactCount(dayTotal) : ""}
              </span>
              <div className="user-record-chart__track">
                <div
                  className={`user-record-chart__bar${dayTotal ? " user-record-chart__bar--active" : ""}`}
                  style={{ height: `${(dayTotal / maxTotal) * 100}%` }}
                >
                  {config.segments.map((segment) => {
                    const amount = row[segment.key];
                    if (!amount || !dayTotal) return null;
                    return (
                      <span
                        key={segment.key}
                        className="user-record-chart__segment"
                        style={{
                          height: `${(amount / dayTotal) * 100}%`,
                          backgroundColor: segment.color,
                        }}
                      />
                    );
                  })}
                </div>
              </div>
              <span className="user-record-chart__date">{dayNumber(row.date)}</span>
            </button>
          );
        })}
      </div>
      <div className="user-record-chart__footer">
        <span>{formatRange(rows[0]?.date || source.starts_on, source.ends_on || rows.at(-1)?.date)}</span>
        <strong>{pluralize(total, mode === "games"
          ? { one: "партия", few: "партии", many: "партий", other: "партии" }
          : { one: "попытка", few: "попытки", many: "попыток", other: "попытки" })}</strong>
      </div>
      </div>
    </div>
  );
}

export default function UserRecordsWidget({ variant = "profile" }) {
  const [data, setData] = useState(null);
  const [days, setDays] = useState(14);
  const [mode, setMode] = useState("puzzles");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(false);

  useEffect(() => {
    let cancelled = false;
    const load = async () => {
      if (!getAccessToken()) {
        if (!cancelled) setLoading(false);
        return;
      }
      try {
        const result = await fetchLearningRecords();
        if (!cancelled) {
          setData(result);
          setError(false);
        }
      } catch {
        if (!cancelled) setError(true);
      } finally {
        if (!cancelled) setLoading(false);
      }
    };

    const refresh = () => load();
    load();
    window.addEventListener("sfedu-progress-updated", refresh);
    window.addEventListener("sfedu-game-finished", refresh);
    return () => {
      cancelled = true;
      window.removeEventListener("sfedu-progress-updated", refresh);
      window.removeEventListener("sfedu-game-finished", refresh);
    };
  }, []);

  if (!getAccessToken()) return null;
  if (loading) {
    return (
      <section
        className={`user-records user-records--loading user-records--${variant}`}
        aria-busy="true"
        role="status"
      >
        Загружаем статистику…
      </section>
    );
  }
  if (!data || error || !data.records || !data.activity) {
    return (
      <section className={`user-records user-records--loading user-records--${variant}`} role="alert">
        Не удалось загрузить статистику. Обновите страницу или попробуйте позже.
      </section>
    );
  }

  const records = data.records;
  return (
    <section className={`user-records user-records--${variant}`} aria-labelledby={`user-records-title-${variant}`}>
      <header className="user-records__heading">
        <div>
          <h2 id={`user-records-title-${variant}`}>{variant === "profile" ? "Активность и серии" : "Личные рекорды"}</h2>
        </div>
      </header>

      <div className="user-records__metrics">
        <MetricCard
          icon="♛"
          label="Победа недели"
          value={records.weekly_best_opponent_elo != null ? `${records.weekly_best_opponent_elo}` : "Нет побед"}
          detail={records.weekly_best_opponent_elo != null ? "Максимальный рейтинг побеждённого бота с понедельника" : "Учитываем партии с компьютером с понедельника"}
          accent="gold"
        />
        <MetricCard
          icon="♜"
          label="Победная серия"
          value={records.longest_win_streak}
          detail={records.longest_win_streak ? "Партии с компьютером подряд" : "Победы над компьютером подряд"}
          accent="green"
        />
        <MetricCard
          icon="♞"
          label="Серия задач"
          value={records.best_puzzle_streak}
          detail={records.best_puzzle_streak ? "С первой попытки без подсказок" : "Решите задачу без подсказок"}
          accent="blue"
        />
        <MetricCard
          icon="✦"
          label="Бриллиантовые ходы"
          value={records.brilliant_moves ?? 0}
          detail={records.brilliant_moves ? "Жертвы в партиях с Maia" : "Лучший ход с жертвой материала"}
          accent="purple"
        />
      </div>

      <div className="user-records__activity">
        <div className="user-records__activity-heading">
          <div>
            <h3>{mode === "games" ? "Партии с компьютером" : "Попытки решения"}</h3>

          </div>
          <div className="record-filters">
          <div className="user-records__tabs" role="group" aria-label="Период">
            {[7,14].map(value => <button key={value} type="button" aria-pressed={days === value}
              className={days === value ? "is-active" : ""} onClick={() => setDays(value)}>{value} дней</button>)}
          </div>
          <div className="user-records__tabs" role="group" aria-label="Тип активности">
            {Object.entries(CHART_MODES).map(([key, config]) => (
              <button
                type="button"
                aria-pressed={mode === key}
                className={mode === key ? "is-active" : ""}
                key={key}
                onClick={() => setMode(key)}
              >
                {config.label}
              </button>
            ))}
          </div>
        </div>
        </div>
        <ActivityChart compact={variant === "home"} activity={data.activity} mode={mode} days={days} />
      </div>
      {variant === "home" && (
        <Link className="user-records__profile-link" to="/profile">
          Подробная статистика в профиле <span aria-hidden="true">↗</span>
        </Link>
      )}
    </section>
  );
}
