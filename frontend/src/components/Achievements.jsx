import { useEffect, useMemo, useState } from "react";
import { requestPvpApi } from "../api.js";
import AchievementIcon from "./AchievementIcon.jsx";
import "./Achievements.css";

const ACHIEVEMENTS_URL = "/api/achievements";

// Порядок групп в каталоге — от партий к постоянству.
const CATEGORY_ORDER = ["games", "puzzles", "learning", "activity"];
const CATEGORY_LABELS = {
  games: "Партии",
  puzzles: "Тактика",
  learning: "Обучение",
  activity: "Постоянство",
};
const TIER_LABELS = { bronze: "Бронза", silver: "Серебро", gold: "Золото" };

// Дата в коротком виде: «21 дек 2026». Сервер отдаёт naive-UTC без суффикса.
const formatUnlockedAt = (value) => {
  if (!value) return "";
  const date = new Date(value.endsWith?.("Z") ? value : `${value}Z`);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleDateString("ru-RU", {
    day: "numeric",
    month: "short",
    year: "numeric",
  });
};

const categoryOf = (ach) =>
  CATEGORY_LABELS[ach.category] ? ach.category : "games";

const tierOf = (ach) => (TIER_LABELS[ach.tier] ? ach.tier : "bronze");

function AchievementCard({ ach }) {
  const target = Number(ach.target) || 1;
  const progress = Math.max(0, Math.min(Number(ach.progress) || 0, target));
  const percent = Math.round((progress / target) * 100);
  const unlocked = Boolean(ach.unlocked);
  const unlockedAt = formatUnlockedAt(ach.unlocked_at);

  return (
    <article
      className={`achievement-card achievement-card--${tierOf(ach)} ${
        unlocked ? "is-unlocked" : "is-locked"
      }`}
    >
      <span className="achievement-card__medal" aria-hidden="true">
        <AchievementIcon name={ach.icon} />
        {!unlocked && (
          <span className="achievement-card__lock">
            <AchievementIcon name="lock" />
          </span>
        )}
      </span>

      <div className="achievement-card__body">
        <h4 className="achievement-card__title">{ach.title}</h4>
        <p className="achievement-card__desc">
          {ach.description}
          {ach.reward > 0 && <strong> · +{ach.reward} GigaCoin</strong>}
        </p>

        {unlocked ? (
          <p className="achievement-card__date">
            {unlockedAt ? `Открыто ${unlockedAt}` : "Открыто"}
          </p>
        ) : (
          <div className="achievement-card__progress">
            <span className="achievement-card__progress-text">
              {progress} / {target}
            </span>
            <span
              className="achievement-card__bar"
              role="progressbar"
              aria-valuemin={0}
              aria-valuemax={target}
              aria-valuenow={progress}
              aria-label={ach.title}
            >
              <span
                className="achievement-card__bar-fill"
                style={{ width: `${percent}%` }}
              />
            </span>
          </div>
        )}
      </div>
    </article>
  );
}

export default function Achievements() {
  const [achievements, setAchievements] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let cancelled = false;
    requestPvpApi("GET", ACHIEVEMENTS_URL)
      .then((data) => {
        if (!cancelled) {
          setAchievements(Array.isArray(data) ? data : []);
          setError("");
          setLoading(false);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          console.error("Failed to load achievements:", err);
          setError(err?.message || "Не удалось загрузить достижения");
          setLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const { unlockedCount, total, percent, groups } = useMemo(() => {
    const count = achievements.filter((ach) => ach.unlocked).length;
    const byCategory = new Map();
    for (const ach of achievements) {
      const category = categoryOf(ach);
      if (!byCategory.has(category)) byCategory.set(category, []);
      byCategory.get(category).push(ach);
    }
    return {
      unlockedCount: count,
      total: achievements.length,
      percent: achievements.length
        ? Math.round((count / achievements.length) * 100)
        : 0,
      groups: CATEGORY_ORDER.filter((category) => byCategory.has(category)).map(
        (category) => ({
          category,
          label: CATEGORY_LABELS[category],
          items: byCategory.get(category),
        })
      ),
    };
  }, [achievements]);

  return (
    <section className="achievements" aria-labelledby="achievements-title">
      <header className="achievements__header">
        <div className="achievements__heading">
          <h2 id="achievements-title">Достижения</h2>
          {!loading && (
            <p className="achievements__summary">
              Открыто <strong>{unlockedCount}</strong> из{" "}
              <strong>{total}</strong>
            </p>
          )}
        </div>
        {!loading && total > 0 && (
          <div
            className="achievements__summary-bar"
            role="progressbar"
            aria-valuemin={0}
            aria-valuemax={total}
            aria-valuenow={unlockedCount}
            aria-label="Общий прогресс достижений"
          >
            <span
              className="achievements__summary-fill"
              style={{ width: `${percent}%` }}
            />
          </div>
        )}
      </header>

      {error && (
        <p className="achievements__error" role="alert">
          {error}
        </p>
      )}

      {!loading && !error && total === 0 && (
        <p className="achievements__empty">Достижения пока недоступны</p>
      )}

      {groups.map((group) => (
        <section key={group.category} className="achievements__group">
          <h3 className="achievements__group-title">{group.label}</h3>
          <div className="achievements__grid">
            {group.items.map((ach) => (
              <AchievementCard key={ach.code} ach={ach} />
            ))}
          </div>
        </section>
      ))}
    </section>
  );
}
