import { useNavigate } from "react-router-dom";
import { useCallback, useEffect, useMemo, useState } from "react";
import {
  fetchLearningDifficulty,
  fetchLearningProgress,
  fetchTrainingProgress,
  fetchWeaknessProfile,
  getAccessToken,
} from "../api.js";
import { levelLabel } from "../skillLevels.js";
import "./ProgressWidget.css";
import StarJourney from "./StarJourney.jsx";

const TOPIC_ICONS = {
  pieces: "♟",
  "king-safety": "♚",
  endgames: "♔",
  tactics: "♞",
  openings: "♜",
};

function percent(value) {
  if (value === null || value === undefined) return "Нет данных";
  return `${Number(value).toLocaleString("ru-RU", { maximumFractionDigits: 1 })}%`;
}

function barWidth(value) {
  if (value === null || value === undefined) return null;
  return `${Math.min(100, Math.max(0, value))}%`;
}

export default function ProgressWidget() {
  const navigate = useNavigate();
  const [training, setTraining] = useState(null);
  const [learning, setLearning] = useState(null);
  const [weakness, setWeakness] = useState(null);
  // Текущая B2-сложность по темам и правило её изменения. Отдельный запрос
  // и fail-soft: если база паззлов ещё не загружена, виджет прогресса
  // должен работать как раньше, просто без значков сложности.
  const [difficulty, setDifficulty] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const load = useCallback(async () => {
    if (!getAccessToken()) {
      setTraining(null);
      setLearning(null);
      setWeakness(null);
      setDifficulty(null);
      setLoading(false);
      setError(null);
      return;
    }

    try {
      setLoading(true);
      setError(null);
      const [trainingData, learningData, weaknessData, difficultyData] =
        await Promise.all([
          fetchTrainingProgress(),
          fetchLearningProgress(),
          fetchWeaknessProfile(),
          fetchLearningDifficulty().catch(() => null),
        ]);
      setTraining(trainingData);
      setLearning(learningData);
      setWeakness(weaknessData);
      setDifficulty(difficultyData);
    } catch (err) {
      setError(
        err?.response?.data?.detail ||
          err?.message ||
          "Не удалось загрузить прогресс.",
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
    const refresh = () => load();
    window.addEventListener("sfedu-progress-updated", refresh);
    window.addEventListener("sfedu-reviews-updated", refresh);
    return () => {
      window.removeEventListener("sfedu-progress-updated", refresh);
      window.removeEventListener("sfedu-reviews-updated", refresh);
    };
  }, [load]);

  const activeTopics = useMemo(
    () => (weakness?.topics || []).filter((topic) => topic.attempts > 0),
    [weakness],
  );

  // Сложность приходит отдельным списком; сопоставляем по слагу темы.
  const difficultyBySlug = useMemo(() => {
    const map = new Map();
    (difficulty?.topics || []).forEach((topic) => {
      map.set(topic.slug, topic);
    });
    return map;
  }, [difficulty]);

  const weakPieces = weakness?.maia?.weak_pieces || [];
  const weak = weakness?.weak_topics || [];
  const strong = weakness?.strong_topics || [];

  if (!getAccessToken()) return null;

  if (loading && !training && !learning && !weakness) {
    return (
      <section className="progress-widget progress-widget--loading" role="status" aria-busy="true">
        Загружаем прогресс…
      </section>
    );
  }

  if (error && !training && !learning && !weakness) {
    return (
      <section className="progress-widget progress-widget--error" role="alert">
        <span>Не удалось загрузить прогресс. Обновите страницу или попробуйте позже.</span>
        <button type="button" onClick={load}>Повторить</button>
      </section>
    );
  }

  const modules = training?.modules;
  const trainingAttempts = training?.attempts;

  return (
    <section className="progress-widget" aria-label="Общий прогресс обучения">
      <div className="progress-widget__header">
        <div className="progress-widget__streak" title="Для зачёта дня решите задание курса или три разные задачи">
          <span className="progress-widget__streak-icon">🔥</span>
          <span>
            <strong>{training?.streak ?? 0}</strong>
            <small>Серия занятий, дней</small>
          </span>
        </div>
      </div>

      <StarJourney stars={training?.stars} />
      <div className="progress-widget__tracks">
        <article className="progress-track-card">
          <div className="progress-track-card__title">
            <span>♘</span>
            <strong>Курс</strong>
          </div>
          <div className="progress-track-card__value">
            {modules ? `${modules.completed} / ${modules.total}` : "0 / 0"}
          </div>
          <div className="progress-track-card__caption">модулей пройдено</div>
          {/* Полоса рисуется всегда: без неё карточка курса была выше
              карточки задач и блоки выглядели разного размера. */}
          <div className="progress-meter" aria-hidden="true">
            <span style={{ width: barWidth(modules?.percent) ?? "0%" }} />
          </div>
          <div className="progress-track-card__footer">
            <span>Верных ответов</span>
            <strong>{percent(trainingAttempts?.accuracy)}</strong>
          </div>
        </article>

        <article className="progress-track-card">
          <div className="progress-track-card__title">
            <span>♜</span>
            <strong>Задачи</strong>
          </div>
          <div className="progress-track-card__value">
            {learning?.solved ?? 0}
          </div>
          <div className="progress-track-card__caption">
            решено из {learning?.attempted ?? 0} начатых
          </div>
          <div className="progress-meter" aria-hidden="true">
            <span style={{ width: barWidth(learning?.accuracy) ?? "0%" }} />
          </div>
          <div className="progress-track-card__footer">
            <span>Доля решённых</span>
            <strong>{percent(learning?.accuracy)}</strong>
          </div>
        </article>
      </div>

      {(weak.length > 0 || strong.length > 0 || weakPieces.length > 0) && (
        <div className="progress-widget__adaptive">
          <div>
            <strong>Персональная тренировка</strong>
            {weakPieces.length > 0 && (
              <span>Точность ходов против Maia — {weakPieces.map(
                piece => `${piece.label.toLowerCase()} ${percent(piece.accuracy_percent)}`
              ).join(", ")}</span>
            )}
            {weak.length > 0 && <span>Стоит подтянуть — {weak.map(item => item.title).join(", ")}</span>}
            {strong.length > 0 && <span>На закрепление — {strong.map(item => item.title).join(", ")}</span>}
          </div>
          <button type="button" onClick={() => navigate("/puzzles?adaptive=1")}>
            Начать тренировку →
          </button>
        </div>
      )}

      {weakness?.games?.total > 0 && (
        <div className="progress-widget__game-mistakes">
          <div><strong>Ошибки для переигрывания</strong>
            <span>Зевков: {weakness.games.blunders} · Всего ошибок: {weakness.games.total} ·
              Не исправлено: {weakness.games.remaining} · Исправлено: {weakness.games.solved}</span>
          </div>
          <button type="button" onClick={() => navigate("/mistakes")}>Разобрать позиции</button>
        </div>
      )}
      {activeTopics.length > 0 && (
        <div className="progress-widget__topics">
          <h3>Навыки по темам</h3>
          <p className="progress-widget__difficulty-rule">Для оценки нужно пять наблюдений. Учитываем задания курса, задачи, распознанные игровые ошибки и их исправления.</p>
          <div className="progress-topic-list">
            {activeTopics.map((topic) => {
              const info = difficultyBySlug.get(topic.slug);
              return (
                <div className="progress-topic" key={topic.slug}>
                  <span className="progress-topic__icon">
                    {TOPIC_ICONS[topic.slug] || "♟"}
                  </span>
                  <span className="progress-topic__name">{topic.title}
                    <small className="skill-tag" data-level={topic.strength_level}>{levelLabel(topic.strength_level)} · {topic.attempts}</small>
                  </span>
                  {info && (
                    <span
                      className="progress-topic__difficulty"
                      title={`Задачи этой темы подбираются с рейтингом ${info.puzzle_rating_band.min}-${info.puzzle_rating_band.max}`}
                    >
                      ур. {info.current_difficulty}/3
                    </span>
                  )}
                  {topic.accuracy != null && (
                    <span className="progress-topic__bar" aria-hidden="true">
                      <span style={{ width: barWidth(topic.accuracy) }} />
                    </span>
                  )}
                  <strong>{percent(topic.accuracy)}</strong>
                  {(topic.games?.mistakes > 0 || topic.review_mistakes > 0) &&
                    <small title="Ошибки из ваших партий и успешные исправления">
                      Ошибок в партиях {topic.games.mistakes + (topic.review_mistakes || 0)} · Исправлено {topic.games.solved}
                    </small>}
                </div>
              );
            })}
          </div>
          {difficulty?.rule && (
            <p className="progress-widget__difficulty-rule">
              Сложность тем подстраивается: растёт при точности выше{" "}
              {difficulty.rule.increase_if_accuracy_gt}% и снижается ниже{" "}
              {difficulty.rule.decrease_if_accuracy_lt}%.
            </p>
          )}
        </div>
      )}
    </section>
  );
}
