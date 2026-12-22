import { useNavigate } from "react-router-dom";
import { useCallback, useEffect, useMemo, useState } from "react";
import {
  fetchLearningDifficulty,
  fetchLearningProgress,
  fetchTrainingProgress,
  fetchWeaknessProfile,
  getAccessToken,
} from "../api.js";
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
    return () => window.removeEventListener("sfedu-progress-updated", refresh);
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

  // Блок «Персональная тренировка» показываем, только когда профиль
  // настоящий с обеих сторон: есть подтверждённые попытками слабые темы
  // И сильные («70% слабые · 30% сильные» иначе не из чего собирать).
  // Без истории бэкенд присылает фабрикат: нижние 3 темы с нейтральными
  // 50% и attempts=0 (см. rank_topic_profile).
  const hasRealProfile = useMemo(() => {
    const observed = (topic) => topic.observed || (topic.attempts || 0) > 0;
    const hasWeak = (weakness?.weak_topics || []).some(observed);
    const hasStrong = (weakness?.strong_topics || []).some(observed);
    return hasWeak && hasStrong;
  }, [weakness]);

  const selectionRule = weakness?.selection_rule;
  const weakShare = Number(selectionRule?.weak_share ?? 0) * 100;
  const strongShare = Number(selectionRule?.strong_share ?? 0) * 100;

  if (!getAccessToken()) return null;

  if (loading && !training && !learning && !weakness) {
    return (
      <section className="progress-widget progress-widget--loading">
        Загружаем прогресс…
      </section>
    );
  }

  if (error && !training && !learning && !weakness) {
    return (
      <section className="progress-widget progress-widget--error">
        Не удалось загрузить прогресс. Обновите страницу или попробуйте позже.
      </section>
    );
  }

  const modules = training?.modules;
  const trainingAttempts = training?.attempts;
  const hasLearningAttempts =
    Number(trainingAttempts?.total || 0) > 0 || Number(learning?.attempts || 0) > 0;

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

      {hasRealProfile && (
        <div className="progress-widget__adaptive">
          <div>
            <strong>Персональная тренировка</strong>
            <span>
              {Number.isFinite(weakShare) && Number.isFinite(strongShare)
                ? `${Math.round(weakShare)}% задач по слабым темам, ${Math.round(
                    strongShare,
                  )}% на закрепление сильных.`
                : "Тренируем слабые темы, закрепляем сильные."}
            </span>
          </div>
          <button type="button" onClick={() => navigate("/puzzles?adaptive=1")}>
            Потренировать слабые места →
          </button>
        </div>
      )}

      {weakness?.games?.total > 0 && (
        <div className="progress-widget__game-mistakes">
          <div><strong>Ошибки в партиях</strong>
            <span>Зевков: {weakness.games.blunders} · Всего ошибок: {weakness.games.total} ·
              Не исправлено: {weakness.games.remaining} · Исправлено: {weakness.games.solved}</span>
          </div>
          <button type="button" onClick={() => navigate("/mistakes")}>Разобрать позиции</button>
        </div>
      )}
      {activeTopics.length > 0 && (
        <div className="progress-widget__topics">
          <div className="progress-topic-list">
            {activeTopics.map((topic) => {
              const info = difficultyBySlug.get(topic.slug);
              return (
                <div className="progress-topic" key={topic.slug}>
                  <span className="progress-topic__icon">
                    {TOPIC_ICONS[topic.slug] || "♟"}
                  </span>
                  <span className="progress-topic__name">{topic.title}</span>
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
                  {topic.games?.mistakes > 0 &&
                    <small title="Ошибки из ваших партий и успешные исправления">
                      Партии: {topic.games.mistakes} ошибок · {topic.games.solved} исправлено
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
