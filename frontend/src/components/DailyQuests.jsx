import { useCallback, useEffect, useState } from "react";
import { requestPvpApi } from "../api.js";
import "./DailyQuests.css";

const QUEST_TITLE_FALLBACK = {
  play_game: "Сыграть партию",
  solve_puzzles: "Решить пазлы",
  do_lesson: "Урок",
  active_week: "Активная неделя",
};

function questTitle(quest) {
  return quest.title || QUEST_TITLE_FALLBACK[quest.code] || quest.code;
}

function questText(quest) {
  const { code, target, progress, done } = quest;
  if (code === "play_game") return done ? "Сыграть партию" : `Сыграть партию: ${progress}/${target}`;
  if (code === "solve_puzzles") return done ? "Решить 3 пазла без подсказки" : `Решить пазлы без подсказки: ${progress}/${target}`;
  if (code === "do_lesson") return done ? "Решить задание урока" : `Задание урока: ${progress}/${target}`;
  return `Активная неделя: ${progress}/${target}`;
}

export default function DailyQuests() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);

  const load = useCallback(async () => {
    try {
      const payload = await requestPvpApi("GET", "/api/quests/today");
      setData(payload);
      setError(null);
    } catch (err) {
      setError(err?.message || "Не удалось загрузить квесты");
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const quests = Array.isArray(data?.quests) ? data.quests : [];
  const streak = Number(data?.streak) || 0;

  return (
    <section className="daily-quests" aria-label="Ежедневные квесты">
      <header className="daily-quests__header">
        <h2>Квесты дня</h2>
        <p>Серия дней: <strong>{streak}</strong></p>
      </header>

      {error && <p className="daily-quests__error" role="alert">{error}</p>}

      <ul className="daily-quests__list">
        {quests.map((quest) => {
          const target = Number(quest.target) || 1;
          const progress = Math.min(Number(quest.progress) || 0, target);
          const done = Boolean(quest.done) || progress >= target;
          const percent = Math.round((progress / target) * 100);

          return (
            <li key={quest.code} className={`daily-quests__item${done ? " is-done" : ""}`}>
              <span className="daily-quests__text">
                {questText(quest)}
              </span>
              <span className="daily-quests__hint">{quest.done ? "Выполнено" : "В процессе"}</span>
              <span
                className={`daily-quests__mark${done ? " is-done" : ""}`}
                aria-hidden="true"
              >
                {done ? "✓" : ""}
              </span>
              <span
                className="daily-quests__bar"
                role="progressbar"
                aria-valuemin={0}
                aria-valuemax={target}
                aria-valuenow={progress}
                aria-label={questTitle(quest)}
              >
                <span className="daily-quests__bar-fill" style={{ width: `${percent}%` }} />
              </span>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
