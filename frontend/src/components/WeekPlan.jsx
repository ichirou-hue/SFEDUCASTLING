import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { fetchWeekPlan, getAccessToken } from "../api.js";
import "./WeekPlan.css";

/*
 * Ссылка на раздел, соответствующий задаче:
 * - phase_* (работа над этапом) -> пазлы (тренировка точности);
 * - opening_* (повтор дебюта)   -> тренажёр;
 * - topic_* (слабая тема)      -> пазлы;
 * - clock_games (всё хорошо)   -> игра.
 */
const SECTION_BY_PREFIX = [
  { prefix: "phase_", to: "/puzzles", label: "Открыть пазлы" },
  { prefix: "opening_", to: "/training", label: "Открыть тренажёр" },
  { prefix: "topic_", to: "/puzzles", label: "Открыть пазлы" },
  { prefix: "clock_games", to: "/play", label: "Играть с часами" },
];

function sectionFor(code) {
  const hit = SECTION_BY_PREFIX.find((s) => code.startsWith(s.prefix));
  if (hit) return hit;
  return { to: "/puzzles", label: "Открыть пазлы" };
}

export default function WeekPlan() {
  const [plan, setPlan] = useState(null);
  const [loading, setLoading] = useState(true);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    // Без токена план не запрашиваем: ручка требует авторизацию.
    if (!getAccessToken()) {
      setLoading(false);
      return undefined;
    }
    let cancelled = false;
    fetchWeekPlan()
      .then((result) => {
        if (!cancelled) setPlan(result?.plan || []);
      })
      .catch(() => {
        if (!cancelled) setFailed(true);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  if (loading) {
    return (
      <section className="week-plan week-plan--loading" aria-busy="true">
        <h2>Недельный план</h2>
        <p>Собираем персональные задачи недели...</p>
      </section>
    );
  }

  // Гость или ошибка сети: блок не показываем, страница не должна ломаться.
  if (failed || !plan) return null;

  if (!plan.length) {
    return null;
  }

  return (
    <section className="week-plan">
      <div className="week-plan__header">
        <h2>Недельный план</h2>
        <p>Персональные задачи на неделю: что делать и почему.</p>
      </div>
      <ul className="week-plan__list">
        {plan.map((task, index) => {
          const section = sectionFor(task.code);
          return (
            <li key={task.code} className="week-plan__card">
              <span className="week-plan__index">{index + 1}</span>
              <div className="week-plan__body">
                <h3>{task.title}</h3>
                <p className="week-plan__why">{task.why}</p>
                <p className="week-plan__target">{task.target}</p>
              </div>
              <Link className="week-plan__link" to={section.to}>
                {section.label}
              </Link>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
