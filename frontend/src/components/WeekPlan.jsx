import { useEffect, useState } from "react";
import { requestPvpApi } from "../api.js";
import { Link } from "react-router-dom";
import QuestIcon from "./QuestIcon.jsx";
import {
  weekPlanIcon,
  weekPlanLink,
  weekPlanTarget,
  weekPlanWhy,
} from "../weekPlanModel.js";
import "./WeekPlan.css";

export default function WeekPlan() {
  const [plan, setPlan] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [reloadKey, setReloadKey] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError("");

    async function loadPlan() {
      try {
        const res = await requestPvpApi("GET", "/api/learning/week-plan");
        if (cancelled) return;
        setPlan(res.plan || []);
        setError("");
      } catch (e) {
        if (cancelled) return;
        setError("Не удалось загрузить план: " + (e.message || e));
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    loadPlan();
    return () => {
      cancelled = true;
    };
  }, [reloadKey]);

  return (
    <section
      className="week-plan"
      aria-labelledby="week-plan-title"
      aria-busy={loading || undefined}
    >
      <header className="week-plan__header">
        <div className="week-plan__heading">
          <h2 id="week-plan-title">Недельный план обучения</h2>
          <p className="week-plan__subtitle">
            Задачи на неделю по вашим партиям и ошибкам
          </p>
        </div>
      </header>

      {loading && (
        <p className="week-plan__status" role="status">
          Загружаем план обучения…
        </p>
      )}

      {!loading && error && (
        <div className="week-plan__error" role="alert">
          <span>{error}</span>
          <button
            type="button"
            className="week-plan__retry"
            onClick={() => setReloadKey((key) => key + 1)}
          >
            Повторить
          </button>
        </div>
      )}

      {!loading && !error && plan.length === 0 && (
        <p className="week-plan__status" role="status">
          План пуст — данных для расчёта нет.
        </p>
      )}

      {!loading && !error && plan.length > 0 && (
        <ul className="week-plan__list">
          {plan.map((task) => {
            const why = weekPlanWhy(task);
            const target = weekPlanTarget(task);
            return (
              <li key={task.code} className="week-plan-card">
                <span className="week-plan-card__icon" aria-hidden="true">
                  <QuestIcon name={weekPlanIcon(task.code)} />
                </span>

                <div className="week-plan-card__body">
                  <h3 className="week-plan-card__title">{task.title}</h3>
                  {why && <p className="week-plan-card__why">{why}</p>}
                  {target && (
                    <span className="week-plan-card__target">{target}</span>
                  )}
                </div>

                <Link
                  className="week-plan-card__action"
                  to={weekPlanLink(task.code)}
                >
                  <span>{task.action}</span>
                  <span className="week-plan-card__arrow" aria-hidden="true">
                    →
                  </span>
                </Link>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
