import { useEffect, useState } from "react";
import { fetchWeekPlan, getAccessToken } from "../api.js";
import "./WeekPlan.css";

const TASK_ORDER = [
  "phase_opening",  // ошибки в дебюте
  "phase_middlegame",  // ошибки в миттельшпиле
  "phase_endgame",  // ошибки в эндшпиле
  "opening_",  // повтор дебюта
  "topic_",  // работа над темой
];

export default function WeekPlan() {
  const [plan, setPlan] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    async function loadPlan() {
      try {
        const token = await getAccessToken();
        const res = await fetchWeekPlan(token);
        setPlan(res.plan || []);
        setError("");
      } catch (e) {
        setError("Не удалось загрузить план: " + (e.message || e));
      } finally {
        setLoading(false);
      }
    }

    loadPlan();
  }, []);

  if (loading) return null;

  if (error) {
    return <div className="week-plan-error">{error}</div>;
  }

  if (!plan || plan.length === 0) {
    return <div className="week-plan-empty">План пуст — данных для расчёта нет.</div>;
  }

  return (
    <section className="week-plan">
      <h2>Недельный план обучения</h2>
      <ul>
        {plan.map((task, i) => (
          <li key={task.code} className="week-plan-card">
            <h3>{task.title}</h3>
            <p>{task.why}</p>
            <button
              className="week-plan-link"
              onClick={() => window.location.hash = task.code}
            >
              Перейти к разделу
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}