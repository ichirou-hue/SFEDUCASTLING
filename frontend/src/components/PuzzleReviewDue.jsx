import { useEffect, useState } from "react";
import { requestPvpApi } from "../api.js";
import "./PuzzleReviewDue.css";

export default function PuzzleReviewDue({ onSelect }) {
  const [items, setItems] = useState([]);
  const [total, setTotal] = useState(0);
  const [state, setState] = useState("loading"); // loading | ready | error

  useEffect(() => {
    let active = true;
    requestPvpApi("GET", "/api/learning/puzzles/review-due?limit=50")
      .then((resp) => {
        if (!active) return;
        if (resp.error) {
          setState("error");
          setItems([]);
          setTotal(0);
          return;
        }
        setItems(resp.items || []);
        setTotal(resp.total || 0);
        setState("ready");
      })
      .catch(() => {
        if (!active) return;
        setState("error");
        setItems([]);
        setTotal(0);
      });
    return () => {
      active = false;
    };
  }, []);

  if (state === "loading") return null;

  if (state === "error" || total === 0) {
    return (
      <section className="puzzle-review" aria-label="Повторение ошибок">
        <h3 className="puzzle-review-title">Нет задач на повтор</h3>
        <p className="puzzle-review-hint">Ошибок нет или все повторы еще не подошли.</p>
      </section>
    );
  }

  const startReview = () => {
    if (items.length > 0 && onSelect) onSelect(items[0]);
  };

  return (
    <section className="puzzle-review" aria-label="Повторение ошибок">
      <div className="puzzle-review-header">
        <h3 className="puzzle-review-title">Повторить ошибки: {total} задач</h3>
        <button type="button" className="puzzle-review-button" onClick={startReview}>
          Начать повтор
        </button>
      </div>
    </section>
  );
}
