import { useState } from "react";
import { Link } from "react-router-dom";
import "./StarCourse.css";

const pieces = { N: "knight", R: "rook", B: "bishop", Q: "queen", K: "king", P: "pawn" };

export default function StarJourney({ stars }) {
  const [picked, setPicked] = useState(null);
  if (!stars?.items?.length) return null;
  const { items, by_task: best, earned, possible } = stars;
  const task = items.find(item => item.id === picked)
    || items.find(item => item.unlocked && !item.completed)
    || items.find(item => item.unlocked && best[item.id] < 3)
    || items[0];
  const count = best[task.id] || 0;
  return (
    <section className="star-journey" aria-label="Звёзды курса">
      <header>
        <h3>Звёзды курса</h3>
        <b>★ {earned} <small>из {possible}</small></b>
      </header>
      <div className="star-route">
        {items.map(item => (
          <button type="button" key={item.id} aria-pressed={task.id === item.id}
            aria-label={`${item.title}, ${best[item.id]} из 3`}
            onClick={() => setPicked(item.id)} className={item.unlocked ? "" : "locked"}>
            <img src={`/pieces/white_${pieces[item.piece] || "pawn"}.svg`} alt="" />
            <span aria-hidden="true">{[1,2,3].map(n =>
              <i key={n} className={best[item.id] >= n ? "lit" : ""}>★</i>)}</span>
          </button>
        ))}
      </div>
      <footer aria-live="polite">
        <div><strong>{task.title}</strong>
          <p>{!task.unlocked ? "Пройдите предыдущее задание урока."
            : count === 3 ? "Личный рекорд достигнут. Все цели взяты за минимум ходов."
            : task.completed ? "Попробуйте пройти без лишних ходов."
            : count ? "Осталось собрать все цели за одну попытку." : "Берите по одной цели каждым ходом."}</p>
        </div>
        <Link to={task.unlocked ? `/training?module=pieces&task=${task.id}` : "/training?module=pieces"}>
          {!task.unlocked ? "К урокам" : count === 3 ? "Повторить" : count ? "Улучшить" : "Начать"}
        </Link>
      </footer>
    </section>
  );
}
