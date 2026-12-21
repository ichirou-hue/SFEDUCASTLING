import { useEffect } from "react";

function Trophy() {
  return <svg className="pvp-trophy" viewBox="0 0 96 88" aria-hidden="true">
    <defs>
      <linearGradient id="pvp-cup">
        <stop stopColor="#b87924"/><stop offset=".25" stopColor="#fff2b6"/>
        <stop offset=".53" stopColor="#f5bb48"/><stop offset=".85" stopColor="#cc812a"/>
        <stop offset="1" stopColor="#ffdc79"/>
      </linearGradient>
    </defs>
    <path d="M25 19H9Q9 46 34 46M71 19H87Q87 46 62 46" fill="none" stroke="#f8d782" strokeWidth="5" strokeLinejoin="round"/>
    <path fill="url(#pvp-cup)" d="M22 11H74Q73 50 52 54V63Q52 69 65 70V75H31V70Q44 69 44 63V54Q23 50 22 11Z"/>
    <path d="M22 11H74M30 78H66" stroke="#ffe8a6" strokeLinecap="round" strokeWidth="5"/>
    <path d="m48 20 3.6 7.6 8.4 1.1-6.1 5.9 1.5 8.4-7.4-4-7.4 4 1.5-8.4-6.1-5.9 8.4-1.1Z" fill="#79501d"/>
  </svg>;
}

const messages = {
  checkmate: ["Вы поставили мат", "Соперник поставил мат"],
  resignation: ["Соперник сдался", "Вы сдались"],
  timeout: ["У соперника закончилось время", "Ваше время истекло"],
  draw_agreement: ["Вы договорились о ничьей"],
  stalemate: ["На доске пат"],
  insufficient_material: ["Для мата не хватает фигур"],
  fifty_moves: ["50 ходов без взятий и ходов пешкой"],
  threefold_repetition: ["Позиция повторилась трижды"],
};

export default function PvpResult({ outcome, reason, score, onClose }) {
  useEffect(() => {
    const escape = (event) => { if (event.key === "Escape") onClose(); };
    window.addEventListener("keydown", escape);
    return () => window.removeEventListener("keydown", escape);
  }, [onClose]);

  return <div className={`pvp-finish is-${outcome}`}>
    <section className="pvp-medal" role="status" aria-label="Итог партии">
      <button className="pvp-dismiss" aria-label="Закрыть итог партии" onClick={onClose}>×</button>
      {outcome === "win" ? <>
        <div className="pvp-sparks" aria-hidden="true">
          {Array.from({ length: 28 }, (_, i) => <i key={i} style={{
            left: (i * 37 % 100) + "%", animationDelay: (i % 7) * .09 + "s",
          }} />)}
        </div>
        <Trophy />
      </> : <div className="pvp-end-symbol" aria-hidden="true">{outcome === "draw" ? "½" : "♚"}</div>}
      <h2>{outcome === "win" ? "Победа!" : outcome === "draw" ? "Ничья" : "Поражение"}</h2>
      <p>{messages[reason]?.[outcome === "loss" ? 1 : 0]}</p>
      <div className="pvp-score"><span>Белые</span><b>{score}</b><span>Чёрные</span></div>
      <button className="pvp-view-board" onClick={onClose}>Посмотреть доску</button>
    </section>
  </div>;
}
