import { useEffect, useState } from "react";
import { fetchRatingBandProgress, getAccessToken } from "../api.js";
import { Link } from "react-router-dom";
import "./RatingBandProgress.css";

export default function RatingBandProgress({ compact = false, userId = null }) {
  const [progress, setProgress] = useState(null);

  useEffect(() => {
    let cancelled = false;

    const load = () => {
      if (!getAccessToken()) {
        setProgress(null);
        return;
      }
      fetchRatingBandProgress()
        .then((data) => {
          if (!cancelled) setProgress(data);
        })
        .catch(() => {
          if (!cancelled) setProgress(null);
        });
    };

    load();
    window.addEventListener("sfedu-assessment-updated", load);
    return () => {
      cancelled = true;
      window.removeEventListener("sfedu-assessment-updated", load);
    };
  }, [userId]);

  if (!progress?.current_band) return null;

  const current = progress.current_band;
  const next = progress.next_band;
  const { wins = 0, total = 4, active } = progress.tournament || {};
  const access = progress.final_access;
  const percent = total ? Math.round(wins * 100 / total) : 100;
  const label = next
    ? `Прогресс от уровня «${current.title}» до уровня «${next.title}»`
    : "Достигнут максимальный рейтинговый уровень";

  let tournamentLabel;
  if (access?.unlocked) {
    tournamentLabel = `${active ? "Продолжить финал" : "Финал открыт"} · ${access.elo} Elo →`;
  } else if (access && wins === access.wins_required) {
    tournamentLabel = `Финал ${access.elo} Elo · Пройдено модулей ${access.completed}/${access.total} →`;
  } else if (next) {
    tournamentLabel = `${active ? "Продолжить турнир" : "Турнир"} за уровень «${next.title}» · ${wins} из ${total} побед →`;
  }

  return (
    <section
      className={`rating-band-progress${compact ? " rating-band-progress--compact" : ""}`}
      aria-label="Прогресс рейтингового уровня"
    >
      <div className="rating-band-progress__header">
        <div className="rating-band-progress__title">
          <span>Ваш уровень</span>
          <strong>{current.title}</strong>
        </div>
        <div className="rating-band-progress__rating">
          {progress.rating_available ? progress.rating.toLocaleString("ru-RU") : "н/д"}
          <small>рейтинг</small>
        </div>
      </div>

      <div
        className="rating-band-progress__track"
        role="progressbar"
        aria-valuenow={percent}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-label={label}
      >
        <span style={{ width: `${percent}%` }} />
      </div>

      <div className="rating-band-progress__caption">
        {progress.is_max_band ? "Достигнут максимальный рейтинговый уровень" : (
          <Link to="/play?mode=tournament" style={{ color: "inherit" }}>
            {tournamentLabel}
          </Link>
        )}
      </div>
    </section>
  );
}
