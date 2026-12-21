import { useLocation, useNavigate } from "react-router-dom";
import "./PlayModeSwitcher.css";

export function getPlayMode(location) {
  return new URLSearchParams(location.search).get("mode") === "human" ? "human" : "robot";
}

export default function PlayModeSwitcher() {
  const location = useLocation();
  const navigate = useNavigate();
  const mode = getPlayMode(location);

  const selectMode = (nextMode) => {
    const search = new URLSearchParams(location.search);
    if (nextMode === "human") search.set("mode", "human");
    else search.delete("mode");

    const query = search.toString();
    navigate({
      pathname: "/play",
      search: query ? `?${query}` : "",
      hash: location.hash,
    }, { replace: true });
  };

  return (
    <section className="play-mode-picker" aria-label="Выбор соперника">
      <span className="play-mode-picker__label">ВЫБЕРИ СОПЕРНИКА</span>
      <div className="play-mode-picker__options" role="group" aria-label="Режим игры">
        <button
          type="button"
          className="play-mode-picker__button"
          aria-pressed={mode === "robot"}
          onClick={() => selectMode("robot")}
        >
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <path d="M9 5V3m6 2V3M7 7h10a3 3 0 0 1 3 3v7a3 3 0 0 1-3 3H7a3 3 0 0 1-3-3v-7a3 3 0 0 1 3-3Z" />
            <path d="M8.5 11h.01M15.5 11h.01M8 15h8" />
          </svg>
          <span>С роботом</span>
        </button>
        <button
          type="button"
          className="play-mode-picker__button"
          aria-pressed={mode === "human"}
          onClick={() => selectMode("human")}
        >
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <circle cx="9" cy="8" r="3" />
            <path d="M3.5 20a5.5 5.5 0 0 1 11 0m3-15a3 3 0 0 1 0 6m1 3.5a5 5 0 0 1 2 4" />
          </svg>
          <span>С человеком</span>
        </button>
      </div>
    </section>
  );
}
