import { useLayoutEffect, useRef } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import "./PlayModeSwitcher.css";

export function getPlayMode(location) {
  const mode = new URLSearchParams(location.search).get("mode");
  return ["human", "tournament"].includes(mode) ? mode : "robot";
}

export default function PlayModeSwitcher() {
  const location = useLocation();
  const navigate = useNavigate();
  const mode = getPlayMode(location);
  const rootRef = useRef(null);

  /*
   * На широком десктопе три колонки (история, доска, чат) несимметричны:
   * доска смещена относительно центра страницы. Держим переключатель
   * ровно над центром доски - пересчитываем при изменении раскладки,
   * окна и анимации сворачивания чата.
   *
   * Сдвиг нужен только экземпляру в колонке доски (.board-stage): на
   * странице PvP тот же компонент стоит в своей шапке, а скрытая
   * MainPage держит в DOM другую доску с нулевыми размерами - с ней
   * переключатель PvP не должен совпадать.
   */
  useLayoutEffect(() => {
    const el = rootRef.current;
    if (!el) return undefined;

    const stage = el.closest(".board-stage");
    if (!stage) {
      el.style.removeProperty("--play-mode-shift");
      return undefined;
    }

    let frame = 0;

    const measure = () => {
      frame = 0;
      const board = stage.querySelector(".board-wrapper");
      const wide = window.matchMedia("(min-width: 1451px)").matches;
      const boardRect = board?.getBoundingClientRect();
      // Нулевая ширина = страница режима скрыта через display:none
      // (keep-alive держит оба экрана в DOM). По такой доске сдвиг
      // не считаем, иначе получится мусорное значение.
      if (!wide || !boardRect || boardRect.width === 0) {
        el.style.removeProperty("--play-mode-shift");
        return;
      }
      const currentShift =
        parseFloat(getComputedStyle(el).getPropertyValue("--play-mode-shift")) || 0;
      const rect = el.getBoundingClientRect();
      const baseCenter = rect.left + rect.width / 2 - currentShift;
      const shift = boardRect.left + boardRect.width / 2 - baseCenter;
      el.style.setProperty("--play-mode-shift", `${Math.round(shift * 10) / 10}px`);
    };

    const schedule = () => {
      if (!frame) frame = window.requestAnimationFrame(measure);
    };

    measure();
    window.addEventListener("resize", schedule);
    window.addEventListener("orientationchange", schedule);

    let observer;
    if (typeof ResizeObserver !== "undefined") {
      observer = new ResizeObserver(schedule);
      const board = stage.querySelector(".board-wrapper");
      const main = stage.closest(".main-area");
      if (board) observer.observe(board);
      observer.observe(stage);
      if (main) observer.observe(main);
      observer.observe(el);
    }

    return () => {
      if (frame) window.cancelAnimationFrame(frame);
      window.removeEventListener("resize", schedule);
      window.removeEventListener("orientationchange", schedule);
      observer?.disconnect();
    };
    // Пересчитываем и при смене режима: keep-alive не перемонтирует
    // страницы, а скрытая доска не даёт корректной геометрии.
  }, [mode]);

  const selectMode = (nextMode) => {
    const search = new URLSearchParams(location.search);
    if (nextMode !== "robot") search.set("mode", nextMode);
    else search.delete("mode");

    const query = search.toString();
    navigate({
      pathname: "/play",
      search: query ? `?${query}` : "",
      hash: location.hash,
    }, { replace: true });
  };

  return (
    <section className="play-mode-picker" ref={rootRef} aria-label="Выбор соперника">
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
        <button
          type="button"
          className="play-mode-picker__button"
          aria-pressed={mode === "tournament"}
          onClick={() => selectMode("tournament")}
        >
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <path d="M7 3h10v6a5 5 0 0 1-10 0zM7 5H3v2q0 5 5 5m9-7h4v2q0 5-5 5M12 14v6m-5 1h10" />
          </svg>
          <span>Турнир</span>
        </button>
      </div>
    </section>
  );
}
