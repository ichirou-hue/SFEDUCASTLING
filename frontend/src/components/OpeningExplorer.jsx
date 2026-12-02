import { useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import MiniBoard from "./MiniBoard.jsx";
import { fetchOpeningExplorer, searchOpeningLines } from "../api.js";
import {
  START_FEN,
  explorerSourceNote,
  formatGames,
  lineNotation,
  movePercents,
  openingTitle,
} from "../openingExplorerModel.js";
import "./OpeningExplorer.css";

const SEARCH_DEBOUNCE_MS = 250;
const SEARCH_MIN_LENGTH = 2;

function pathFromSearchResult(item) {
  const line = Array.isArray(item?.line) ? item.line : [];
  const fens = Array.isArray(item?.fens) ? item.fens : [];
  return line.map((san, index) => ({
    san,
    fen: fens[index] || "",
  }));
}

function MoveStats({ move }) {
  const percents = movePercents(move);
  if (!percents) {
    return <span className="opening-move-note">линия базы</span>;
  }

  return (
    <span className="opening-move-stats">
      <span className="opening-move-games">{formatGames(percents.total)}</span>
      <span
        className="opening-move-bar"
        title={`Белые ${Math.round(percents.white)}%, ничьи ${Math.round(
          percents.draws,
        )}%, чёрные ${Math.round(percents.black)}%`}
      >
        <span
          className="opening-move-bar-white"
          style={{ width: `${percents.white}%` }}
        />
        <span
          className="opening-move-bar-draw"
          style={{ width: `${percents.draws}%` }}
        />
        <span
          className="opening-move-bar-black"
          style={{ width: `${percents.black}%` }}
        />
      </span>
      {move.average_rating ? (
        <span className="opening-move-rating">~{move.average_rating}</span>
      ) : null}
    </span>
  );
}

export default function OpeningExplorer({
  open,
  fen,
  orientation = "white",
  onClose,
  onPlayLine,
}) {
  const [baseFen, setBaseFen] = useState(fen || START_FEN);
  const [path, setPath] = useState([]);
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [query, setQuery] = useState("");
  const [results, setResults] = useState(null);
  const [searching, setSearching] = useState(false);
  const closeRef = useRef(null);

  const currentFen = path.length ? path[path.length - 1].fen : baseFen;
  const opening = data?.opening || null;
  const moves = data?.moves || [];
  const notation = useMemo(() => lineNotation(path), [path]);

  // Каждое открытие начинается с позиции на доске, а не с прошлого раза.
  useEffect(() => {
    if (!open) return;
    setBaseFen(fen || START_FEN);
    setPath([]);
    setData(null);
    setError("");
    setQuery("");
    setResults(null);
    setSearching(false);
    const timer = window.setTimeout(() => closeRef.current?.focus(), 0);
    return () => window.clearTimeout(timer);
  }, [open]); // позиция на доске берётся в момент открытия

  useEffect(() => {
    if (!open) return undefined;
    const onKeyDown = (event) => {
      if (event.key === "Escape") onClose?.();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  useEffect(() => {
    if (!open || !currentFen) return undefined;

    let cancelled = false;
    setLoading(true);
    setError("");

    fetchOpeningExplorer(currentFen)
      .then((payload) => {
        if (cancelled) return;
        setData(payload);
        if (payload?.error && !(payload.moves || []).length) {
          setError(payload.error);
        }
      })
      .catch(() => {
        if (cancelled) return;
        setData(null);
        setError("Не удалось загрузить линии дебюта.");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [open, currentFen]);

  useEffect(() => {
    if (!open) return undefined;
    const needle = query.trim();
    if (needle.length < SEARCH_MIN_LENGTH) {
      setResults(null);
      setSearching(false);
      return undefined;
    }

    let cancelled = false;
    const timer = window.setTimeout(() => {
      setSearching(true);
      searchOpeningLines(needle)
        .then((payload) => {
          if (!cancelled) setResults(payload?.openings || []);
        })
        .catch(() => {
          if (!cancelled) setResults([]);
        })
        .finally(() => {
          if (!cancelled) setSearching(false);
        });
    }, SEARCH_DEBOUNCE_MS);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [open, query]);

  if (!open) return null;

  const playMove = (move) => {
    if (!move?.san) return;
    const nextFen = move.fen || "";
    if (!nextFen) return;
    setPath((previous) => [
      ...previous,
      { san: move.san, fen: nextFen, uci: move.uci },
    ]);
    setQuery("");
    setResults(null);
  };

  const goBack = () => {
    setPath((previous) => previous.slice(0, -1));
  };

  const goToStep = (length) => {
    setPath((previous) => previous.slice(0, length));
  };

  const openLine = (item) => {
    const nextPath = pathFromSearchResult(item);
    if (!nextPath.length || !nextPath[nextPath.length - 1].fen) return;
    setBaseFen(START_FEN);
    setPath(nextPath);
    setQuery("");
    setResults(null);
  };

  const resetToStart = () => {
    setBaseFen(START_FEN);
    setPath([]);
  };

  const resetToGame = () => {
    setBaseFen(fen || START_FEN);
    setPath([]);
  };

  const content = (
    <div
      className="opening-explorer-overlay"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose?.();
      }}
    >
      <div
        className="opening-explorer"
        role="dialog"
        aria-modal="true"
        aria-labelledby="opening-explorer-title"
      >
        <header className="opening-explorer-head">
          <div>
            <span className="opening-explorer-kicker">ДЕБЮТЫ И ЛИНИИ</span>
            <h2 id="opening-explorer-title">
              {openingTitle(opening) ||
                (path.length ? "Позиция вне базы ECO" : "Дерево дебютов")}
            </h2>
            {opening?.eco ? (
              <span className="opening-explorer-eco">{opening.eco}</span>
            ) : null}
          </div>
          <button
            ref={closeRef}
            type="button"
            className="opening-explorer-close"
            onClick={onClose}
            aria-label="Закрыть разбор дебютов"
          >
            ×
          </button>
        </header>

        <div className="opening-explorer-search">
          <input
            type="search"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Найти дебют: название, ECO или ходы"
            aria-label="Поиск дебюта"
          />
          {searching ? (
            <span className="opening-explorer-search-note">Ищу...</span>
          ) : null}
          {results ? (
            <div className="opening-explorer-results">
              {results.length ? (
                <>
                  <div className="opening-result-head" aria-hidden="true">
                    <span>ECO</span>
                    <span>Название</span>
                    <span>Ходы линии</span>
                  </div>
                  {results.map((item) => (
                    <button
                      key={`${item.eco}-${item.name}-${item.pgn}`}
                      type="button"
                      className="opening-explorer-result"
                      onClick={() => openLine(item)}
                    >
                      <span className="opening-result-eco">{item.eco}</span>
                      <span className="opening-result-name">
                        {item.name_ru || item.name}
                        {item.name_ru && item.name_ru !== item.name ? (
                          <em>{item.name}</em>
                        ) : null}
                      </span>
                      <span className="opening-result-line">
                        {item.line?.slice(0, 6).join(" ")}
                      </span>
                    </button>
                  ))}
                </>
              ) : (
                <div className="opening-explorer-empty">
                  Ничего не найдено. Попробуйте «сицилианская», «Najdorf» или
                  «B90».
                </div>
              )}
            </div>
          ) : null}
        </div>

        <div className="opening-explorer-body">
          <div className="opening-explorer-board">
            <MiniBoard fen={currentFen} width={300} orientation={orientation} />
            <div className="opening-explorer-notation" title={notation}>
              {notation || "Начальная позиция"}
            </div>
            <div className="opening-explorer-nav">
              <button type="button" onClick={goBack} disabled={!path.length}>
                ← Назад
              </button>
              <button type="button" onClick={resetToStart}>
                В начало
              </button>
              <button type="button" onClick={resetToGame}>
                К партии
              </button>
            </div>
            {onPlayLine ? (
              <button
                type="button"
                className="opening-explorer-play"
                onClick={() => {
                  onPlayLine(currentFen);
                  onClose?.();
                }}
                title="Поставить эту позицию на доску и играть дальше"
              >
                Играть с этой позиции
              </button>
            ) : null}
          </div>

          <div className="opening-explorer-moves">
            <div className="opening-explorer-breadcrumb">
              <button type="button" onClick={() => goToStep(0)}>
                Начало
              </button>
              {path.map((step, index) => (
                <button
                  key={`${step.san}-${index}`}
                  type="button"
                  onClick={() => goToStep(index + 1)}
                >
                  {step.san}
                </button>
              ))}
            </div>

            {loading ? (
              <div className="opening-explorer-state">Загружаю линии...</div>
            ) : null}

            {!loading && error ? (
              <div className="opening-explorer-state opening-explorer-state--error">
                {error}
              </div>
            ) : null}

            {!loading && moves.length ? (
              <>
                <p className="opening-explorer-lead">
                  Выберите продолжение, чтобы посмотреть другую линию. Доска
                  слева показывает позицию, партия не меняется.
                </p>
                <div className="opening-move-head" aria-hidden="true">
                  <span>Ход</span>
                  <span>Линия</span>
                  <span>Партий · итог · ср. рейтинг</span>
                </div>
                <ul className="opening-move-list">
                  {moves.map((move) => (
                    <li key={move.uci}>
                      <button
                        type="button"
                        className="opening-move-row"
                        onClick={() => playMove(move)}
                        title={
                          move.name_ru || move.name
                            ? `Перейти к линии: ${move.name_ru || move.name}`
                            : "Перейти к этой линии"
                        }
                      >
                        <span className="opening-move-san">{move.san}</span>
                        <span className="opening-move-name">
                          {move.eco ? (
                            <span className="opening-move-eco">{move.eco}</span>
                          ) : null}
                          {move.name_ru || move.name || "продолжение"}
                        </span>
                        <MoveStats move={move} />
                      </button>
                    </li>
                  ))}
                </ul>
                <p className="opening-explorer-legend">
                  <span>
                    <b>Партий</b> - сколько партий мастеров сыграно этим ходом
                  </span>
                  <span>
                    <b>Полоса</b> - доля побед белых, ничьих и побед чёрных
                  </span>
                  <span>
                    <b>~NNNN</b> - средний рейтинг игроков
                  </span>
                  <span>
                    <b>ECO</b> - код дебюта (A00-E99)
                  </span>
                </p>
              </>
            ) : null}

            {!loading && !error && !moves.length ? (
              <div className="opening-explorer-state">
                База не знает продолжений из этой позиции. Вернитесь к началу
                или к партии и выберите другую линию.
              </div>
            ) : null}
          </div>
        </div>

        <footer className="opening-explorer-foot">
          <span>{explorerSourceNote(data)}</span>
          <span className="opening-explorer-hint">Esc - закрыть</span>
        </footer>
      </div>
    </div>
  );

  return createPortal(content, document.body);
}
