import { ArchiveImport } from "./Club.jsx";
import { useEffect, useMemo, useRef, useState } from "react";
import { Chess } from "chess.js";
import { Link, Navigate, useParams, useSearchParams } from "react-router-dom";
import {
  requestPvpApi as api,
  fetchExplainMove,
  fetchLocalGameHistory,
  fetchGameMistakes,
  fetchReviewOpeningForGame,
  submitGameMistakeAttempt,
  evaluateMistakeMove,
  getAccessToken,
  getStoredUser,
  reviewGame,
  reviewOpening,
} from "../api.js";
import copyText from "../clipboard.js";
import { getLocalBotGames } from "../localBotGames.js";
import { playMoveSound } from "../moveSound.js";
import { buildPgn } from "../pgn.js";
import { formatEval, gradeKeyFor, reviewStageText, reviewStepMs } from "../reviewEval.js";
import {
  coachPositionKey,
  deviationNotice,
  moveTheoryTag,
  openingSummaryMessage,
  theoryByPly,
} from "../reviewOpening.js";
import MiniBoard from "./MiniBoard.jsx";
import MoveGradeBadge from "./MoveGradeBadge.jsx";
import {
  CoachLog,
  OpeningChip,
  OpeningTab,
  ReviewTabs,
  TheoryHint,
  tabButtonId,
  tabPanelId,
} from "./ReviewOpening.jsx";
import "./GameReviewPage.css";

const GRADES = {
  brilliant: ["◆", "Бриллиантовый"],
  best: ["★", "Лучший"], excellent: ["!", "Отличный"],
  good: ["✓", "Хороший"], inaccuracy: ["?!", "Неточность"],
  mistake: ["?", "Ошибка"], blunder: ["??", "Зевок"],
};

function parsePgn(source) {
  const game = new Chess();
  game.loadPgn(source.trim());
  const history = game.history({ verbose: true });
  if (history.length < 1) throw new Error("В партии нет ходов.");
  const positions = [history[0].before, ...history.map((move) => move.after)];
  const moves = history.map((move) => `${move.from}${move.to}${move.promotion || ""}`);
  return { moves, positions, startFen: positions[0], sanMoves: history.map((move) => move.san), headers: game.header() };
}

const STANDARD_START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w";
const startsFromStandardPosition = (fen) => (fen || "").startsWith(STANDARD_START);

// Сервер разбирает партию в общем бюджете времени (см.
// backend/analysis/engine_eval.py: TOTAL_REVIEW_BUDGET_MS), поэтому
// автопрокрутка во время разбора идёт тем же темпом - см. reviewStepMs
// в reviewEval.js.

// Длительность переезда фигур при смене хода: при воспроизведении доска
// должна двигаться в реальном времени, а не перескакивать скачком.
const REVIEW_BOARD_ANIMATION_MS = 250;

function fromServerGame(saved) {
  let chess;
  try {
    chess = new Chess(saved.start_fen || undefined);
    saved.moves.forEach((move) => chess.move(move));
  } catch { return null; }
  if (chess.history().length < 1) return null;
  if (saved.white) chess.header("White", saved.white);
  if (saved.black) chess.header("Black", saved.black);
  chess.header("Result", saved.result || "*");
  return {
    id: `server-${saved.id}`, pgn: chess.pgn(), playedAt: saved.played_at,
    elo: saved.elo, result: saved.result, playerColor: saved.player_color,
    engine: saved.engine || "maia3", opponent: saved.opponent || null,
    white: saved.white || null, black: saved.black || null,
  };
}

function serverGameId(id) {
  const value = String(id ?? "");
  return value.startsWith("server-") ? value.slice("server-".length) : null;
}

function moveSignature(game) {
  try { const parsed = parsePgn(game.pgn); return [parsed.startFen, ...parsed.moves].join(" "); } catch { return null; }
}

function finalPosition(game) {
  try { return parsePgn(game.pgn).positions.at(-1); } catch { return new Chess().fen(); }
}

function resultLabel(game) {
  if (game.result === "1/2-1/2") return "Ничья";
  if (game.result === (game.playerColor === "w" ? "1-0" : "0-1")) return "Победа";
  return "Поражение";
}

function gameTimestamp(value) {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? null : date;
}

function formatGameDate(value) {
  const date = gameTimestamp(value);
  if (!date) return "—";
  return new Intl.DateTimeFormat("ru-RU", {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(date);
}

// Дата PGN в формате YYYY.MM.DD по местному времени партии.
function pgnDate(value) {
  const date = gameTimestamp(value);
  if (!date) return "";
  const month = String(date.getMonth() + 1).padStart(2, "0");
  const day = String(date.getDate()).padStart(2, "0");
  return `${date.getFullYear()}.${month}.${day}`;
}

// Скачивание готового PGN: та же строка, что уходит в буфер обмена.
function downloadPgn(name, text) {
  const url = URL.createObjectURL(new Blob([text], { type: "application/x-chess-pgn" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

function evalLabel(cp) {
  if (cp == null) return "Оценка недоступна";
  const value = (cp / 100).toFixed(1);
  return `${cp > 0 ? "+" : ""}${value} · ${cp > 0 ? "лучше у белых" : cp < 0 ? "лучше у чёрных" : "равная позиция"}`;
}

const AREA_GRADIENT_ID = "review-eval-area";

function EvalChart({ plies, selected, onSelect }) {
  const wrapRef = useRef(null);
  const [width, setWidth] = useState(800);

  // График растягивается на всю ширину панели: viewBox задаётся в пикселях
  // контейнера, поэтому подписи и точки не искажаются, а пустых полей
  // слева и справа не остаётся.
  useEffect(() => {
    const node = wrapRef.current;
    if (!node) return undefined;

    const measure = () => {
      const next = Math.round(node.getBoundingClientRect().width);
      if (next > 0) setWidth(next);
    };

    measure();
    if (typeof ResizeObserver === "undefined") return undefined;

    const observer = new ResizeObserver(measure);
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  const height = 220;
  const pad = { top: 16, right: 14, bottom: 26, left: 40 };
  const plotWidth = Math.max(60, width - pad.left - pad.right);
  const plotHeight = height - pad.top - pad.bottom;
  const midY = pad.top + plotHeight / 2;
  const amplitude = plotHeight / 2 - 2;
  const lastIndex = Math.max(1, plies.length - 1);

  const points = plies
    .filter((ply) => ply.eval_cp != null)
    .map((ply) => {
      const index = ply.ply - 1;
      return {
        index,
        x: pad.left + (index / lastIndex) * plotWidth,
        y: midY - Math.tanh(ply.eval_cp / 450) * amplitude,
        evalCp: ply.eval_cp,
        eval_cp: ply.eval_cp,
        mate: ply.mate ?? null,
      };
    });

  const line = points.map((point) => `${point.x},${point.y}`).join(" ");
  const area =
    points.length > 1
      ? `M ${points[0].x} ${midY} L ${points
          .map((point) => `${point.x} ${point.y}`)
          .join(" L ")} L ${points[points.length - 1].x} ${midY} Z`
      : "";

  // Подписи по номерам ходов (не полуходов): примерно шесть отметок
  // на партию, первая и последняя - всегда.
  const totalMoves = Math.ceil(plies.length / 2);
  const moveStep = Math.max(1, Math.ceil(totalMoves / 6));
  const tickIndices = [];
  for (let move = 1; move <= totalMoves; move += moveStep) {
    tickIndices.push((move - 1) * 2);
  }
  const lastMoveIndex = (totalMoves - 1) * 2;
  if (lastMoveIndex >= 0 && !tickIndices.includes(lastMoveIndex)) {
    tickIndices.push(lastMoveIndex);
  }
  const ticks = [...new Set(tickIndices)].sort((a, b) => a - b);

  const selectedPoint = points.find((point) => point.index === selected);

  return (
    <div className="review-chart-wrap" ref={wrapRef}>
      <svg
        className="review-chart"
        viewBox={`0 0 ${width} ${height}`}
        width="100%"
        height={height}
        role="img"
        aria-label="График оценки партии"
      >
        <defs>
          <linearGradient id={AREA_GRADIENT_ID} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="rgba(137, 201, 161, 0.28)" />
            <stop offset="100%" stopColor="rgba(137, 201, 161, 0.03)" />
          </linearGradient>
        </defs>

        {[0, 0.5, 1].map((part) => {
          const y = pad.top + plotHeight * part;
          return (
            <line
              key={part}
              x1={pad.left}
              x2={width - pad.right}
              y1={y}
              y2={y}
              className="review-chart-grid"
            />
          );
        })}

        <text x={pad.left - 8} y={pad.top + 4} className="review-chart-axis review-chart-axis--side">
          +5
        </text>
        <text x={pad.left - 8} y={midY} className="review-chart-axis review-chart-axis--side" dominantBaseline="middle">
          0
        </text>
        <text x={pad.left - 8} y={height - pad.bottom - 2} className="review-chart-axis review-chart-axis--side">
          −5
        </text>

        <line
          x1={pad.left}
          x2={width - pad.right}
          y1={midY}
          y2={midY}
          className="review-chart-zero"
        />

        {ticks.map((index) => {
          const x = pad.left + (index / lastIndex) * plotWidth;
          return (
            <g key={index}>
              <line
                x1={x}
                x2={x}
                y1={midY + plotHeight / 2}
                y2={midY + plotHeight / 2 + 5}
                className="review-chart-tick"
              />
              <text x={x} y={height - 7} className="review-chart-axis" textAnchor="middle">
                {index / 2 + 1}
              </text>
            </g>
          );
        })}

        {selectedPoint && (
          <line
            x1={selectedPoint.x}
            x2={selectedPoint.x}
            y1={pad.top}
            y2={midY + plotHeight / 2}
            className="review-chart-guide"
          />
        )}

        {area && <path d={area} fill={`url(#${AREA_GRADIENT_ID})`} className="review-chart-area" />}
        {points.length > 1 && <polyline points={line} className="review-chart-line" />}

        {points.length === 0 && (
          <text
            x={width / 2}
            y={midY}
            className="review-chart-empty"
            textAnchor="middle"
            dominantBaseline="middle"
          >
            Оценки ходов появятся после анализа
          </text>
        )}

        {points.map((point) => (
          <g key={point.index}>
            <circle
              cx={point.x}
              cy={point.y}
              r={12}
              className="review-chart-hit"
              onClick={() => onSelect(point.index)}
              tabIndex={0}
              onKeyDown={(event) => {
                if (event.key === "Enter" || event.key === " ") {
                  onSelect(point.index);
                }
              }}
            >
              <title>Ход {point.index + 1}: {formatEval(point)}</title>
            </circle>
            <circle
              cx={point.x}
              cy={point.y}
              r={point.index === selected ? 6.5 : 2.6}
              className={`review-chart-point${point.index === selected ? " is-selected" : ""}`}
            />
          </g>
        ))}
      </svg>
    </div>
  );
}

function historyKind(params) {
  const value = params.get("kind");
  return ["bot", "pvp"].includes(value) ? value : "all";
}

export function GameArchive() {
  const storedUserId = getStoredUser()?.id;
  const userId = storedUserId == null ? null : Number(storedUserId);
  const [games, setGames] = useState(() => getLocalBotGames(userId));
  const [params, setParams] = useSearchParams();
  const kind = historyKind(params);
  function filter(value) {
    setParams({ tab: "history", ...(value === "all" ? {} : { kind: value }) }, { replace: true });
  }
  const [cursor, page] = useState("");
  const [next, setNext] = useState(null);
  const [revision, refresh] = useState(0);
  const [loadingArchive, setLoadingArchive] = useState(() => Boolean(getAccessToken()));
  const [error, setError] = useState("");

  useEffect(() => {
    if (!getAccessToken()) return undefined;
    let active = true;
    setLoadingArchive(true);
    api("GET", "/api/game/local-history?limit=20&kind=" + kind + (cursor ? "&cursor=" + cursor : ""))
      .then((data) => {
        if (!active) return;
        const saved = (data.items || []).map(fromServerGame).filter(Boolean);
        setGames((previous) => {
          const local = kind === "pvp" ? [] : getLocalBotGames(userId);
          const merged = cursor ? [...previous] : [...local];
          const signatures = new Set(local.map(moveSignature).filter(Boolean));
          for (const game of saved) {
            if (game.engine !== "maia3" || !signatures.has(moveSignature(game))) merged.push(game);
          }
          return merged.sort((a, b) => new Date(b.playedAt) - new Date(a.playedAt));
        });
        setNext(data.next_cursor);
        setError("");
      })
      .catch(() => {
        if (active) setError("Не удалось загрузить архив.");
      })
      .finally(() => {
        if (active) setLoadingArchive(false);
      });
    return () => { active = false; };
  }, [userId, kind, cursor, revision]);

  return (
    <>
      {getAccessToken() && (
        <div className="club archive-tools">
          <div className="club-choice">
            {[["all", "Все"], ["bot", "С Maia"], ["pvp", "С людьми"]].map(([value, label]) => (
              <button
                type="button"
                key={value}
                aria-pressed={kind === value}
                onClick={() => { filter(value); page(""); setNext(null); }}
              >
                {label}
              </button>
            ))}
          </div>
          <ArchiveImport refresh={() => { filter("all"); page(""); refresh((v) => v + 1); }} />
        </div>
      )}
      {loadingArchive ? (
        <p className="gm-history-status" role="status" aria-busy="true">
          <span className="gm-spinner" aria-hidden="true" /> Загружаем историю партий…
        </p>
      ) : error ? (
        <div className="game-mistakes-alert" role="alert">{error}</div>
      ) : (
        <section className="review-archive">
          {games.length ? games.map((game) => (
            <Link
              key={game.id}
              className="review-game-row"
              to={`/review/game/${encodeURIComponent(game.id)}${kind === "all" ? "" : `?kind=${kind}`}`}
              target="_blank"
              rel="noopener noreferrer"
            >
              <div className="review-game-info">
                <strong>{resultLabel(game)}</strong>
                <span>
                  {game.engine === "pvp" ? `PvP · ${game.opponent || "соперник"}`
                    : game.engine === "import" ? "Импорт" : `Maia ${game.elo ?? "—"}`} · {game.playerColor === "b" ? "игра чёрными" : "игра белыми"}
                </span>
                <span>{formatGameDate(game.playedAt)}</span>
                <span className="review-game-open">Открыть разбор ↗</span>
              </div>
              <div className="review-game-board" aria-label="Финальная позиция партии">
                <MiniBoard fen={finalPosition(game)} width={Math.min(180, Math.max(130, window.innerWidth - 225))} />
              </div>
            </Link>
          )) : <p className="review-empty">Завершённых партий пока нет. Сыграйте партию на странице «Игра» или «PvP».</p>}
        </section>
      )}
      {!loadingArchive && !error && next && (
        <div className="club">
          <button type="button" disabled={loadingArchive} onClick={() => page(next)}>Показать ещё</button>
        </div>
      )}
    </>
  );
}

export default function GameReviewPage() {
  const { gameId } = useParams();
  const [params] = useSearchParams();
  const kind = historyKind(params);
  const historyUrl = "/mistakes?tab=history" + (kind === "all" ? "" : `&kind=${kind}`);
  const mistakes = new URLSearchParams();
  for (const key of ["status", "page"]) {
    if (params.has(key)) mistakes.set(key, params.get(key));
  }
  const suffix = mistakes.size ? `?${mistakes}` : "";
  const detail = Boolean(gameId);
  const storedUserId = getStoredUser()?.id;
  const userId = storedUserId == null ? null : Number(storedUserId);
  const [selectedGame, setSelectedGame] = useState(() =>
    getLocalBotGames(userId).find((game) => game.id === gameId) || null);
  const [parsed, setParsed] = useState(null);
  const [report, setReport] = useState(null);
  const [selected, setSelected] = useState(-1);
  const [playing, setPlaying] = useState(false);
  const [reviewing, setReviewing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [side, setSide] = useState("w");
  const [practice, setPractice] = useState(false);
  const [bestMove, setBestMove] = useState(null);
  const [practiceMessage, setPracticeMessage] = useState("");
  const [practiceLoading, setPracticeLoading] = useState(false);
  const [pgnNotice, setPgnNotice] = useState("");
  const [promotion, setPromotion] = useState("q");
  const [hintShown, setHintShown] = useState(false);
  const [savedMistakes, setSavedMistakes] = useState([]);
  const [savedGameId, setSavedGameId] = useState(null);
  const [serverPending, setServerPending] = useState(false);
  const practiceRequestRef = useRef(0);
  const [openingLayer, setOpeningLayer] = useState(null);
  const [openingLoading, setOpeningLoading] = useState(false);
  const [reviewTab, setReviewTab] = useState("moves");
  const [coachMessages, setCoachMessages] = useState([]);
  const [explainingKey, setExplainingKey] = useState(null);
  const [explainedPlies, setExplainedPlies] = useState(() => new Set());
  const coachSeenRef = useRef(new Set());
  const coachIdRef = useRef(0);
  const layerTokenRef = useRef(0);
  const theoryMap = useMemo(() => theoryByPly(openingLayer), [openingLayer]);
  const explaining = selected >= 0 && explainingKey === selected;

  useEffect(() => {
    if (!getAccessToken() || !gameId) return undefined;
    let active = true;
    if (!/^server-[0-9]+$/.test(gameId)) return undefined;
    api("GET", "/api/game/" + gameId.slice(7)).then((row) => {
      if (!active) return;
      const game = fromServerGame({ ...row, moves: row.moves.map((move) => move.uci) });
      if (!game) throw new Error();
      setSelectedGame(game);
    }).catch(() => {
      if (active) setError("Не удалось открыть партию.");
    });
    return () => { active = false; };
  }, [gameId]);

  useEffect(() => {
    if (!detail || !selectedGame) return;
    let active = true;
    let game;
    try { game = parsePgn(selectedGame.pgn); }
    catch (cause) {
      const raw = String(cause?.message || "");
      setError(raw.startsWith("Invalid move in PGN")
        ? "Не удалось разобрать партию: в PGN есть некорректный ход."
        : raw || "Не удалось прочитать партию.");
      return;
    }
    setParsed(game);
    setSelected(-1);
    // Разбор не должен прокручивать партию: пока Stockfish считает оценки,
    // доска оставалась на последней позиции (а в матовой партии - на мате).
    // Начинаем с начала партии, повтор включается кнопкой «Воспроизвести».
    setPlaying(false);
    setSide(selectedGame.playerColor || "w");
    setBusy(true);
    // Пока сервер считает оценки, сами пролистываем партию: иначе страница
    // выглядит зависшей на начальной позиции с нулевым прогрессом.
    setReviewing(true);
    setReport(null);
    setError("");
    const startFen = startsFromStandardPosition(game.startFen) ? null : game.startFen;
    reviewGame(game.moves, selectedGame.playerColor || "w", startFen, true)
      .then((data) => {
        if (!active) return;
        setReport({ white: data.white, black: data.black });
        // После разбора возвращаем доску на старт: оценки уже загружены,
        // пользователь листает партию сам.
        setReviewing(false);
        setPlaying(false);
        setSelected(-1);
      })
      .catch((cause) => {
        if (!active) return;
        setReviewing(false);
        setPlaying(false);
        setSelected(-1);
        setError(cause?.response?.data?.detail || "Не удалось оценить ходы Stockfish. Партию можно просмотреть без оценок.");
      })
      .finally(() => { if (active) setBusy(false); });
    return () => { active = false; };
  }, [detail, selectedGame?.id]);

  // У серверной партии уже есть точный ID. Для локальной ждём фоновую запись
  // и сверяем начальную позицию, ходы и сторону игрока с его архивом.
  useEffect(() => {
    setSavedMistakes([]);
    setSavedGameId(null);
    setServerPending(false);
    if (!detail || !selectedGame || !getAccessToken()) return;
    const serverId = /^server-([0-9]+)$/.exec(selectedGame.id)?.[1];
    const signature = serverId ? null : moveSignature(selectedGame);
    if (!serverId && !signature) return;
    let active = true;
    let timer;
    const sync = async () => {
      try {
        let id = serverId;
        if (!id) {
          const history = await fetchLocalGameHistory();
          if (!active) return;
          const linked = history.find((game) => {
            if (game.engine !== (selectedGame.engine || "maia3")) return false;
            if (game.player_color !== selectedGame.playerColor || game.result !== selectedGame.result) return false;
            const candidate = fromServerGame(game);
            return candidate && moveSignature(candidate) === signature;
          });
          id = linked?.id;
        }
        if (id) {
          const stored = await fetchGameMistakes({ game_id: id, limit: 100 });
          if (!active) return;
          setSavedMistakes(stored.items || []);
          setSavedGameId(id);
          setServerPending(false);
          return;
        }
      } catch {
        if (!active) return;
      }
      setServerPending(true);
      timer = setTimeout(sync, 9000);
    };
    sync();
    return () => { active = false; clearTimeout(timer); };
  }, [detail, selectedGame]);

  // Дебютный слой: теория, отклонение и продолжения. Грузится отдельно и
  // не блокирует разбор — без него страница работает как раньше.
  useEffect(() => {
    layerTokenRef.current += 1;
    setOpeningLayer(null);
    setOpeningLoading(false);
    setCoachMessages([]);
    setReviewTab("moves");
    setExplainingKey(null);
    setExplainedPlies(new Set());
    coachSeenRef.current = new Set();
    coachIdRef.current = 0;
    if (!detail || !parsed) return undefined;

    let active = true;
    setOpeningLoading(true);
    const startFen = startsFromStandardPosition(parsed.startFen) ? null : parsed.startFen;
    const serverId = serverGameId(selectedGame?.id);
    const request = serverId && getAccessToken()
      ? fetchReviewOpeningForGame(serverId, true).catch(() => reviewOpening(parsed.moves, startFen, true))
      : reviewOpening(parsed.moves, startFen, true);
    request
      .then((data) => { if (active) setOpeningLayer(data || null); })
      .catch(() => { if (active) setOpeningLayer(null); })
      .finally(() => { if (active) setOpeningLoading(false); });
    return () => { active = false; };
  }, [detail, parsed, selectedGame?.id]);

  // Первое сообщение тренера: название дебюта и итог дебютной фазы.
  useEffect(() => {
    if (!openingLayer) return;
    const text = openingSummaryMessage(openingLayer);
    if (!text) return;
    setCoachMessages((list) => (
      list.some((message) => message.kind === "summary")
        ? list
        : [{ id: "summary", kind: "summary", text }, ...list]
    ));
  }, [openingLayer]);

  // Комментарий к выбранному ходу — один раз на позицию (дебют + FEN).
  // Пока идёт автопрокрутка разбора, ходы перебираются сами — тренер
  // молчит, иначе лента заполнилась бы до того, как пользователь начал.
  useEffect(() => {
    if (!openingLayer?.available || selected < 0 || reviewing) return;
    const entry = theoryMap.get(selected + 1);
    if (!entry) return;
    const key = coachPositionKey(openingLayer, entry);
    if (!key || coachSeenRef.current.has(key)) return;
    const text = entry.comment
      || (entry.is_deviation ? deviationNotice(openingLayer) : `${entry.move_no}. ${entry.san} — ход теории.`);
    if (!text) return;
    coachSeenRef.current.add(key);
    coachIdRef.current += 1;
    const id = `coach-${coachIdRef.current}`;
    const kind = entry.is_deviation ? "deviation" : entry.in_book ? "theory" : "note";
    setCoachMessages((list) => [...list, { id, kind, text }]);
  }, [openingLayer, reviewing, selected, theoryMap]);

  // Автопрокрутка на время разбора: доходим до последнего хода и просто
  // останавливаемся - запрос может всё ещё выполняться.
  useEffect(() => {
    if (!reviewing || !parsed) return undefined;
    const last = parsed.moves.length - 1;
    if (selected >= last) return undefined;
    const step = reviewStepMs(parsed.moves.length);
    const timer = setTimeout(() => setSelected((current) => Math.min(last, current + 1)), step);
    return () => clearTimeout(timer);
  }, [reviewing, parsed, selected]);

  useEffect(() => {
    if (!playing || reviewing || !parsed) return;
    if (selected >= parsed.moves.length - 1) { setPlaying(false); return; }
    const timer = setTimeout(() => setSelected((current) => current + 1), 420);
    return () => clearTimeout(timer);
  }, [playing, reviewing, parsed, selected]);

  useEffect(() => {
    practiceRequestRef.current += 1;
    setPractice(false); setBestMove(null); setPracticeMessage(""); setPracticeLoading(false);
  }, [selected, selectedGame?.id]);

  const plies = useMemo(() => parsed?.moves.map((move, index) => {
    const fen = parsed.positions[index];
    const fields = fen.split(" ");
    const turn = fields[1];
    const analysis = (turn === "w" ? report?.white : report?.black)?.plies[index];
    return {
      ply: index + 1,
      move_no: Number(fields[5]) || Math.floor(index / 2) + 1,
      san: parsed.sanMoves[index],
      fen,
      turn,
      analysis,
      classification: analysis?.classification,
    };
  }) || [], [parsed, report]);
  const current = parsed?.positions[selected + 1] || new Chess().fen();
  const analysisPlies = report?.white?.plies || [];
  const currentAnalysis = selected >= 0 ? analysisPlies[selected] : null;
  const currentEval = currentAnalysis?.eval_cp ?? null;
  const stage = reviewStageText(reviewing, busy, Boolean(report));
  const currentTheory = selected >= 0 ? theoryMap.get(selected + 1) : null;
  const theoryNotice = openingLayer?.available ? deviationNotice(openingLayer) : "";
  const currentMoveLabel = selected >= 0 && plies[selected]
    ? `Ход ${plies[selected].move_no}${selected % 2 ? "..." : "."} ${plies[selected].san}`
    : "Ход не выбран";

  function navigateTo(index) {
    setReviewing(false);
    setPlaying(false);
    setPgnNotice("");
    setSelected(Math.max(-1, Math.min(plies.length - 1, index)));
  }

  // PGN собирается из уже загруженного архива: имена и результат лежат в
  // selectedGame, ходы и стартовая позиция - в уже разобранной партии.
  function reviewPgnText() {
    const result = selectedGame?.result;
    const headers = {
      Event: "SFEDUCASTLING",
      Date: pgnDate(selectedGame?.playedAt),
      White: selectedGame?.white,
      Black: selectedGame?.black,
      Result: result,
    };
    // Партия из задачи или нестандартной позиции без FEN не восстановится.
    if (parsed && !startsFromStandardPosition(parsed.startFen)) {
      headers.SetUp = "1";
      headers.FEN = parsed.startFen;
    }
    return buildPgn({ headers, sanMoves: parsed?.sanMoves || [], result });
  }

  async function copyReviewPgn() {
    const copied = await copyText(reviewPgnText());
    setPgnNotice(copied ? "PGN скопирован" : "Не удалось скопировать PGN");
  }

  function saveReviewPgn() {
    downloadPgn(`game-${selectedGame?.id || "review"}.pgn`, reviewPgnText());
    setPgnNotice("Файл PGN сохранён");
  }

  async function explainSelectedMove() {
    if (selected < 0 || !parsed?.moves?.[selected]) return;
    setReviewTab("coach");
    if (explainedPlies.has(selected) || explainingKey === selected) return;
    const ply = plies[selected];
    const selectedAtRequest = selected;
    const moveLabel = currentMoveLabel;
    const token = layerTokenRef.current;
    setExplainingKey(selectedAtRequest);
    try {
      const data = await fetchExplainMove(ply.fen, parsed.moves[selected]);
      if (token !== layerTokenRef.current) return;
      const ok = Boolean(data?.ok && data.explanation);
      coachIdRef.current += 1;
      const id = `explain-${coachIdRef.current}`;
      const text = ok ? data.explanation : (data?.error || "Тренер не смог объяснить этот ход.");
      // Подпись хода хранится в самом сообщении: пока шёл запрос,
      // пользователь мог перейти к другому ходу.
      if (ok) setExplainedPlies((prev) => new Set(prev).add(selectedAtRequest));
      setCoachMessages((list) => [...list, { id, kind: "explain", moveLabel, text }]);
    } catch {
      if (token !== layerTokenRef.current) return;
      coachIdRef.current += 1;
      const id = `explain-${coachIdRef.current}`;
      setCoachMessages((list) => [...list, {
        id,
        kind: "explain",
        moveLabel,
        text: "Не удалось получить объяснение: сервер недоступен.",
      }]);
    } finally {
      if (token === layerTokenRef.current) {
        setExplainingKey((current) => (current === selectedAtRequest ? null : current));
      }
    }
  }

  function startPractice() {
    if (!plies[selected]) return;
    setBestMove(null);
    setHintShown(false);
    setPracticeMessage("");
    setPractice(true);
  }

  function tryPracticeMove(from, to) {
    if (!practice || practiceLoading || !plies[selected]) return false;
    const ply = plies[selected];
    let uci;
    try {
      const game = new Chess(ply.fen);
      const piece = game.get(from);
      if (!piece || piece.color !== ply.turn) return false;
      const isPromotion = piece.type === "p" && (to[1] === "1" || to[1] === "8");
      const move = game.move({ from, to, ...(isPromotion ? { promotion } : {}) });
      if (!move) return false;
      uci = move.from + move.to + (move.promotion || "");
    } catch { return false; }
    const requestId = ++practiceRequestRef.current;
    setPracticeLoading(true);
    setPracticeMessage("");
    const saved = selectedGame?.playerColor === ply.turn
      ? savedMistakes.find((item) => item.ply === ply.ply)
      : null;
    const request = saved
      ? submitGameMistakeAttempt(saved.id, { uci, hint_used: hintShown })
      : evaluateMistakeMove(ply.fen, uci);
    request.then((result) => {
      if (requestId !== practiceRequestRef.current) return;
      playMoveSound();
      setBestMove(result);
      const assessment = `${result.classification} · ${result.score}%`;
      setPracticeMessage(`${result.successful_move ? (hintShown ? "Ход найден с подсказкой." : "Сильный ход!") : "Попробуйте другой вариант."} ${assessment}. Потеря: ${(result.loss_vs_best / 100).toFixed(2)} пешки.`);
      if (saved) {
        setSavedMistakes((items) => items.map((item) => item.id === saved.id ? { ...item, status: result.status } : item));
        window.dispatchEvent(new Event("sfedu-progress-updated"));
      }
    }).catch((error) => {
      if (requestId === practiceRequestRef.current) setPracticeMessage(error?.response?.data?.detail || "Не удалось оценить ход Stockfish.");
    }).finally(() => { if (requestId === practiceRequestRef.current) setPracticeLoading(false); });
    return false;
  }

  if (!detail) return <Navigate to={historyUrl} replace />;

  const boardWidth = Math.min(620, Math.max(250, window.innerWidth - 210));
  const currentMove = selected >= 0 ? parsed?.moves[selected] : null;
  const lastMove = !practice && currentMove
    ? { from: currentMove.slice(0, 2), to: currentMove.slice(2, 4) }
    : null;
  const currentGradeKey = selected >= 0 ? gradeKeyFor(plies[selected]) : null;
  // Метка только для оценённых ходов: «Без оценки Stockfish» на доску
  // не выносим, чтобы не шуметь поверх позиции. В режиме переигровки
  // доска показывает позицию ДО хода - там метке не место.
  const badgeKey = report && !practice && currentGradeKey && currentGradeKey !== "unscored"
    ? currentGradeKey
    : null;
  const badgeLabel = badgeKey
    ? GRADES[badgeKey]?.[1] || (plies[selected]?.analysis?.decided ? "Позиция решена" : "")
    : "";

  return <main className="review-page review-page--detail">
    <header className="review-heading"><Link className="review-back" to={suffix ? `/mistakes${suffix}` : historyUrl}>
      {suffix ? "К списку ошибок" : "К истории партий"}
    </Link>
      <span className="review-kicker">РАЗБОР ПАРТИИ</span><h1>{selectedGame ? resultLabel(selectedGame) : "Загружаем партию"}</h1>
      {selectedGame && <p className="review-meta">
        <span className="review-meta-elo">{selectedGame.engine === "pvp"
          ? `${selectedGame.white || "Белые"} — ${selectedGame.black || "Чёрные"}`
          : selectedGame.engine === "import" ? "Импорт" : `Maia ${selectedGame.elo ?? "—"}`}</span>
        <span className="review-meta-divider" aria-hidden="true" />
        <time className="review-meta-date" dateTime={gameTimestamp(selectedGame.playedAt)?.toISOString()}
          title={gameTimestamp(selectedGame.playedAt)?.toLocaleString("ru-RU")}>{formatGameDate(selectedGame.playedAt)}</time>
      </p>}</header>
    {error && <p className="review-error" role="alert">{error}</p>}
    {!parsed && !error && <p className="review-loading" role="status">Загружаем ходы партии…</p>}
    {parsed && <section className="review-report">
      <div className="review-stage" role="status"><strong>{stage}</strong><span>{selected + 1} / {plies.length} ходов</span>
        <div className="review-stage-track"><span style={{ width: `${Math.round(((selected + 1) / Math.max(1, plies.length)) * 100)}%` }} /></div></div>
      {serverPending && <p className="review-saved-pending" role="status">Сохраняем оценки и ошибки партии на сервере…</p>}
      {savedGameId && savedMistakes.length > 0 && <p className="review-saved-ready">Сохранено в «Мои ошибки»: {savedMistakes.length} позиций. <Link to={`/mistakes${suffix}`}>К списку ошибок</Link></p>}
      {report && <><div className="review-summary">
        {[["w", "white", "Белые"], ["b", "black", "Чёрные"]].map(([color, key, fallback]) =>
          <button type="button" key={key} className={`review-player ${side === color ? "is-selected" : ""}`} onClick={() => setSide(color)}>
            <span>{["?", "", null].includes(parsed.headers[color === "w" ? "White" : "Black"]) ? fallback : parsed.headers[color === "w" ? "White" : "Black"]}</span>
            <strong>{report[key].accuracy == null ? "—" : `${report[key].accuracy}%`}</strong>
          </button>)}</div>
        <div className="review-grade-summary">{Object.entries(GRADES).map(([key, [symbol, label]]) =>
          <span
            key={key}
            className={`review-grade review-grade--${key}`}
            title={key === "brilliant"
              ? "Лучший или отличный ход с принятой жертвой не меньше качества"
              : undefined}
          >{symbol} {label}: {report[side === "w" ? "white" : "black"].counts[key] || 0}</span>)}</div>
        <div className="review-chart-panel">
          <div className="review-chart-head">
            <h2>Оценка партии</h2>
            <p className="review-chart-current">{evalLabel(currentEval)}</p>
          </div>
          <EvalChart plies={analysisPlies} selected={selected} onSelect={navigateTo} />
        </div></>}
      <div className="review-workspace"><div className="review-board-column"><div className="review-board-with-eval">
        <div className="review-eval-bar" role="img" aria-label={evalLabel(currentEval)} title={evalLabel(currentEval)}>
          <span className="review-eval-black" style={{ height: `${currentEval == null ? 50 : Math.max(5, Math.min(95, 50 - Math.tanh(currentEval / 450) * 45))}%` }} />
          <strong>{currentAnalysis?.mate != null ? formatEval(currentAnalysis) : currentEval == null ? "—" : `${currentEval > 0 ? "+" : ""}${(currentEval / 100).toFixed(1)}`}</strong>
        </div><div className="review-board">
        <MiniBoard fen={practice && selected >= 0 ? plies[selected].fen : current}
          width={boardWidth}
          orientation={side === "w" ? "white" : "black"} arePiecesDraggable={practice}
          lastMove={lastMove}
          animationDuration={REVIEW_BOARD_ANIMATION_MS}
          arrows={(!practice || hintShown) && selected >= 0 && plies[selected]?.analysis?.best_move
            ? [{ from: plies[selected].analysis.best_move.slice(0, 2), to: plies[selected].analysis.best_move.slice(2, 4) }]
            : []}
          onPieceDrop={tryPracticeMove}>
          {badgeKey && <MoveGradeBadge
            key={selected}
            gradeKey={badgeKey}
            symbol={GRADES[badgeKey]?.[0] || "…"}
            label={badgeLabel}
            square={currentMove?.slice(2, 4)}
            boardWidth={boardWidth}
            flipped={side === "b"} />}
        </MiniBoard></div></div>
        <OpeningChip layer={openingLayer} totalPlies={plies.length} onOpen={() => setReviewTab("opening")} />
        {selected >= 0 && ["inaccuracy", "mistake", "blunder"].includes(plies[selected]?.classification) &&
          <div className="review-practice">
            <button type="button" onClick={startPractice} disabled={practiceLoading}>
              {practiceLoading ? "Оцениваем ход…" : "Переиграть ошибку"}
            </button>
            {savedMistakes.filter((item) => item.ply === selected + 1).map((item) =>
              selectedGame?.playerColor === plies[selected]?.turn && <span key={item.id}>
                Сохранено в работу над ошибками · <Link to={`/mistakes/${item.id}${suffix}`}>Разобрать позицию</Link>
              </span>
            )}
            {practice && <label>Превращение пешки <select value={promotion} disabled={practiceLoading} onChange={(e) => setPromotion(e.target.value)}>
              <option value="q">Ферзь</option><option value="r">Ладья</option><option value="b">Слон</option><option value="n">Конь</option>
            </select></label>}
            {practice && <p>Сделайте ход на доске. Ответ Stockfish появится после попытки.</p>}
            {bestMove && !hintShown && <button type="button" onClick={() => setHintShown(true)}>Показать лучший ход</button>}
            {bestMove && hintShown && <p>Лучший ход: {bestMove.best_move_san} (дальнейшие попытки считаются с подсказкой)</p>}
            {practiceMessage && <p role="status">{practiceMessage}</p>}
          </div>}</div>
          <div className="review-moves-panel">
          <h2>{reviewTab === "opening" ? "Дебют" : reviewTab === "coach" ? "Тренер" : "Ходы партии"}</h2>
          <ReviewTabs active={reviewTab} onChange={setReviewTab} coachCount={coachMessages.length} />
          <div className="review-tab-panels">
          <div className="review-tab-panel" role="tabpanel"
            id={tabPanelId("moves")} aria-labelledby={tabButtonId("moves")}
            hidden={reviewTab !== "moves"}>
          <div className="review-moves">{plies.map((ply, index) => {
            const gradeKey = gradeKeyFor(ply);
            const gradeLabel = GRADES[gradeKey]?.[1]
              || (ply.analysis?.decided ? "Позиция решена" : "Без оценки Stockfish");
            const engineEval = ply.analysis?.eval_cp;
            const evalText = engineEval == null
              ? null
              : ply.analysis?.mate != null
                ? `M${ply.analysis.mate > 0 ? "+" : ""}${ply.analysis.mate}`
                : `${engineEval > 0 ? "+" : ""}${(engineEval / 100).toFixed(1)}`;
            const theoryEntry = theoryMap.get(index + 1);
            const theoryTag = moveTheoryTag(theoryEntry);
            const theoryClass = theoryEntry?.is_deviation
              ? " review-move--deviation"
              : theoryEntry?.in_book ? " review-move--theory" : "";
            const theoryA11y = theoryTag
              ? theoryTag.kind === "theory"
                ? ", ход теории"
                : theoryTag.kind === "deviation"
                  ? ", отклонение от теории"
                  : ", ход вне книги дебютов"
              : "";
            return <button type="button" key={index} onClick={() => navigateTo(index)}
              className={`review-move ${index === selected ? "is-selected" : ""}${theoryClass}`}
              title={`${gradeLabel}: ${evalText ?? "нет оценки"}`}
              aria-label={`${ply.move_no} ${ply.san}, ${gradeLabel}, оценка ${evalText ?? "нет"}${theoryA11y}`}>
              <span className="review-move-copy">
                <span>{ply.move_no}{ply.turn === "b" ? "..." : "."} {ply.san}</span>
                <small className="review-move-eval" title="Оценка Stockfish после хода">
                  {evalText == null ? (report ? "Stockfish: —" : "") : `Stockfish ${evalText}`}
                </small>
                {theoryTag && <span className={`review-theory-tag review-theory-tag--${theoryTag.kind === "theory" ? "book" : theoryTag.kind}`}>
                  {theoryTag.kind === "theory" ? "≡ Теория" : theoryTag.label}
                </span>}
              </span>
              <span className={`review-move-grade review-grade--${gradeKey}`}>{GRADES[gradeKey]?.[0] || "…"} {gradeLabel}</span>
            </button>;
          })}</div>
          <TheoryHint entry={currentTheory} deviation={openingLayer?.available ? openingLayer.deviation : null}
            notice={theoryNotice}
            onExplain={explainSelectedMove} explaining={explaining}
            explained={selected >= 0 && explainedPlies.has(selected)} />
          </div>
          <div className="review-tab-panel" role="tabpanel"
            id={tabPanelId("opening")} aria-labelledby={tabButtonId("opening")}
            hidden={reviewTab !== "opening"}>
            <OpeningTab layer={openingLayer} loading={openingLoading} totalPlies={plies.length} />
          </div>
          <div className="review-tab-panel" role="tabpanel"
            id={tabPanelId("coach")} aria-labelledby={tabButtonId("coach")}
            hidden={reviewTab !== "coach"}>
            <CoachLog messages={coachMessages} currentLabel={currentMoveLabel}
              active={reviewTab === "coach"}
              onExplain={explainSelectedMove} explaining={explaining}
              explained={selected >= 0 && explainedPlies.has(selected)}
              canExplain={selected >= 0 && Boolean(parsed?.moves?.[selected])} />
          </div>
          </div>
          <div className="review-navigation"><button type="button" onClick={() => navigateTo(-1)}>Начало</button>
            <button type="button" disabled={selected < 0} onClick={() => navigateTo(selected - 1)}>Назад</button>
            <button type="button" onClick={() => { setReviewing(false); if (selected >= plies.length - 1) setSelected(-1); setPlaying((value) => !value); }}>
              {playing ? "Пауза" : "Воспроизвести"}</button>
            <button type="button" disabled={selected >= plies.length - 1} onClick={() => navigateTo(selected + 1)}>Далее</button>
            <span>{selected < 0 ? "Начало партии" : `${selected + 1} / ${plies.length}`}</span></div>
          {/* Экспорт PGN: оформление берём у соседней панели действий,
              чтобы не заводить новые стили. */}
          <div className="review-practice">
            <button type="button" onClick={() => void copyReviewPgn()}>Копировать PGN</button>
            <button type="button" onClick={saveReviewPgn}>Скачать .pgn</button>
            {pgnNotice && <p role="status">{pgnNotice}</p>}
          </div>
        </div></div>
    </section>}
  </main>;
}
