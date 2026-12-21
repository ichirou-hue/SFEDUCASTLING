import { useEffect, useMemo, useRef, useState } from "react";
import { Chess } from "chess.js";
import { Link, useParams } from "react-router-dom";
import { fetchLocalGameHistoryPage, fetchStockfishAnalysis, getAccessToken, getStoredUser, reviewGame } from "../api.js";
import copyText from "../clipboard.js";
import { getLocalBotGames } from "../localBotGames.js";
import { playMoveSound } from "../moveSound.js";
import { buildPgn } from "../pgn.js";
import { formatEval, gradeKeyFor, reviewStageText } from "../reviewEval.js";
import MiniBoard from "./MiniBoard.jsx";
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

// Шаг автопрокрутки во время разбора: заметно быстрее обычного повтора,
// чтобы партия успевала пройтись по доске, пока Stockfish считает.
const REVIEW_STEP_MS = 320;

function fromServerGame(saved) {
  const chess = new Chess();
  try { saved.moves.forEach((move) => chess.move(move)); } catch { return null; }
  if (chess.history().length < 2) return null;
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

function moveSignature(game) {
  try { return parsePgn(game.pgn).moves.join(" "); } catch { return null; }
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

export default function GameReviewPage() {
  const { gameId } = useParams();
  const detail = Boolean(gameId);
  const storedUserId = getStoredUser()?.id;
  const userId = storedUserId == null ? null : Number(storedUserId);
  const [games, setGames] = useState(() => getLocalBotGames(userId));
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

  // Пагинация архива на сервере: страница по 20 партий, фильтр по типу.
  const HISTORY_PAGE_SIZE = 20;
  const [historyKind, setHistoryKind] = useState("all");
  const [historyCursor, setHistoryCursor] = useState(null);
  const [historyLoading, setHistoryLoading] = useState(false);

  // Сливает страницу сервера с локальными партиями в браузере,
  // убирая дубликаты по сигнатуре ходов.
  function mergeServerGames(serverGames) {
    const localGames = getLocalBotGames(userId).filter((game) => {
      if (historyKind === "bot") return game.engine !== "pvp";
      if (historyKind === "pvp") return game.engine === "pvp";
      return true;
    });
    const merged = [...localGames];
    const signatures = new Set(localGames.map(moveSignature).filter(Boolean));
    for (const game of serverGames) {
      const signature = moveSignature(game);
      if (!signatures.has(signature)) { merged.push(game); signatures.add(signature); }
    }
    merged.sort((a, b) => new Date(b.playedAt || 0) - new Date(a.playedAt || 0));
    setGames(merged);
  }

  // Первая страница архива: сбрасываем список и грузим заново.
  useEffect(() => {
    if (!getAccessToken()) return;
    let active = true;
    setHistoryCursor(null);
    setHistoryLoading(true);
    fetchLocalGameHistoryPage({ limit: HISTORY_PAGE_SIZE, kind: historyKind }).then((page) => {
      if (!active) return;
      const serverGames = (page?.items || []).map(fromServerGame).filter(Boolean);
      mergeServerGames(serverGames);
      setHistoryCursor(page?.next_cursor || null);
      if (gameId) setSelectedGame((current) => current || serverGames.find((game) => game.id === gameId) || null);
    }).catch(() => {
      if (active && gameId && !selectedGame) setError("Не удалось загрузить партию из архива.");
    }).finally(() => { if (active) setHistoryLoading(false); });
    return () => { active = false; };
  }, [gameId, userId, historyKind]);

  // «Показать ещё»: догружает следующую страницу серверного архива.
  async function loadMoreHistory() {
    if (!historyCursor || historyLoading) return;
    setHistoryLoading(true);
    try {
      const page = await fetchLocalGameHistoryPage({
        limit: HISTORY_PAGE_SIZE, cursor: historyCursor, kind: historyKind,
      });
      const serverGames = (page?.items || []).map(fromServerGame).filter(Boolean);
      if (serverGames.length) mergeServerGames(serverGames);
      setHistoryCursor(page?.next_cursor || null);
    } catch { /* при сбое сети просто оставляем уже загруженное */ }
    finally { setHistoryLoading(false); }
  }

  useEffect(() => {
    if (!detail || !selectedGame) return;
    let active = true;
    let game;
    try { game = parsePgn(selectedGame.pgn); }
    catch (cause) { setError(cause.message || "Не удалось прочитать партию."); return; }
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

  // Автопрокрутка на время разбора: доходим до последнего хода и просто
  // останавливаемся - запрос может всё ещё выполняться.
  useEffect(() => {
    if (!reviewing || !parsed) return undefined;
    const last = parsed.moves.length - 1;
    if (selected >= last) return undefined;
    const timer = setTimeout(() => setSelected((current) => Math.min(last, current + 1)), REVIEW_STEP_MS);
    return () => clearTimeout(timer);
  }, [reviewing, parsed, selected]);

  useEffect(() => {
    if (!playing || reviewing || !parsed) return;
    if (selected >= parsed.moves.length - 1) { setPlaying(false); return; }
    const timer = setTimeout(() => setSelected((current) => current + 1), 420);
    return () => clearTimeout(timer);
  }, [playing, reviewing, parsed, selected]);

  useEffect(() => { setPractice(false); setBestMove(null); setPracticeMessage(""); }, [selected]);

  const plies = useMemo(() => parsed?.moves.map((move, index) => ({
    ply: index + 1,
    move_no: Math.floor(index / 2) + 1,
    san: parsed.sanMoves[index],
    fen: parsed.positions[index],
    analysis: (index % 2 === 0 ? report?.white : report?.black)?.plies[index],
    classification: (index % 2 === 0 ? report?.white : report?.black)?.plies[index]?.classification,
  })) || [], [parsed, report]);
  const current = parsed?.positions[selected + 1] || new Chess().fen();
  const analysisPlies = report?.white?.plies || [];
  const currentAnalysis = selected >= 0 ? analysisPlies[selected] : null;
  const currentEval = currentAnalysis?.eval_cp ?? null;
  const stage = reviewStageText(reviewing, busy, Boolean(report));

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

  async function startPractice() {
    const ply = plies[selected];
    if (!ply) return;
    setPracticeLoading(true);
    setPracticeMessage("");
    try {
      const result = await fetchStockfishAnalysis(ply.fen);
      if (!result.best_move) throw new Error(result.error || "Движок не нашёл ход.");
      setBestMove(result);
      setPractice(true);
    } catch (cause) { setPracticeMessage(cause.message || "Не удалось подготовить позицию."); }
    finally { setPracticeLoading(false); }
  }

  function tryPracticeMove(from, to) {
    if (!practice || !bestMove) return false;
    try {
      const game = new Chess(plies[selected].fen);
      if (!game.move({ from, to, promotion: "q" })) return false;
    } catch {
      return false;
    }
    playMoveSound();
    setPracticeMessage(`${from}${to}` === bestMove.best_move.slice(0, 4)
      ? `Верно! Лучший ход: ${bestMove.san}` : "Попробуйте другой ход.");
    return false;
  }

  if (!detail) return <main className="review-page review-page--archive">
    <header className="review-heading">
      <h1>История партий</h1><p>Откройте партию, чтобы просмотреть ходы и оценки.</p></header>
    <div className="review-archive-filters" role="group" aria-label="Фильтр партий">
      {[["all", "Все"], ["bot", "С ботом"], ["pvp", "PvP"]].map(([value, label]) =>
        <button type="button" key={value} onClick={() => setHistoryKind(value)}
          className={`review-filter${historyKind === value ? " is-selected" : ""}`}
          aria-pressed={historyKind === value}>{label}</button>)}
    </div>
    <section className="review-archive">
      {games.length ? games.map((game) => <Link key={game.id} className="review-game-row"
        to={`/review/game/${encodeURIComponent(game.id)}`} target="_blank" rel="noopener noreferrer">
        <div className="review-game-info"><strong>{resultLabel(game)}</strong>
          <span>{game.engine === "pvp" ? `PvP · ${game.opponent || "соперник"}` : `Maia ${game.elo ?? "—"}`} · {game.playerColor === "b" ? "игра чёрными" : "игра белыми"}</span>
          <span>{formatGameDate(game.playedAt)}</span>
          <span className="review-game-open">Открыть разбор ↗</span></div>
        <div className="review-game-board" aria-label="Финальная позиция партии">
          <MiniBoard fen={finalPosition(game)} width={Math.min(180, Math.max(130, window.innerWidth - 225))} />
        </div>
      </Link>) : <p className="review-empty">Завершённых партий пока нет. Сыграйте партию на странице «Игра» или «PvP».</p>}
      {historyCursor && <div className="review-archive-more">
        <button type="button" onClick={() => void loadMoreHistory()} disabled={historyLoading}>
          {historyLoading ? "Загружаем…" : "Показать ещё"}
        </button>
      </div>}
    </section>
  </main>;

  return <main className="review-page review-page--detail">
    <header className="review-heading"><Link className="review-back" to="/review">Все партии</Link>
      <span className="review-kicker">РАЗБОР ПАРТИИ</span><h1>{selectedGame ? resultLabel(selectedGame) : "Загружаем партию"}</h1>
      {selectedGame && <p className="review-meta">
        <span className="review-meta-elo">{selectedGame.engine === "pvp"
          ? `${selectedGame.white || "Белые"} — ${selectedGame.black || "Чёрные"}`
          : `Maia ${selectedGame.elo ?? "—"}`}</span>
        <span className="review-meta-divider" aria-hidden="true" />
        <time className="review-meta-date" dateTime={gameTimestamp(selectedGame.playedAt)?.toISOString()}
          title={gameTimestamp(selectedGame.playedAt)?.toLocaleString("ru-RU")}>{formatGameDate(selectedGame.playedAt)}</time>
      </p>}</header>
    {error && <p className="review-error" role="alert">{error}</p>}
    {!parsed && !error && <p className="review-loading" role="status">Загружаем ходы партии…</p>}
    {parsed && <section className="review-report">
      <div className="review-stage" role="status"><strong>{stage}</strong><span>{selected + 1} / {plies.length} ходов</span>
        <div className="review-stage-track"><span style={{ width: `${Math.round(((selected + 1) / Math.max(1, plies.length)) * 100)}%` }} /></div></div>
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
          width={Math.min(620, Math.max(250, window.innerWidth - 210))}
          orientation={side === "w" ? "white" : "black"} arePiecesDraggable={practice}
          arrows={selected >= 0 && plies[selected]?.analysis?.best_move
            ? [{ from: plies[selected].analysis.best_move.slice(0, 2), to: plies[selected].analysis.best_move.slice(2, 4) }]
            : []}
          onPieceDrop={tryPracticeMove} /></div></div>
        {selected >= 0 && ["inaccuracy", "mistake", "blunder"].includes(plies[selected]?.classification) &&
          <div className="review-practice"><button type="button" onClick={startPractice} disabled={practiceLoading}>
            {practiceLoading ? "Ищем лучший ход…" : "Переиграть ошибку"}</button>
            {practice && <button type="button" onClick={() => setPracticeMessage(`Лучший ход: ${bestMove.san}`)}>Показать ответ</button>}
            {practice && <p>Сделайте лучший ход на доске.</p>}{practiceMessage && <p role="status">{practiceMessage}</p>}
          </div>}</div>
          <div className="review-moves-panel"><h2>Ходы партии</h2>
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
            return <button type="button" key={index} onClick={() => navigateTo(index)}
              className={`review-move ${index === selected ? "is-selected" : ""}`}
              title={`${gradeLabel}: ${evalText ?? "нет оценки"}`}
              aria-label={`${ply.move_no} ${ply.san}, ${gradeLabel}, оценка ${evalText ?? "нет"}`}>
              <span className="review-move-copy">
                <span>{ply.move_no}{index % 2 ? "..." : "."} {ply.san}</span>
                <small className="review-move-eval" title="Оценка Stockfish после хода">
                  {evalText == null ? (report ? "Stockfish: —" : "") : `Stockfish ${evalText}`}
                </small>
              </span>
              <span className={`review-move-grade review-grade--${gradeKey}`}>{GRADES[gradeKey]?.[0] || "…"} {gradeLabel}</span>
            </button>;
          })}</div>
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
