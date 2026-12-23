import { useEffect, useId, useMemo, useRef, useState } from "react";
import { Chess } from "chess.js";
import { Chessboard } from "react-chessboard";
import {
  formatClock,
  opponentRole,
  penaltyRoundRows,
  seriesTrack,
} from "../duelRoute.js";

const PIECE_IMAGES = {
  wK: "/pieces/white_king.svg", wQ: "/pieces/white_queen.svg", wR: "/pieces/white_rook.svg",
  wB: "/pieces/white_bishop.svg", wN: "/pieces/white_knight.svg", wP: "/pieces/white_pawn.svg",
  bK: "/pieces/black_king.svg", bQ: "/pieces/black_queen.svg", bR: "/pieces/black_rook.svg",
  bB: "/pieces/black_bishop.svg", bN: "/pieces/black_knight.svg", bP: "/pieces/black_pawn.svg",
};
const CUSTOM_PIECES = Object.fromEntries(Object.entries(PIECE_IMAGES).map(([code, src]) => [
  code,
  () => <img src={src} draggable={false} style={{ width: "100%", height: "100%" }} />,
]));
const BOARD_EDGE_STYLE = {
  borderRadius: "15px",
  backgroundImage: "linear-gradient(0deg, rgba(74, 178, 45, 0.43) 0%, rgba(74, 178, 45, 0.43) 100%), url(/textures/green-marble.png)",
  backgroundPosition: "center",
  backgroundSize: "cover",
  backgroundRepeat: "no-repeat",
  backgroundColor: "lightgray",
};
const DARK_SQUARE_STYLE = {
  boxShadow: "inset 1px 0 0 rgba(226, 213, 124, 0.5), inset 0 1px 0 rgba(226, 213, 124, 0.5)",
  backgroundColor: "rgba(223, 239, 252, 0.20)",
};
const LIGHT_SQUARE_STYLE = {
  boxShadow: "inset 1px 0 0 rgba(226, 213, 124, 0.5), inset 0 1px 0 rgba(226, 213, 124, 0.5)",
  backgroundImage: "url(/textures/white-marble.png)",
  backgroundPosition: "50%",
  backgroundSize: "cover",
  backgroundRepeat: "no-repeat",
  backgroundColor: "rgba(255, 255, 255, 0.75)",
};
const PROMOTION_OPTIONS = [
  ["q", "Ферзь"],
  ["r", "Ладья"],
  ["b", "Слон"],
  ["n", "Конь"],
];

export default function PuzzleDuelGame({
  room,
  user,
  socketConnected,
  snapshotAt,
  movePending,
  onMove,
  onResign,
}) {
  const boardId = useId();
  const myRole = room.you_role;
  const oppRole = opponentRole(myRole);
  const opponent = room.players[oppRole];
  const isSeries = room.format === "series";
  const puzzle = room.puzzle;
  const round = room.round;
  const series = room.series;
  const running = isSeries ? Boolean(series?.timer_running) : Boolean(round?.attempt_running);
  const timerBase = isSeries ? (series?.remaining ?? 0) : (round?.attempt_remaining ?? 0);
  const myTurn = isSeries ? Boolean(puzzle) : round?.active_role === myRole;
  const [, setTick] = useState(0);

  useEffect(() => {
    if (!running) return undefined;
    const timer = window.setInterval(() => setTick((value) => value + 1), 250);
    return () => window.clearInterval(timer);
  }, [running]);

  const elapsed = running ? Math.max(0, (performance.now() - snapshotAt) / 1000) : 0;
  const secondsLeft = Math.max(0, timerBase - elapsed);

  const hostRef = useRef(null);
  const [boardWidth, setBoardWidth] = useState(320);
  useEffect(() => {
    const host = hostRef.current;
    if (!host) return undefined;
    const update = () => {
      if (host.clientWidth <= 0) return;
      let width = Math.min(560, Math.floor(host.clientWidth));
      const page = host.closest(".pvp-page");
      if (page && !window.matchMedia("(max-width: 760px)").matches) {
        const pageRect = page.getBoundingClientRect();
        const hostRect = host.getBoundingClientRect();
        const hostOffset = hostRect.top - pageRect.top + page.scrollTop;
        const reserve = isSeries ? 240 : 230;
        const availableHeight = page.clientHeight - hostOffset - reserve;
        width = Math.min(width, Math.floor(availableHeight));
      }
      setBoardWidth(Math.max(200, width));
    };
    update();
    const page = host.closest(".pvp-page");
    if (typeof ResizeObserver === "undefined") {
      window.addEventListener("resize", update);
      return () => window.removeEventListener("resize", update);
    }
    const observer = new ResizeObserver(update);
    observer.observe(host);
    if (page) observer.observe(page);
    window.addEventListener("resize", update);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", update);
    };
  }, [isSeries]);

  const position = puzzle?.fen;
  const chess = useMemo(() => {
    if (!position) return null;
    try {
      return new Chess(position);
    } catch {
      return null;
    }
  }, [position]);

  const [selected, setSelected] = useState(null);
  const [pendingPromotion, setPendingPromotion] = useState(null);
  const promotionRef = useRef(null);

  useEffect(() => {
    setSelected(null);
    setPendingPromotion(null);
  }, [puzzle?.id, position]);

  useEffect(() => {
    if (!pendingPromotion) return;
    window.requestAnimationFrame(() => {
      promotionRef.current?.querySelector("button")?.focus();
    });
  }, [pendingPromotion]);

  const canPlay = Boolean(socketConnected && puzzle && chess && !movePending && room.phase === "playing");

  const highlights = useMemo(() => {
    const styles = {};
    if (!chess || !selected || !canPlay) return styles;
    styles[selected] = { backgroundColor: "rgba(232, 196, 134, 0.48)" };
    for (const move of chess.moves({ square: selected, verbose: true })) {
      styles[move.to] = {
        backgroundImage: "radial-gradient(circle, rgba(23, 57, 42, 0.72) 19%, transparent 21%)",
      };
    }
    return styles;
  }, [canPlay, chess, selected]);

  const attemptMove = (from, to) => {
    if (!canPlay || !chess || !puzzle) return false;
    if (chess.get(from)?.color !== chess.turn()) return false;
    const options = chess.moves({ square: from, verbose: true }).filter((move) => move.to === to);
    if (options.length === 0) return false;
    if (options.some((move) => move.promotion)) {
      setSelected(null);
      setPendingPromotion({ from, to });
      return true;
    }
    setSelected(null);
    onMove(puzzle.id, `${from}${to}`);
    return true;
  };

  const onPieceDrop = (from, to) => {
    attemptMove(from, to);
    return false;
  };

  const onSquareClick = (square) => {
    if (!canPlay || pendingPromotion) return;
    if (selected === square) {
      setSelected(null);
      return;
    }
    if (selected && attemptMove(selected, square)) return;
    const piece = chess?.get(square);
    setSelected(piece && chess && piece.color === chess.turn() ? square : null);
  };

  const closePromotion = () => {
    setPendingPromotion(null);
    window.requestAnimationFrame(() => hostRef.current?.focus());
  };

  const choosePromotion = (piece) => {
    if (!pendingPromotion || !puzzle) return;
    const { from, to } = pendingPromotion;
    setPendingPromotion(null);
    onMove(puzzle.id, `${from}${to}${piece}`);
    window.requestAnimationFrame(() => hostRef.current?.focus());
  };

  const playerCard = (role) => {
    const player = room.players[role];
    const isMe = role === myRole;
    const displayName = player.display_name || (isMe ? (user?.nickname || "Игрок") : "Соперник");
    return (
      <div className={`duel-player-card${isMe ? " is-me" : ""}${player.connected ? "" : " is-offline"}`}>
        <span className="duel-player-avatar" aria-hidden="true">♟</span>
        <span className="duel-player-copy">
          <small>{isMe ? "Вы" : "Соперник"}</small>
          <b title={displayName}>{displayName}</b>
          <span>{player.elo == null ? "Рейтинг не указан" : `${player.elo} ELO`}</span>
        </span>
        <strong className="duel-player-score" aria-label={`Очки: ${player.score}`}>
          <span className="duel-sr">Очки: </span>{player.score}
        </strong>
      </div>
    );
  };

  const roundRows = !isSeries && round ? penaltyRoundRows(round) : [];
  const orientation = chess?.turn() === "b" ? "black" : "white";
  const lockedTitle = isSeries && series?.finished ? "Серия пройдена" : "Ход соперника";
  const lockedText = isSeries && series?.finished
    ? "Вы решили все 10 задач. Ждём завершения серии."
    : "Позиция скрыта до вашего хода";

  return (
    <section className="duel-card duel-game" aria-label="Дуэль задач">
      <div className="duel-hud">
        {playerCard(myRole)}
        <div className={`duel-timer${running && secondsLeft <= 10 ? " is-low" : ""}`} role="timer" aria-label={`Осталось ${formatClock(secondsLeft)}`}>
          <strong>{formatClock(secondsLeft)}</strong>
          <small>{isSeries ? "время серии" : myTurn ? "ваш ход" : "ход соперника"}</small>
        </div>
        {playerCard(oppRole)}
      </div>

      {!isSeries && round && (
        <div className={`duel-turn-banner${myTurn ? " is-mine" : " is-theirs"}`} role="status" aria-live="polite">
          {myTurn ? "Ваш ход" : `Ход соперника: ${opponent.display_name || "соперник"}`}
        </div>
      )}

      <div
        className="duel-board-host"
        ref={hostRef}
        tabIndex={-1}
        onKeyDown={(event) => {
          if (event.key === "Escape" && pendingPromotion) {
            event.preventDefault();
            closePromotion();
          }
        }}
      >
        <div className="duel-board-column">
          {puzzle && (
            <div className="duel-puzzle-meta">
              {isSeries ? (
                <span>Задача <b>{(series?.puzzle_index ?? 0) + 1}</b> из {series?.length ?? 10}</span>
              ) : (
                <span>{round?.sudden_death ? `Sudden death · раунд ${round?.number}` : `Раунд ${round?.number} из ${round?.regular_rounds ?? 5}`}</span>
              )}
              <span>Сложность <b>{puzzle.rating}</b></span>
            </div>
          )}
          {puzzle && chess ? (
            <div className="duel-board-wrap" style={{ width: boardWidth, height: boardWidth }}>
              <Chessboard
                id={boardId}
                position={puzzle.fen}
                boardWidth={boardWidth}
                boardOrientation={orientation}
                onPieceDrop={onPieceDrop}
                onSquareClick={onSquareClick}
                onPieceDragBegin={(_, square) => setSelected(square)}
                arePiecesDraggable={canPlay}
                isDraggablePiece={({ piece }) => canPlay && piece[0] === chess.turn()}
                customSquareStyles={highlights}
                animationDuration={movePending ? 0 : 140}
                autoPromoteToQueen
                showPromotionDialog={false}
                showBoardNotation
                customPieces={CUSTOM_PIECES}
                customBoardStyle={BOARD_EDGE_STYLE}
                customDarkSquareStyle={DARK_SQUARE_STYLE}
                customLightSquareStyle={LIGHT_SQUARE_STYLE}
                customNotationStyle={{
                  color: "#18382b",
                  fontFamily: "var(--font-ui)",
                  fontWeight: 700,
                  textShadow: "0 1px 2px rgba(255, 255, 255, 0.82)",
                }}
              />
              {pendingPromotion && (
                <div
                  className="duel-promotion"
                  role="group"
                  aria-label="Выберите фигуру для превращения"
                  ref={promotionRef}
                  onKeyDown={(event) => {
                    if (event.key === "Escape") {
                      event.preventDefault();
                      closePromotion();
                    }
                  }}
                >
                  <span>Превращение пешки</span>
                  <div>
                    {PROMOTION_OPTIONS.map(([piece, label]) => (
                      <button key={piece} type="button" className="duel-secondary" onClick={() => choosePromotion(piece)}>
                        {label}
                      </button>
                    ))}
                    <button type="button" className="duel-text-button" onClick={closePromotion}>Отмена</button>
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="duel-board-locked" style={{ width: boardWidth, height: boardWidth }} aria-label="Позиция соперника скрыта">
              <span aria-hidden="true">♟</span>
              <strong>{lockedTitle}</strong>
              <small>{lockedText}</small>
            </div>
          )}
        </div>
      </div>

      {isSeries && series && (
        <div className="duel-tracks" role="group" aria-label="Прогресс серии">
          {[myRole, oppRole].map((role) => {
            const player = room.players[role];
            const cells = seriesTrack(player, series.length || 10);
            return (
              <div className={`duel-track${role === myRole ? " is-me" : ""}`} key={role}>
                <span className="duel-track-label">
                  {role === myRole ? "Вы" : "Соперник"} <b>{player.score}</b>
                </span>
                <ol className="duel-track-cells">
                  {cells.map((value, index) => (
                    <li
                      key={index}
                      className={value === true ? "is-solved" : value === false ? "is-missed" : ""}
                      aria-label={`Задача ${index + 1}: ${value === true ? "решена" : value === false ? "промах" : "не решена"}`}
                    >
                      {value === true ? "✓" : value === false ? "✕" : index + 1}
                    </li>
                  ))}
                </ol>
              </div>
            );
          })}
        </div>
      )}

      {!isSeries && round && (
        <div className="duel-penalty" role="group" aria-label="Лента раундов">
          <div className="duel-penalty-head">
            <span>Пенальти</span>
            <span>{round.sudden_death ? `Sudden death · раунд ${round.number}` : `Раунд ${round.number} из ${round.regular_rounds}`}</span>
          </div>
          {[myRole, oppRole].map((role) => (
            <div className={`duel-penalty-row${role === myRole ? " is-me" : ""}`} key={role}>
              <span className="duel-penalty-name">{role === myRole ? "Вы" : "Соперник"}</span>
              <ol>
                {roundRows.map((row) => {
                  const value = row[role];
                  const state = value === true ? "is-solved" : value === false ? "is-missed" : "is-pending";
                  return (
                    <li
                      key={row.round}
                      className={`${state}${row.current ? " is-current" : ""}`}
                      aria-label={`Раунд ${row.round}${row.sudden_death ? " (sudden death)" : ""}: ${value === true ? "решено" : value === false ? "промах" : "ожидание"}`}
                    >
                      {value === true ? "✓" : value === false ? "✕" : "·"}
                    </li>
                  );
                })}
              </ol>
            </div>
          ))}
        </div>
      )}

      <div className="duel-game-actions">
        <button
          type="button"
          className="duel-danger"
          disabled={!socketConnected}
          onClick={() => {
            if (window.confirm("Сдаться в дуэли?")) onResign();
          }}
        >
          Сдаться
        </button>
        {!socketConnected && <span className="duel-offline">Связь с сервером потеряна</span>}
      </div>
    </section>
  );
}
