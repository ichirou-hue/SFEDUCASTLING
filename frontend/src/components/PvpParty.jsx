import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { QRCodeSVG } from "qrcode.react";
import { Chess } from "chess.js";
import { Chessboard } from "react-chessboard";
import { useLocation, useNavigate } from "react-router-dom";
import { cancelRoom, connectRoom, createRoom, getRoom } from "../pvpApi.js";
import { getAccessToken } from "../api.js";
import { buildPgn } from "../pgn.js";
import PvpResult from "./PvpResult.jsx";
import PvpLobby from "./PvpLobby.jsx";
import PvpRooms from "./PvpRooms.jsx";
import { materialBalance, replayPositions, squareHints } from "../pvpBoard.js";
import "./PvpPage.css";
import "./PvpPlay.css";

const MODES = [
  { id: "bullet", name: "Пуля", presets: [[1, 0], [1, 1], [2, 1]] },
  { id: "blitz", name: "Блиц", presets: [[3, 0], [3, 2], [5, 0], [5, 3]] },
  { id: "rapid", name: "Рапид", presets: [[10, 0], [10, 5], [15, 10]] },
  { id: "classical", name: "Классика", presets: [[30, 0], [30, 20], [60, 0]] },
];
const REASONS = { checkmate: "Мат", resignation: "Сдача", timeout: "Время вышло", stalemate: "Пат", insufficient_material: "Недостаточно материала", fifty_moves: "Правило 50 ходов", threefold_repetition: "Троекратное повторение", draw_agreement: "Ничья по соглашению" };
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

// Дата PGN в формате YYYY.MM.DD по местному времени.
function pgnDate() {
  const now = new Date();
  const month = String(now.getMonth() + 1).padStart(2, "0");
  const day = String(now.getDate()).padStart(2, "0");
  return `${now.getFullYear()}.${month}.${day}`;
}

const downloadPgn = (name, text) => {
  const url = URL.createObjectURL(new Blob([text], { type: "application/x-chess-pgn" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
};

function clockLabel(seconds) {
  const safe = Math.max(0, Math.ceil(seconds));
  return `${Math.floor(safe / 60)}:${String(safe % 60).padStart(2, "0")}`;
}

function boardAvailableSize(host) {
  const width = host ? host.clientWidth : 0;
  const height = host ? host.clientHeight : 0;
  if (width <= 0 || height <= 0) return null;
  return Math.max(1, Math.min(1100, width, height) - 2);
}

export default function PvpParty({ user, onRegister, active = true, onRoomCodeChange }) {
  const location = useLocation();
  const navigate = useNavigate();
  const activeRef = useRef(active);
  useEffect(() => {
    activeRef.current = active;
  }, [active]);
  const [selected, setSelected] = useState(null);
  const [view, setView] = useState(null);
  const [dismissedRoom, setDismissedRoom] = useState(null);
  const [room, setRoom] = useState(null);
  const [modeId, setModeId] = useState("blitz");
  const [presetIndex, setPresetIndex] = useState(1);
  const [side, setSide] = useState("white");
  const [code, setCode] = useState("");
  // Start below the desktop fold on short viewports, then let ResizeObserver
  // expand the board to the actual space after the mode switcher and lobby fit.
  const [boardWidth, setBoardWidth] = useState(() =>
    Math.min(540, Math.max(260, window.innerHeight - 320)),
  );
  const [pending, setPending] = useState(false);
  const [socketConnected, setSocketConnected] = useState(false);
  const [notice, setNotice] = useState("");
  useEffect(() => {
    if (!notice || !room || room.waiting_opponent) return undefined;
    const timeout = window.setTimeout(() => setNotice(""), 3200);
    return () => window.clearTimeout(timeout);
  }, [notice, room?.game_id, room?.waiting_opponent]);
  const [error, setError] = useState("");
  const [lobbyView, setLobbyView] = useState("play");
  const [movesPage, setMovesPage] = useState(0);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [showModes, setShowModes] = useState(false);
  useEffect(() => { setShowModes(false); }, [active, location.hash]);
  const [isMobile, setIsMobile] = useState(() => window.matchMedia("(max-width: 760px)").matches);
  const [, setTick] = useState(0);
  const socketRef = useRef(null);
  const boardHostRef = useRef(null);
  const inviteAttemptRef = useRef("");
  const connectedRoom = useRef("");
  const requestId = useRef(0);
  const snapshotAtRef = useRef(performance.now());
  const fenRef = useRef("start");
  const serverFenRef = useRef("start");
  const activeMode = MODES.find((mode) => mode.id === modeId) || MODES[1];
  const [minutes, increment] = activeMode.presets[presetIndex] || activeMode.presets[0];
  const inviteCode = location.hash.match(/^#pvp\/([A-Z0-9]{5})$/i)?.[1]?.toUpperCase() || "";

  const myColor = room && user
    ? room.white_player.user_id === user.id ? "white" : room.black_player.user_id === user.id ? "black" : null
    : null;

  const applySnapshot = useCallback((next) => {
    if (serverFenRef.current !== next.fen) {
      setSelected(null);
      setView(null);
    }
    fenRef.current = next.fen;
    serverFenRef.current = next.fen;
    snapshotAtRef.current = performance.now();
    setRoom(next);
  }, []);

  const resetToLobby = useCallback((message = "") => {
    requestId.current++;
    const previous = socketRef.current;
    socketRef.current = null;
    connectedRoom.current = "";
    previous?.close();
    setSocketConnected(false);
    fenRef.current = "start";
    serverFenRef.current = "start";
    setSelected(null);
    setView(null);
    setRoom(null);
    setCode("");
    setError("");
    setNotice(message);
    setLobbyView("play");
    setMovesPage(0);
    setHistoryOpen(false);
    onRoomCodeChange?.("");
    if (activeRef.current) navigate("/play?mode=human", { replace: true });
  }, [navigate, onRoomCodeChange]);

  const openRoom = useCallback(async (roomCode, message = "") => {
    const request = ++requestId.current;
    let snapshot;
    try {
      snapshot = await getRoom(roomCode);
    } catch (reason) {
      if (request === requestId.current) throw reason;
      return;
    }
    if (request !== requestId.current || snapshot.game_id !== roomCode) return;
    setView(null);
    setSelected(null);
    setMovesPage(0);
    setHistoryOpen(false);
    applySnapshot(snapshot);
    socketRef.current?.close();
    setSocketConnected(false);
    const socket = connectRoom(roomCode, (event) => {
      if (socketRef.current !== socket || (event.data && event.data.game_id !== roomCode)) return;
      if (event.type === "game_over") {
        setSelected(null);
        setView(null);
      }
      if (event.data) applySnapshot(event.data);
      if (event.type === "error") {
        fenRef.current = serverFenRef.current;
        setRoom((current) => current ? { ...current, fen: serverFenRef.current } : current);
        setError(event.message || "Ошибка игры");
      }
      if (event.type === "game_state" || event.type === "move_made" || event.type === "game_over") setError("");
      if (event.type === "draw_declined") setNotice(event.by === user?.id ? "" : "Соперник отклонил ничью.");
      if (["draw_offered", "game_over", "move_made", "rematch_offered"].includes(event.type)) setNotice("");
      if (event.type?.startsWith("takeback_")) {
        setError("");
        setNotice(event.type === "takeback_accept" ? "Ход отменён" :
          event.type === "takeback_decline" && event.by !== user?.id ? "Соперник отклонил отмену" : "");
      }
      if (event.type === "room_closed") resetToLobby("Комната закрыта создателем.");
      if (event.type === "rematch_declined") setNotice(event.by === user?.id ? "" : "Соперник отклонил реванш.");
      if (event.type === "rematch" && event.game_id && event.data?.game_over &&
          [event.data.white_player.user_id, event.data.black_player.user_id].includes(user?.id)) {
        void openRoom(event.game_id, "Теперь вы играете другим цветом").catch((reason) => setError(reason.message));
      }
    }, () => {
      if (socketRef.current === socket) setError("Соединение прервано.");
    });
    socketRef.current = socket;
    connectedRoom.current = roomCode;
    socket.addEventListener("open", () => {
      if (socketRef.current === socket) {
        setSocketConnected(true);
        setError("");
      }
    });
    socket.addEventListener("close", (event) => {
      if (socketRef.current === socket) {
        setSocketConnected(false);
        fenRef.current = serverFenRef.current;
        setRoom((current) => current ? { ...current, fen: serverFenRef.current } : current);
        if (event.code === 1000) setError("Соединение закрыто.");
        else {
          const reason = event.reason || (event.code === 4401
            ? "Сессия завершена. Войдите в аккаунт и подключитесь снова."
            : event.code === 4404
              ? "Комната не найдена на этом сервере. Создайте новую комнату."
              : "Не удалось удержать соединение. Попробуйте подключиться снова.");
          setError(reason);
        }
      }
    });
    setCode(roomCode);
    setError("");
    setNotice(message);
    const hash = `#pvp/${roomCode}`;
    onRoomCodeChange?.(hash);
    if (activeRef.current && window.location.hash !== hash && window.location.pathname === "/play") {
      navigate({ search: window.location.search, hash }, { replace: true });
    }
  }, [applySnapshot, navigate, onRoomCodeChange, resetToLobby, user?.id]);

  useEffect(() => {
    const host = boardHostRef.current;
    if (!host) return undefined;
    const updateBoardSize = () => {
      const size = boardAvailableSize(host);
      if (size != null) setBoardWidth(size);
    };
    updateBoardSize();
    if (typeof ResizeObserver === "undefined") {
      window.addEventListener("resize", updateBoardSize);
      return () => window.removeEventListener("resize", updateBoardSize);
    }
    const observer = new ResizeObserver(updateBoardSize);
    observer.observe(host);
    observer.observe(host.closest(".pvp-layout"));
    window.addEventListener("resize", updateBoardSize);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", updateBoardSize);
    };
  }, [active, location.hash]);

  useEffect(() => () => {
    requestId.current++;
    inviteAttemptRef.current = "";
    const socket = socketRef.current;
    socketRef.current = null;
    connectedRoom.current = "";
    socket?.close();
  }, []);

  useEffect(() => {
    const media = window.matchMedia("(max-width: 760px)");
    const update = () => setIsMobile(media.matches);
    update();
    media.addEventListener?.("change", update);
    return () => media.removeEventListener?.("change", update);
  }, []);

  useEffect(() => {
    if (!inviteCode) {
      inviteAttemptRef.current = "";
      return;
    }
    // A snapshot can render before React Router commits the new hash.
    // Only react to an actual invitation change, never to a room update.
    if (!active || user?.id == null || !getAccessToken()) return;
    const attemptKey = `${user.id}:${inviteCode}`;
    if (inviteAttemptRef.current === attemptKey) return;
    inviteAttemptRef.current = attemptKey;
    if (connectedRoom.current === inviteCode) return;
    setPending(true);
    openRoom(inviteCode).catch((reason) => setError(reason.message || "Комната не найдена"))
      .finally(() => setPending(false));
  }, [active, inviteCode, openRoom, user?.id]);

  useEffect(() => {
    if (!active || !room?.clock_running) return undefined;
    const timer = window.setInterval(() => setTick((value) => value + 1), 250);
    return () => window.clearInterval(timer);
  }, [active, room?.clock_running]);

  const create = async () => {
    if (!user) { onRegister?.(); return; }
    setPending(true); setError(""); setNotice("");
    try {
      const created = await createRoom({ color: side, timeControl: minutes * 60, increment });
      await openRoom(created.game_id, side === "random" ? `Жребий: вы играете ${created.color === "white" ? "белыми" : "чёрными"}.` : "");
    } catch (reason) { setError(reason.message || "Не удалось создать комнату"); }
    finally { setPending(false); }
  };

  const join = async (event) => {
    event?.preventDefault();
    if (!user) { onRegister?.(); return; }
    if (code.length !== 5) return;
    setPending(true); setError("");
    try { await openRoom(code); }
    catch (reason) { setError(reason.message || "Комната не найдена"); }
    finally { setPending(false); }
  };

  const cancel = async () => {
    if (!room) return;
    setPending(true);
    try { await cancelRoom(room.game_id); resetToLobby("Комната отменена."); }
    catch (reason) { setError(reason.message || "Не удалось отменить комнату"); }
    finally { setPending(false); }
  };

  const count = room?.moves.length || 0;
  const cursor = view ?? count;
  const reviewing = view !== null;
  const positions = useMemo(() => reviewing ? replayPositions(room.moves) : null, [reviewing, room?.moves]);
  const shownFen = positions?.[cursor]?.fen ?? room?.fen;
  const lastMove = positions ? positions[cursor]?.lastMove : room?.last_move;
  const balance = shownFen ? materialBalance(shownFen) : 0;
  const canPlay = Boolean(active && myColor && socketConnected && !room.game_over &&
    !room.waiting_opponent && room.turn === myColor && !reviewing);
  const highlights = useMemo(() => squareHints(shownFen, canPlay ? selected : null, lastMove),
    [shownFen, canPlay, selected, lastMove]);

  const seek = useCallback((index) => {
    setSelected(null);
    setView(index >= count ? null : Math.max(0, index));
    if (room?.game_over) setDismissedRoom(room.game_id);
  }, [count, room?.game_id, room?.game_over]);

  useEffect(() => {
    if (!active || !count) return;
    const keydown = event => {
      if (event.altKey || event.ctrlKey || event.metaKey || event.target.closest("input,textarea,select,[contenteditable]")) return;
      const targets = { ArrowLeft: cursor - 1, ArrowRight: cursor + 1, Home: 0, End: count };
      if (Object.hasOwn(targets, event.key)) {
        event.preventDefault();
        seek(targets[event.key]);
      }
    };
    window.addEventListener("keydown", keydown);
    return () => window.removeEventListener("keydown", keydown);
  }, [active, count, cursor, seek]);

  const onPieceDrop = (from, to) => {
    setSelected(null);
    if (!canPlay || !to || fenRef.current !== serverFenRef.current) return false;
    const chess = new Chess(fenRef.current);
    const piece = chess.get(from);
    if (piece?.color !== myColor[0]) return false;
    const promotion = piece?.type === "p" && (to.endsWith("8") || to.endsWith("1")) ? "q" : undefined;
    let move;
    try { move = chess.move({ from, to, promotion }); } catch { return false; }
    if (!move || socketRef.current?.readyState !== WebSocket.OPEN) return false;
    fenRef.current = chess.fen();
    setRoom((current) => current ? { ...current, fen: chess.fen() } : current);
    socketRef.current.send(JSON.stringify({ action: "move", move: `${move.from}${move.to}${move.promotion || ""}` }));
    return true;
  };

  const onSquareClick = square => {
    if (!canPlay) return;
    if (selected === square) return setSelected(null);
    if (selected && onPieceDrop(selected, square)) return;
    const chess = new Chess(room.fen);
    setSelected(chess.get(square)?.color === myColor[0] ? square : null);
  };

  const send = (action) => {
    if (socketRef.current?.readyState !== WebSocket.OPEN) {
      setError("Подключаемся к партии. Повторите действие через секунду.");
      return;
    }
    socketRef.current.send(JSON.stringify({ action, revision: room.revision }));
  };
  const copy = async (value, message) => {
    try { await navigator.clipboard.writeText(value); setNotice(message); }
    catch { setNotice(value); }
  };

  const movePairs = useMemo(() => {
    const moves = room?.moves || [];
    return Array.from({ length: Math.ceil(moves.length / 2) }, (_, index) => [index + 1, moves[index * 2], moves[index * 2 + 1]]);
  }, [room?.moves]);
  const MOVES_PAGE_SIZE = 4;
  const movePageCount = Math.max(1, Math.ceil(movePairs.length / MOVES_PAGE_SIZE));
  const currentMovesPage = Math.min(movesPage, movePageCount - 1);
  const visibleMovePairs = movePairs.slice(
    currentMovesPage * MOVES_PAGE_SIZE,
    (currentMovesPage + 1) * MOVES_PAGE_SIZE,
  );
  useEffect(() => {
    setMovesPage(Math.max(0, movePageCount - 1));
  }, [movePageCount]);
  const secondsFor = (color) => {
    if (!room) return 0;
    const seconds = color === "white" ? room.white_time : room.black_time;
    return room.clock_running && room.turn === color ? seconds - (performance.now() - snapshotAtRef.current) / 1000 : seconds;
  };
  const topColor = myColor === "black" ? "white" : "black";
  const bottomColor = myColor === "black" ? "black" : "white";
  const isHost = room?.host_id === user?.id;
  const drawFromOpponent = myColor && room?.draw_offered_by && room.draw_offered_by !== user?.id;
  const drawFromMe = room?.draw_offered_by === user?.id;
  // PGN завершённой комнаты: сервер отдаёт ходы в SAN, имена игроков и
  // результат, поэтому на клиенте ничего не восстанавливаем.
  const saveRoomPgn = () => {
    if (!room) return;
    const text = buildPgn({
      headers: {
        Event: "SFEDUCASTLING",
        Date: pgnDate(),
        White: room.white_player?.display_name,
        Black: room.black_player?.display_name,
        Result: room.result,
        TimeControl: `${room.time_control}+${room.increment}`,
      },
      sanMoves: room.moves,
      result: room.result,
    });
    downloadPgn(`pvp-${room.game_id}.pgn`, text);
    setNotice("Файл PGN сохранён.");
  };
  const rematchFromMe = room?.rematch_offered_by === user?.id;
  const rematchIncoming = myColor && room?.rematch_offered_by && !rematchFromMe;
  const undoIncoming = myColor && room?.takeback_by != null && room.takeback_by !== user.id;
  const undoSent = myColor && room?.takeback_by === user.id;
  const result = !room?.game_over ? null : room.result === "1/2-1/2" ? "draw"
    : (room.result === "1-0") === (myColor === "white") ? "win" : "loss";
  const dismiss = useCallback(() => setDismissedRoom(room?.game_id), [room?.game_id]);
  const score = result && (room.result === "1/2-1/2" ? "½ : ½" : room.result.split("-").join(" : "));
  const turnStatus = !room ? "" : result ? score
    : !socketConnected && error ? "Связь потеряна"
    : room.waiting_opponent ? "Ожидаем соперника"
    : reviewing ? "Просмотр партии"
    : !myColor ? (room.turn === "white" ? "Ход белых" : "Ход чёрных")
    : room.turn === myColor ? "Ваш ход" : "Ход соперника";
  const statusText = !room ? "" : result
    ? !myColor || room.reason === "draw_agreement" ? REASONS[room.reason]
      : `${{ win: "Победа", loss: "Поражение", draw: "Ничья" }[result]}. ${REASONS[room.reason]}`
    : reviewing ? (room.turn === myColor ? "Ваше время идёт" : "Часы продолжают идти")
    : room.is_check ? "Шах" : "";

  const inviteUrl = room?.open_seat ? `${window.location.origin}/play?mode=human#pvp/${room.game_id}` : "";
  const movesPanel = (onPick) => (
    <>
      <div className="pvp-steps">
        <button aria-label="Начальная позиция" disabled={!cursor} onClick={() => { seek(0); onPick?.(); }}>«</button>
        <button aria-label="Предыдущий ход" disabled={!cursor} onClick={() => { seek(cursor - 1); onPick?.(); }}>‹</button>
        <span>{reviewing ? `${cursor} / ${count}` : "Ходы"}</span>
        <button aria-label="Следующий ход" disabled={!reviewing} onClick={() => { seek(cursor + 1); onPick?.(); }}>›</button>
        <button aria-label="Последняя позиция" disabled={!reviewing} onClick={() => { seek(count); onPick?.(); }}>»</button>
      </div>
      <ol>{visibleMovePairs.map(([number, white, black]) => <li key={number}>
        <small>{number}.</small>
        {[white, black].map((san, i) => {
          const index = number * 2 - 1 + i;
          return san && <button key={index} aria-current={cursor === index ? "step" : undefined}
            onClick={() => { seek(index); onPick?.(); }}>{san}</button>;
        })}
      </li>)}</ol>
      {movePageCount > 1 && (
        <div className="pvp-moves-pager" aria-label="Страницы ходов">
          <button
            type="button"
            className="pvp-secondary"
            aria-label="Предыдущая страница ходов"
            disabled={currentMovesPage === 0}
            onClick={() => setMovesPage((value) => Math.max(0, value - 1))}
          >
            ‹
          </button>
          <span>{currentMovesPage + 1} / {movePageCount}</span>
          <button
            type="button"
            className="pvp-secondary"
            aria-label="Следующая страница ходов"
            disabled={currentMovesPage >= movePageCount - 1}
            onClick={() => setMovesPage((value) => Math.min(movePageCount - 1, value + 1))}
          >
            ›
          </button>
        </div>
      )}
    </>
  );
  const finish = active && result && myColor && !reviewing && dismissedRoom !== room?.game_id && (
    <PvpResult outcome={result} reason={room?.reason} onClose={dismiss} score={score} />
  );
  const layoutClass = `pvp-layout${room ? " has-room" : ""}${room?.waiting_opponent ? " is-waiting" : ""}${room?.game_over ? " is-over" : ""}${!room && lobbyView === "rooms" ? " is-rooms-view" : ""}`;
  return <div className={layoutClass} style={{ "--pvp-board-size": `${boardWidth}px` }}>
      <section className="pvp-board-card" aria-label="Шахматная доска PvP">
        {room && <div className={`pvp-player-bar ${room.turn === topColor && room.clock_running ? "is-ticking" : ""}`}>
          <span className={`pvp-player-avatar is-${topColor}`} aria-hidden="true">♟</span><span className="pvp-player-copy"><b>{room[`${topColor}_player`].display_name || "Соперник"}</b><small>{room[`${topColor}_player`].user_id == null ? "Свободное место" : room[`${topColor}_player`].elo == null ? "Рейтинг не указан" : `${room[`${topColor}_player`].elo} ELO`}</small></span><span className="pvp-material">{(topColor === "white" ? balance : -balance) > 0 &&
            <b title="Материальный перевес" aria-label={`Материальный перевес +${Math.abs(balance)}`}>+{Math.abs(balance)}</b>}</span>
          <strong className="pvp-clock">{clockLabel(secondsFor(topColor))}</strong>
        </div>}
        <div className="pvp-board-host" ref={boardHostRef}>
          <div className="pvp-board-frame" style={{ width: boardWidth, height: boardWidth }}>
          <Chessboard id="gigachess-pvp-board" position={shownFen || "start"} boardWidth={boardWidth}
          boardOrientation={myColor || (!room && side === "black" ? "black" : "white")} onPieceDrop={onPieceDrop}
          key={room?.game_id || "lobby"}
          arePiecesDraggable={canPlay} isDraggablePiece={({ piece }) => canPlay && piece[0] === myColor[0]}
          onSquareClick={onSquareClick} onPieceDragBegin={(_, square) => setSelected(square)}
          customSquareStyles={highlights}
          animationDuration={reviewing ? 0 : 160} autoPromoteToQueen showPromotionDialog={false} showBoardNotation
          customPieces={CUSTOM_PIECES} customBoardStyle={BOARD_EDGE_STYLE}
          customDarkSquareStyle={DARK_SQUARE_STYLE} customLightSquareStyle={LIGHT_SQUARE_STYLE}
          customNotationStyle={{
            color: "#18382b",
            fontFamily: "var(--font-ui)",
            fontWeight: 700,
            textShadow: "0 1px 2px rgba(255, 255, 255, 0.82)",
          }} />
          </div>
          {!isMobile && finish}
        </div>
        {room && <div className={`pvp-player-bar ${room.turn === bottomColor && room.clock_running ? "is-ticking" : ""}`}>
          <span className={`pvp-player-avatar is-${bottomColor}`} aria-hidden="true">♟</span><span className="pvp-player-copy"><b>{room[`${bottomColor}_player`].user_id == null ? "Ожидаем соперника" : room[`${bottomColor}_player`].display_name}</b><small>{room[`${bottomColor}_player`].user_id == null ? "Свободное место" : room[`${bottomColor}_player`].elo == null ? "Рейтинг не указан" : `${room[`${bottomColor}_player`].elo} ELO`}</small></span><span className="pvp-material">{(bottomColor === "white" ? balance : -balance) > 0 &&
            <b title="Материальный перевес" aria-label={`Материальный перевес +${Math.abs(balance)}`}>+{Math.abs(balance)}</b>}</span>
          <strong className="pvp-clock">{clockLabel(secondsFor(bottomColor))}</strong>
        </div>}
      </section>
      <aside className="pvp-panel" data-connected={socketConnected}>
        {!room ? <>
          <div className="pvp-lobby-views" role="tablist" aria-label="Разделы PvP-лобби">
            <button
              type="button"
              role="tab"
              aria-selected={lobbyView === "play"}
              className={`pvp-lobby-view${lobbyView === "play" ? " is-active" : ""}`}
              onClick={() => setLobbyView("play")}
            >
              Игра
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={lobbyView === "rooms"}
              className={`pvp-lobby-view${lobbyView === "rooms" ? " is-active" : ""}`}
              onClick={() => setLobbyView("rooms")}
            >
              Комнаты
            </button>
          </div>
          {lobbyView === "play" ? (
            <PvpLobby modes={MODES} mode={activeMode} onMode={id => { setModeId(id); setPresetIndex(0); }}
              preset={presetIndex} onPreset={setPresetIndex} side={side} onSide={setSide}
              pending={pending} create={create} code={code} setCode={setCode} join={join} />
          ) : (
            <PvpRooms
              user={user}
              onRegister={onRegister}
              onJoined={(roomCode) => void openRoom(roomCode)}
            />
          )}
          {!user && <p className="pvp-login-note">Чтобы создать комнату или подключиться к другу, <button type="button" onClick={onRegister}>войдите в аккаунт</button>.</p>}
        </> : <>
          {room.waiting_opponent && room.open_seat ? <div className="pvp-room-heading">
            <div className="pvp-meta"><span>Код для друга</span><b>{room.time_control / 60}+{room.increment}</b></div>
            <div className="pvp-code-grid" aria-label={`Код комнаты ${room.game_id}`}>
              {[...room.game_id].map((character, index) => <span className="pvp-code-cell" key={`${character}-${index}`}>{character}</span>)}
            </div>
          </div> : <div className="pvp-meta"><span>Комната <b>{room.game_id}</b></span><b>{room.time_control / 60}+{room.increment}</b></div>}
          <div className={`pvp-room-status ${room.game_over ? "is-over" : room.waiting_opponent ? "is-waiting" : room.turn === myColor ? "is-mine" : "is-theirs"}`} role="status">
            <strong>{turnStatus}</strong>{statusText && <span>{statusText}</span>}
            {!socketConnected && !error && !room.game_over && <span>Подключаемся…</span>}
          </div>
          {reviewing && <button className="pvp-live" onClick={() => seek(count)}>
            {room.game_over ? "К финалу" : "К партии"} ({cursor}/{count})
          </button>}
          {room.waiting_opponent && room.open_seat && <div className="pvp-invite">
            <figure>
              <QRCodeSVG value={inviteUrl} marginSize={4} size={184} fgColor="#09181b" title="QR-код для входа в партию" />
              <figcaption>Наведите камеру телефона, чтобы войти в партию</figcaption>
            </figure>
            <div className="pvp-share-actions">
            <button type="button" className="pvp-secondary" onClick={() => void copy(room.game_id, "Код скопирован.")}>Скопировать код</button>
            <button type="button" className="pvp-secondary" onClick={() => void copy(inviteUrl, "Ссылка скопирована.")}>Скопировать ссылку</button>
            </div>
          </div>}
          {count > 0 && !isMobile && <div className="pvp-moves">
            {movesPanel()}
          </div>}
          {isMobile && !room.waiting_opponent && (
            <button type="button" className="pvp-history-toggle" onClick={() => setHistoryOpen(true)}>
              {count > 0 ? `Ходы (${count})` : "Ходы"}
            </button>
          )}
          {undoIncoming && <div className="pvp-draw-offer">
            <b>Разрешить отменить {room.moves.at(-1)}?</b>
            <div><button className="pvp-primary" disabled={!socketConnected} onClick={() => send("takeback_accept")}>Разрешить</button>
              <button className="pvp-secondary" disabled={!socketConnected} onClick={() => send("takeback_decline")}>Отклонить</button></div>
          </div>}
          {undoSent && <div className="pvp-undo-pending">Ждём согласия на отмену
            <button className="pvp-text-button" disabled={!socketConnected} onClick={() => send("takeback_cancel")}>Отозвать</button></div>}
          {drawFromOpponent && !room.game_over && <div className="pvp-draw-offer"><b>Соперник предлагает ничью</b><div><button className="pvp-primary" disabled={!socketConnected} onClick={() => send("draw_accept")}>Принять</button><button className="pvp-secondary" disabled={!socketConnected} onClick={() => send("draw_decline")}>Отклонить</button></div></div>}
          {myColor && !room.game_over && !room.waiting_opponent && <div className="pvp-game-actions">
            {count > 0 && room.turn !== myColor && !room.draw_offered_by && !room.takeback_by &&
              <button className="pvp-secondary pvp-undo" aria-label="↶ Попросить отмену хода" disabled={!socketConnected || reviewing}
                onClick={() => send("takeback_offer")}>{"↶ "}{isMobile ? "Отмена хода" : "Попросить отмену хода"}</button>}
            {!drawFromOpponent && !room.takeback_by && <button className="pvp-secondary" disabled={drawFromMe || !socketConnected} onClick={() => send("draw_offer")}>{drawFromMe ? "Ждём ответа на ничью" : "½ Предложить ничью"}</button>}
            <button className="pvp-danger" disabled={!socketConnected} onClick={() => { if (window.confirm("Сдаться в этой партии?")) send("resign"); }}>Сдаться</button>
          </div>}
          {room.waiting_opponent && room.open_seat && isHost && <button className="pvp-text-button" disabled={pending} onClick={() => void cancel()}>Отменить комнату</button>}
          {myColor && room.game_over && <div className="pvp-game-actions">
            {room.rematch_id
              ? <button className="pvp-primary" onClick={() => void openRoom(room.rematch_id).catch((reason) => setError(reason.message))}>К реваншу</button>
              : <button className="pvp-primary" disabled={!socketConnected || rematchFromMe} onClick={() => send("rematch")}>
                {rematchIncoming ? "Принять реванш" : rematchFromMe ? "Ждём ответа" : "↻ Реванш"}
              </button>}
            {rematchIncoming && <button className="pvp-secondary" disabled={!socketConnected} onClick={() => send("rematch_decline")}>Отклонить</button>}
          </div>}
          {room.game_over && <button type="button" className="pvp-secondary" onClick={saveRoomPgn} disabled={!room.moves?.length}>Скачать PGN</button>}
          {isMobile && !room.waiting_opponent && !room.game_over ? (
            <div className="pvp-room-links">
              <button className="pvp-text-button" onClick={() => resetToLobby()}>← Вернуться в лобби</button>
              <button className="pvp-text-button pvp-modes-toggle" aria-expanded={showModes}
                onClick={() => setShowModes(value => !value)}>Режимы</button>
            </div>
          ) : (
            <button className="pvp-text-button" onClick={() => resetToLobby()}>{room.game_over ? "Новая комната" : "← Вернуться в лобби"}</button>
          )}
        </>}
        {error && <div className="pvp-error" role="alert"><span>{error}</span>{room && !socketConnected && <button type="button" onClick={() => void openRoom(room.game_id).catch((reason) => setError(reason.message || "Не удалось подключиться к комнате"))}>Подключиться снова</button>}</div>}
        {notice && <p className="pvp-notice" role="status">{notice}</p>}
      </aside>
      {isMobile && finish}
      {historyOpen && room && (
        <div
          className="duel-modal-backdrop pvp-history-backdrop"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget) setHistoryOpen(false);
          }}
        >
          <section className="duel-modal-card pvp-history-modal" role="dialog" aria-modal="true" aria-label="Ходы партии">
            <h2>Ходы партии</h2>
            {count === 0 ? (
              <p className="pvp-history-empty">Ходов пока нет.</p>
            ) : (
              <div className="pvp-moves">{movesPanel(() => setHistoryOpen(false))}</div>
            )}
            <button type="button" className="duel-primary" onClick={() => setHistoryOpen(false)}>Закрыть</button>
          </section>
        </div>
      )}
    </div>;
}
