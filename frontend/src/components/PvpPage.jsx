import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Chess } from "chess.js";
import { Chessboard } from "react-chessboard";
import { useLocation, useNavigate } from "react-router-dom";
import { cancelRoom, connectRoom, createRoom, getRoom } from "../pvpApi.js";
import { getAccessToken } from "../api.js";
import PlayModeSwitcher from "./PlayModeSwitcher.jsx";
import "./PvpPage.css";

const MODES = [
  { id: "bullet", name: "Пуля", hint: "Короткая партия на скорость", presets: [[1, 0], [1, 1], [2, 1]] },
  { id: "blitz", name: "Блиц", hint: "Быстрый темп и время подумать", presets: [[3, 0], [3, 2], [5, 0], [5, 3]] },
  { id: "rapid", name: "Рапид", hint: "Спокойная игра с запасом времени", presets: [[10, 0], [10, 5], [15, 10]] },
  { id: "classical", name: "Классика", hint: "Долгая партия без спешки", presets: [[30, 0], [30, 20], [60, 0]] },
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

function clockLabel(seconds) {
  const safe = Math.max(0, Math.ceil(seconds));
  return `${Math.floor(safe / 60)}:${String(safe % 60).padStart(2, "0")}`;
}

export default function PvpPage({ user, onRegister, active = true }) {
  const location = useLocation();
  const navigate = useNavigate();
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
  const [error, setError] = useState("");
  const [, setTick] = useState(0);
  const socketRef = useRef(null);
  const boardHostRef = useRef(null);
  const inviteAttemptRef = useRef("");
  const connectedRoom = useRef("");
  const requestId = useRef(0);
  const movesRef = useRef(null);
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
    setRoom(null);
    setCode("");
    setError("");
    setNotice(message);
    navigate("/play?mode=human", { replace: true });
  }, [navigate]);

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
    applySnapshot(snapshot);
    socketRef.current?.close();
    setSocketConnected(false);
    const socket = connectRoom(roomCode, (event) => {
      if (socketRef.current !== socket || (event.data && event.data.game_id !== roomCode)) return;
      if (event.data) applySnapshot(event.data);
      if (event.type === "error") {
        fenRef.current = serverFenRef.current;
        setRoom((current) => current ? { ...current, fen: serverFenRef.current } : current);
        setError(event.message || "Ошибка игры");
      }
      if (event.type === "game_state" || event.type === "move_made" || event.type === "game_over") setError("");
      if (event.type === "draw_declined") setNotice(event.by === user?.id ? "" : "Соперник отклонил ничью.");
      if (["draw_offered", "game_over", "move_made", "rematch_offered"].includes(event.type)) setNotice("");
      if (event.type === "room_closed") resetToLobby("Комната закрыта создателем.");
      if (event.type === "rematch_declined") setNotice(event.by === user?.id ? "" : "Соперник отклонил реванш.");
      if (event.type === "rematch" && event.game_id && event.data?.game_over &&
          [event.data.white_player.user_id, event.data.black_player.user_id].includes(user?.id)) {
        void openRoom(event.game_id, "Реванш · Стороны поменялись").catch((reason) => setError(reason.message));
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
    if (window.location.hash !== hash && window.location.pathname === "/play") {
      navigate({ search: window.location.search, hash }, { replace: true });
    }
  }, [applySnapshot, navigate, resetToLobby, user?.id]);

  useEffect(() => {
    const host = boardHostRef.current;
    if (!host) return undefined;
    const updateBoardSize = () => {
      const page = host.closest(".pvp-page");
      const layout = host.closest(".pvp-layout");
      const card = host.closest(".pvp-board-card");
      if (!page || !layout || !card) return;

      const pageStyle = window.getComputedStyle(page);
      const cardStyle = window.getComputedStyle(card);
      const mobile = window.matchMedia("(max-width: 760px)").matches;
      const verticalPadding = Number.parseFloat(cardStyle.paddingTop) * 2 + 2;
      const clockBars = [...card.querySelectorAll(".pvp-player-bar")].reduce((total, bar) => {
        const style = window.getComputedStyle(bar);
        return total + bar.getBoundingClientRect().height + Number.parseFloat(style.marginTop) + Number.parseFloat(style.marginBottom);
      }, 0);

      let availableWidth = host.clientWidth;
      let availableHeight = Number.POSITIVE_INFINITY;
      if (!mobile) {
        const pageWidth = page.clientWidth - Number.parseFloat(pageStyle.paddingLeft) - Number.parseFloat(pageStyle.paddingRight);
        const panelWidth = layout.querySelector(".pvp-panel").getBoundingClientRect().width;
        const gap = Math.min(24, Math.max(12, window.innerWidth * 0.012));
        availableWidth = pageWidth - panelWidth - gap - verticalPadding;
        availableHeight = window.innerHeight - layout.getBoundingClientRect().top - window.scrollY
          - Number.parseFloat(pageStyle.paddingBottom) - verticalPadding - clockBars;
      }

      setBoardWidth(Math.max(260, Math.floor(Math.min(1100, availableWidth, availableHeight))));
    };
    const observer = new ResizeObserver(updateBoardSize);
    observer.observe(host);
    observer.observe(host.closest(".pvp-page").querySelector(".pvp-topline"));
    updateBoardSize();
    window.addEventListener("resize", updateBoardSize);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", updateBoardSize);
    };
  }, [active, room?.game_id]);

  useEffect(() => () => {
    requestId.current++;
    inviteAttemptRef.current = "";
    const socket = socketRef.current;
    socketRef.current = null;
    connectedRoom.current = "";
    socket?.close();
  }, []);

  useEffect(() => {
    const list = movesRef.current;
    if (list) list.scrollTop = list.scrollHeight;
  }, [room?.moves?.length, active]);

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
    if (!room?.clock_running) return undefined;
    const timer = window.setInterval(() => setTick((value) => value + 1), 250);
    return () => window.clearInterval(timer);
  }, [room?.clock_running]);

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

  const onPieceDrop = (from, to) => {
    if (!room || room.waiting_opponent || room.game_over || room.turn !== myColor) return false;
    const chess = new Chess(fenRef.current);
    const piece = chess.get(from);
    const promotion = piece?.type === "p" && (to.endsWith("8") || to.endsWith("1")) ? "q" : undefined;
    let move;
    try { move = chess.move({ from, to, promotion }); } catch { return false; }
    if (!move || socketRef.current?.readyState !== WebSocket.OPEN) return false;
    fenRef.current = chess.fen();
    setRoom((current) => current ? { ...current, fen: chess.fen() } : current);
    socketRef.current.send(JSON.stringify({ action: "move", move: `${move.from}${move.to}${move.promotion || ""}` }));
    return true;
  };

  const send = (action) => {
    if (socketRef.current?.readyState !== WebSocket.OPEN) {
      setError("Подключаемся к партии. Повторите действие через секунду.");
      return;
    }
    socketRef.current.send(JSON.stringify({ action }));
  };
  const copy = async (value, message) => {
    try { await navigator.clipboard.writeText(value); setNotice(message); }
    catch { setNotice(value); }
  };

  const movePairs = useMemo(() => {
    const moves = room?.moves || [];
    return Array.from({ length: Math.ceil(moves.length / 2) }, (_, index) => [index + 1, moves[index * 2], moves[index * 2 + 1]]);
  }, [room?.moves]);
  const secondsFor = (color) => {
    if (!room) return 0;
    const seconds = color === "white" ? room.white_time : room.black_time;
    return room.clock_running && room.turn === color ? seconds - (performance.now() - snapshotAtRef.current) / 1000 : seconds;
  };
  const topColor = myColor === "black" ? "white" : "black";
  const bottomColor = myColor === "black" ? "black" : "white";
  const opponentName = myColor === "white" ? room?.black_player.display_name : room?.white_player.display_name;
  const isHost = room?.host_id === user?.id;
  const drawFromOpponent = myColor && room?.draw_offered_by && room.draw_offered_by !== user?.id;
  const drawFromMe = room?.draw_offered_by === user?.id;
  const rematchFromMe = room?.rematch_offered_by === user?.id;
  const rematchIncoming = myColor && room?.rematch_offered_by && !rematchFromMe;
  const turnStatus = !room ? "" : !socketConnected && error ? "Связь потеряна" : room.game_over ? "Партия завершена"
    : room.waiting_opponent ? "Ожидаем соперника"
      : !myColor ? (room.turn === "white" ? "Ход белых" : "Ход чёрных") : room.turn === myColor ? "Ваш ход" : "Ход соперника";
  const statusText = !room ? "" : room.game_over
    ? !myColor ? room.result : room.result === "1/2-1/2" ? (room.reason === "draw_agreement" ? "Ничья по соглашению" : `Ничья · ${REASONS[room.reason] || ""}`)
      : (room.result === "1-0") === (myColor === "white") ? `Победа · ${REASONS[room.reason] || ""}` : `Поражение · ${REASONS[room.reason] || ""}`
    : room.waiting_opponent ? "Скопируйте код или ссылку ниже."
      : !myColor ? "Вы наблюдаете за партией" : room.turn === myColor ? "Сделайте ход на доске." : `Ждём ответный ход${opponentName ? ` ${opponentName}` : " соперника"}.`;

  return <main className="pvp-page pvp-page--unified" style={{ "--pvp-board-size": `${boardWidth}px` }}>
    <div className="pvp-topline">
      <header className="pvp-heading">
        <h1>Партия с <em>другом</em></h1>
      </header>
      <PlayModeSwitcher />
    </div>
    <div className={`pvp-layout${room ? " has-room" : ""}`}>
      <section className="pvp-board-card" aria-label="Шахматная доска PvP">
        {room && <div className={`pvp-player-bar ${room.turn === topColor && room.clock_running ? "is-ticking" : ""}`}>
          <span className={`pvp-player-avatar is-${topColor}`} aria-hidden="true">♟</span><span className="pvp-player-copy"><b>{room[`${topColor}_player`].display_name || "Ожидаем соперника"}</b><small>{room[`${topColor}_player`].user_id == null ? "Свободное место" : room[`${topColor}_player`].elo == null ? "Рейтинг не указан" : `${room[`${topColor}_player`].elo} ELO`}</small></span><strong className="pvp-clock">{clockLabel(secondsFor(topColor))}</strong>
        </div>}
        <div className="pvp-board-host" ref={boardHostRef}><Chessboard id="gigachess-pvp-board" position={room?.fen || "start"} boardWidth={boardWidth}
          boardOrientation={myColor === "black" ? "black" : "white"} onPieceDrop={onPieceDrop}
          key={room?.game_id || "lobby"}
          arePiecesDraggable={Boolean(myColor && socketConnected && !room.game_over && !room.waiting_opponent && room.turn === myColor)}
          animationDuration={160} showPromotionDialog={false} showBoardNotation
          customPieces={CUSTOM_PIECES} customBoardStyle={BOARD_EDGE_STYLE}
          customDarkSquareStyle={DARK_SQUARE_STYLE} customLightSquareStyle={LIGHT_SQUARE_STYLE}
          customNotationStyle={{
            color: "#18382b",
            fontFamily: "var(--font-ui)",
            fontWeight: 700,
            textShadow: "0 1px 2px rgba(255, 255, 255, 0.82)",
          }} /></div>
        {room && <div className={`pvp-player-bar ${room.turn === bottomColor && room.clock_running ? "is-ticking" : ""}`}>
          <span className={`pvp-player-avatar is-${bottomColor}`} aria-hidden="true">♟</span><span className="pvp-player-copy"><b>{room[`${bottomColor}_player`].user_id == null ? "Ожидаем соперника" : `${myColor ? "Вы · " : ""}${room[`${bottomColor}_player`].display_name}`}</b><small>{room[`${bottomColor}_player`].user_id == null ? "Свободное место" : room[`${bottomColor}_player`].elo == null ? "Рейтинг не указан" : `${room[`${bottomColor}_player`].elo} ELO`}</small></span><strong className="pvp-clock">{clockLabel(secondsFor(bottomColor))}</strong>
        </div>}
      </section>
      <aside className="pvp-panel">
        {!room ? <>
          <h2>Новая партия</h2>
          <section className="pvp-lobby-card">
            <label className="pvp-label">Ваша сторона</label>
            <div className="pvp-choice-row" role="radiogroup" aria-label="Выберите сторону">
              {[ ["white", "Белые"], ["random", "Случайно"], ["black", "Чёрные"] ].map(([value, label]) => <button key={value} type="button" role="radio" aria-checked={side === value} className={side === value ? "is-selected" : ""} onClick={() => setSide(value)}>{label}</button>)}
            </div>
            <label className="pvp-label">Темп игры</label>
            <div className="pvp-mode-row" role="radiogroup" aria-label="Темп игры">
              {MODES.map((mode) => <button key={mode.id} type="button" role="radio" aria-checked={modeId === mode.id} className={modeId === mode.id ? "is-selected" : ""} onClick={() => { setModeId(mode.id); setPresetIndex(0); }}><b>{mode.name}</b><small>{mode.hint}</small></button>)}
            </div>
            <label className="pvp-label" htmlFor="pvp-time">Контроль времени</label>
            <select id="pvp-time" value={presetIndex} onChange={(event) => setPresetIndex(Number(event.target.value))}>
              {activeMode.presets.map(([base, inc], index) => <option key={`${base}-${inc}`} value={index}>{base}+{inc}</option>)}
            </select>
            <button type="button" className="pvp-primary" disabled={pending} onClick={() => void create()}>{pending ? "Создаём комнату…" : "Создать комнату"}</button>
          </section>
          <div className="pvp-or"><span>или</span></div>
          <form className="pvp-lobby-card pvp-join-form" onSubmit={join}>
            <label className="pvp-label" htmlFor="pvp-code">Подключиться по коду</label>
            <input id="pvp-code" value={code} onChange={(event) => setCode(event.target.value.toUpperCase().replace(/[^A-Z0-9]/g, "").slice(0, 5))} placeholder="A7K4Q" maxLength={5} autoComplete="off" />
            <button type="submit" className="pvp-secondary" disabled={pending || code.length !== 5}>{pending ? "Подключаемся…" : "Войти в комнату"}</button>
          </form>
          {!user && <p className="pvp-login-note">Чтобы создать комнату или подключиться к другу, <button type="button" onClick={onRegister}>войдите в аккаунт</button>.</p>}
        </> : <>
          {room.waiting_opponent ? <div className="pvp-room-heading">
            <p className="pvp-kicker">КОМНАТА · {room.time_control / 60}+{room.increment}</p>
            <p className="pvp-code-label">Код приглашения</p>
            <div className="pvp-code-grid" aria-label={`Код комнаты ${room.game_id}`}>
              {[...room.game_id].map((character, index) => <span className="pvp-code-cell" key={`${character}-${index}`}>{character}</span>)}
            </div>
          </div> : <div className="pvp-meta"><span>Комната <b>{room.game_id}</b></span><b>{room.time_control / 60}+{room.increment}</b></div>}
          <div className={`pvp-room-status ${room.game_over ? "is-over" : room.waiting_opponent ? "is-waiting" : room.turn === myColor ? "is-mine" : "is-theirs"}`} role="status">
            <strong>{turnStatus}</strong>{socketConnected && !room.waiting_opponent && <span>{statusText}</span>}
            {room.waiting_opponent && <div className="pvp-waiting-help"><span aria-hidden="true">♟</span><p>Передайте код другу. Партия начнётся, когда он займёт свободное место.</p></div>}
            <div className={`pvp-connection-state ${socketConnected ? "is-connected" : "is-disconnected"}`}>
              <span aria-hidden="true" />{socketConnected ? "Связь с сервером установлена" : error ? "Нет соединения" : "Подключаемся к серверу…"}
            </div>
          </div>
          {room.waiting_opponent && <div className="pvp-share-actions">
            <button type="button" className="pvp-secondary" onClick={() => void copy(room.game_id, "Код скопирован.")}>Скопировать код</button>
            <button type="button" className="pvp-secondary" onClick={() => void copy(`${window.location.origin}/play?mode=human#pvp/${room.game_id}`, "Ссылка скопирована.")}>Скопировать ссылку</button>
          </div>}
          {movePairs.length > 0 && <div className="pvp-moves"><b>Ходы партии</b><ol ref={movesRef}>{movePairs.map(([number, white, black]) => <li key={number}><small>{number}.</small><span>{white}</span><span>{black || ""}</span></li>)}</ol></div>}
          {drawFromOpponent && !room.game_over && <div className="pvp-draw-offer"><b>Соперник предлагает ничью</b><div><button className="pvp-primary" disabled={!socketConnected} onClick={() => send("draw_accept")}>Принять</button><button className="pvp-secondary" disabled={!socketConnected} onClick={() => send("draw_decline")}>Отклонить</button></div></div>}
          {myColor && !room.game_over && !room.waiting_opponent && <div className="pvp-game-actions">
            {!drawFromOpponent && <button className="pvp-secondary" disabled={drawFromMe || !socketConnected} onClick={() => send("draw_offer")}>{drawFromMe ? "Ждём ответа на ничью" : "½ Предложить ничью"}</button>}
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
          <button className="pvp-text-button" onClick={() => resetToLobby()}>{room.game_over ? "Новая комната" : "← Вернуться в лобби"}</button>
        </>}
        {error && <div className="pvp-error" role="alert"><span>{error}</span>{room && !socketConnected && <button type="button" onClick={() => void openRoom(room.game_id).catch((reason) => setError(reason.message || "Не удалось подключиться к комнате"))}>Подключиться снова</button>}</div>}
        {notice && <p className="pvp-notice" role="status">{notice}</p>}
      </aside>
    </div>
  </main>;
}
