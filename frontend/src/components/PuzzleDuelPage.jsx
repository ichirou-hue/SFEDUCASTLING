import { useCallback, useEffect, useRef, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { getAccessToken } from "../api.js";
import {
  cancelDuelRoom,
  connectDuelRoom,
  createDuelRoom,
  joinDuelRoom,
  quickDuel,
} from "../duelApi.js";
import {
  duelRoomCodeFromHash,
  searchWithDuel,
} from "../duelRoute.js";
import PuzzleDuelLobby from "./PuzzleDuelLobby.jsx";
import PuzzleDuelWaiting from "./PuzzleDuelWaiting.jsx";
import PuzzleDuelGame from "./PuzzleDuelGame.jsx";
import PuzzleDuelResult from "./PuzzleDuelResult.jsx";

const CLEAR_ERROR_EVENTS = new Set([
  "state", "match_started", "move_accepted", "answer_result",
  "round_started", "turn_started", "round_finished", "game_over",
]);

export default function PuzzleDuelPage({
  user,
  onRegister,
  active,
  format,
  onFormatChange,
  onRoomCodeChange,
  onExit,
}) {
  const location = useLocation();
  const navigate = useNavigate();
  const [room, setRoom] = useState(null);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [socketConnected, setSocketConnected] = useState(false);
  const [movePending, setMovePending] = useState(false);
  const [snapshotAt, setSnapshotAt] = useState(() => performance.now());

  useEffect(() => {
    if (!notice) return;
    const timer = window.setTimeout(() => setNotice(""), 3500);
    return () => window.clearTimeout(timer);
  }, [notice]);

  const socketRef = useRef(null);
  const requestId = useRef(0);
  const connectedRoom = useRef("");
  const inviteAttemptRef = useRef("");
  const formatRef = useRef(format);
  const activeRef = useRef(active);

  useEffect(() => {
    formatRef.current = format;
  }, [format]);

  useEffect(() => {
    activeRef.current = active;
  }, [active]);

  const applySnapshot = useCallback((next) => {
    setRoom(next);
    setSnapshotAt(performance.now());
  }, []);

  const resetToLobby = useCallback((message = "") => {
    requestId.current++;
    const previous = socketRef.current;
    socketRef.current = null;
    connectedRoom.current = "";
    previous?.close();
    setSocketConnected(false);
    setRoom(null);
    setMovePending(false);
    setError("");
    setNotice(message);
    onRoomCodeChange?.("");
    if (activeRef.current) {
      navigate({
        pathname: "/play",
        search: searchWithDuel(window.location.search, formatRef.current),
        hash: "",
      }, { replace: true });
    }
  }, [navigate, onRoomCodeChange]);

  const openRoom = useCallback(async (roomCode, message = "") => {
    const request = ++requestId.current;
    let snapshot;
    try {
      snapshot = await joinDuelRoom(roomCode);
    } catch (reason) {
      if (request === requestId.current) throw reason;
      return;
    }
    if (request !== requestId.current || snapshot.game_id !== roomCode) return;
    setMovePending(false);
    applySnapshot(snapshot);
    socketRef.current?.close();
    setSocketConnected(false);
    const socket = connectDuelRoom(roomCode, (event) => {
      if (socketRef.current !== socket) return;
      if (event.data && event.data.game_id === roomCode) applySnapshot(event.data);
      if (event.type === "move_accepted" || event.type === "game_over" ||
          (event.type === "answer_result" && event.user_id === user?.id)) setMovePending(false);
      if (CLEAR_ERROR_EVENTS.has(event.type)) setError("");
      if (event.type === "error") {
        setMovePending(false);
        const over = Boolean(event.data && (event.data.phase === "over" || event.data.result));
        if (!over) setError(event.message || "Ошибка дуэли");
      }
      if (event.type === "room_closed") resetToLobby("Комната закрыта создателем.");
      if (event.type === "rematch_offered") setNotice("");
      if (event.type === "rematch_declined") {
        setNotice(event.by === user?.id ? "" : "Соперник отклонил реванш.");
      }
      if (event.type === "rematch_cancelled") {
        setNotice(event.by === user?.id ? "" : "Соперник отменил предложение реванша.");
      }
      if (event.type === "rematch" && event.game_id && connectedRoom.current !== event.game_id) {
        void openRoom(event.game_id, "Реванш начат.")
          .catch((reason) => setError(reason.message || "Не удалось открыть комнату реванша"));
      }
    }, () => {
      if (socketRef.current === socket) setError("Соединение прервано.");
    });
    socketRef.current = socket;
    connectedRoom.current = roomCode;
    onRoomCodeChange?.(`#duel/${roomCode}`);
    socket.addEventListener("open", () => {
      if (socketRef.current === socket) {
        setSocketConnected(true);
        setError("");
      }
    });
    socket.addEventListener("close", (event) => {
      if (socketRef.current !== socket) return;
      setSocketConnected(false);
      setMovePending(false);
      if (event.code === 1000) {
        setError("Соединение закрыто.");
      } else {
        const reason = event.reason || (event.code === 4401
          ? "Сессия завершена. Войдите в аккаунт и подключитесь снова."
          : event.code === 4404
            ? "Комната не найдена на этом сервере."
            : event.code === 4403
              ? "Комната уже занята."
              : event.code === 4409
                ? "Дуэль открыта в другой вкладке."
                : "Не удалось удержать соединение. Попробуйте подключиться снова.");
        setError(reason);
      }
    });
    setError("");
    setNotice(message);
    const roomFormat = snapshot.format === "penalty" ? "penalty" : "series";
    formatRef.current = roomFormat;
    const hash = `#duel/${roomCode}`;
    if (activeRef.current && (window.location.hash !== hash || new URLSearchParams(window.location.search).get("duel") !== roomFormat) && window.location.pathname === "/play") {
      navigate({
        pathname: "/play",
        search: searchWithDuel(window.location.search, roomFormat),
        hash,
      }, { replace: true });
    }
  }, [applySnapshot, navigate, onRoomCodeChange, resetToLobby, user?.id]);

  useEffect(() => () => {
    requestId.current++;
    inviteAttemptRef.current = "";
    const socket = socketRef.current;
    socketRef.current = null;
    connectedRoom.current = "";
    socket?.close();
  }, []);

  const inviteCode = duelRoomCodeFromHash(location.hash);
  useEffect(() => {
    if (!active) return;
    if (!inviteCode) {
      inviteAttemptRef.current = "";
      return;
    }
    if (user?.id == null || !getAccessToken()) return;
    const attemptKey = `${user.id}:${inviteCode}`;
    if (inviteAttemptRef.current === attemptKey) return;
    inviteAttemptRef.current = attemptKey;
    if (connectedRoom.current === inviteCode) return;
    setPending(true);
    openRoom(inviteCode)
      .catch((reason) => setError(reason.message || "Комната не найдена"))
      .finally(() => setPending(false));
  }, [active, inviteCode, openRoom, user?.id]);

  const create = async (selectedFormat) => {
    if (!user) {
      onRegister?.();
      return;
    }
    setPending(true);
    setError("");
    setNotice("");
    try {
      const created = await createDuelRoom(selectedFormat || format);
      await openRoom(created.game_id);
    } catch (reason) {
      setError(reason.message || "Не удалось создать комнату");
    } finally {
      setPending(false);
    }
  };

  const join = async (code) => {
    if (!user) {
      onRegister?.();
      return;
    }
    if (!code || code.length !== 5) return;
    setPending(true);
    setError("");
    setNotice("");
    try {
      await openRoom(code);
    } catch (reason) {
      setError(reason.message || "Комната не найдена");
    } finally {
      setPending(false);
    }
  };

  const quick = async (selectedFormat) => {
    if (!user) {
      onRegister?.();
      return;
    }
    setPending(true);
    setError("");
    setNotice("");
    try {
      const data = await quickDuel(selectedFormat || format);
      await openRoom(
        data.game_id,
        data.joined ? "Соперник найден." : "Создана комната. Ожидаем соперника…",
      );
    } catch (reason) {
      setError(reason.message || "Не удалось начать быстрый подбор");
    } finally {
      setPending(false);
    }
  };

  const cancel = async () => {
    if (!room) return;
    setPending(true);
    try {
      await cancelDuelRoom(room.game_id);
      resetToLobby("Комната отменена.");
    } catch (reason) {
      setError(reason.message || "Не удалось отменить комнату");
    } finally {
      setPending(false);
    }
  };

  const retry = async () => {
    if (!room?.game_id) return;
    setPending(true);
    try {
      await openRoom(room.game_id);
    } catch (reason) {
      setError(reason.message || "Не удалось подключиться к комнате");
    } finally {
      setPending(false);
    }
  };

  const copy = async (value, message) => {
    try {
      await navigator.clipboard.writeText(value);
      setNotice(message);
    } catch {
      setNotice(value);
    }
  };

  const send = useCallback((action, extra = {}) => {
    const socket = socketRef.current;
    if (socket?.readyState !== WebSocket.OPEN) {
      setError("Подключитесь к дуэли, чтобы продолжить.");
      return false;
    }
    socket.send(JSON.stringify({ action, ...extra }));
    return true;
  }, []);

  const sendMove = useCallback((puzzleId, move) => {
    if (send("move", { puzzle_id: puzzleId, move })) setMovePending(true);
  }, [send]);

  const sendResign = () => send("resign");

  const formatForUrl = format === "penalty" ? "penalty" : "series";

  return (
    <div className={`duel-stage${room ? " has-room" : ""}`}>
      {(error || notice) && (
        <div className="duel-alerts">
          {error && (
            <div className="duel-error" role="alert">
              <span>{error}</span>
              {room && !socketConnected && (
                <button type="button" onClick={() => void retry()}>Подключиться снова</button>
              )}
            </div>
          )}
          {notice && <p className="duel-notice" role="status">{notice}</p>}
        </div>
      )}
      {!room ? (
        <PuzzleDuelLobby
          user={user}
          format={formatForUrl}
          onFormat={onFormatChange}
          pending={pending}
          onCreate={create}
          onJoin={join}
          onQuick={quick}
          onRegister={onRegister}
          active={active}
        />
      ) : room.phase === "waiting" ? (
        <PuzzleDuelWaiting
          room={room}
          user={user}
          pending={pending}
          onCancel={cancel}
          onCopy={(value, message) => void copy(value, message)}
          onLeave={() => {
            if (room.host_id === user?.id && room.open_seat === "guest") void cancel();
            else resetToLobby("");
          }}
        />
      ) : room.result ? (
        <PuzzleDuelResult
          room={room}
          user={user}
          socketConnected={socketConnected}
          onRematch={() => send("rematch")}
          onRematchCancel={() => send("rematch_cancel")}
          onRematchDecline={() => send("rematch_decline")}
          onOpenRematch={(code) => void openRoom(code, "Реванш начат.")
            .catch((reason) => setError(reason.message))}
          onNewDuel={() => resetToLobby("")}
          onExit={() => onExit?.()}
        />
      ) : (
        <PuzzleDuelGame
          room={room}
          user={user}
          socketConnected={socketConnected}
          snapshotAt={snapshotAt}
          movePending={movePending}
          onMove={sendMove}
          onResign={sendResign}
        />
      )}
    </div>
  );
}
