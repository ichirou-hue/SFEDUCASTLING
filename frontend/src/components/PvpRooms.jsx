import { useCallback, useEffect, useRef, useState } from "react";
import { requestPvpApi } from "../api.js";
import { connectRoom } from "../pvpApi.js";
import "./PvpRooms.css";

const POLL_MS = 5000;

// Человеческий текст ожидания: «ждёт 2 мин».
function waitingLabel(seconds) {
  const minutes = Math.max(0, Math.floor(Number(seconds || 0) / 60));
  return `ждёт ${minutes} мин`;
}

export default function PvpRooms({ user, onRegister, onJoined }) {
  const [rooms, setRooms] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const socketRef = useRef(null);

  const fetchRooms = useCallback(async () => {
    // Гостю лобби не нужно: запрос без токена вернул бы 401, а общий
    // обработчик API считает 401 истёкшей сессией и показывает вход.
    if (!user) return;
    try {
      const data = await requestPvpApi("get", "/api/pvp/lobby", null);
      setRooms(Array.isArray(data?.rooms) ? data.rooms : []);
      setError("");
    } catch (reason) {
      setError(reason.message || "Не удалось загрузить список комнат");
    }
  }, [user]);

  // Опрос лобби раз в 5 секунд; таймер очищается при размонтировании.
  useEffect(() => {
    if (!user) {
      setRooms([]);
      return undefined;
    }
    void fetchRooms();
    const timer = window.setInterval(() => void fetchRooms(), POLL_MS);
    return () => window.clearInterval(timer);
  }, [fetchRooms, user]);

  // Закрываем сокет присоединённой комнаты при размонтировании.
  useEffect(() => () => socketRef.current?.close(), []);

  // Подключение к комнате: сервер сам сажает игрока на свободное место.
  const openRoom = useCallback((roomCode, message) => {
    socketRef.current?.close();
    const socket = connectRoom(roomCode, (event) => {
      if (event.type === "game_state" && event.data) {
        setNotice(message || `Вы в комнате ${roomCode}.`);
      }
      if (event.type === "room_closed") {
        setNotice("Комната закрыта создателем.");
        socketRef.current?.close();
        socketRef.current = null;
        void fetchRooms();
      }
      if (event.type === "error") setError(event.message || "Ошибка соединения с комнатой");
    }, () => setError("Соединение прервано. Проверьте сеть."));
    socketRef.current = socket;
    setNotice(message || `Подключаемся к комнате ${roomCode}…`);
    onJoined?.(roomCode);
  }, [fetchRooms, onJoined]);

  const joinRoom = async (gameId) => {
    if (!user) { onRegister?.(); return; }
    setLoading(true); setError(""); setNotice("");
    try {
      // Проверяем, что комната ещё открыта, затем занимаем место через сокет.
      await requestPvpApi("get", `/api/pvp/rooms/${encodeURIComponent(gameId)}`, null);
      openRoom(gameId, `Вы присоединились к комнате ${gameId}.`);
      await fetchRooms();
    } catch (reason) {
      setError(reason.message || "Комната уже занята или не найдена");
      await fetchRooms();
    } finally {
      setLoading(false);
    }
  };

  const quickMatch = async () => {
    if (!user) { onRegister?.(); return; }
    setLoading(true); setError(""); setNotice("");
    try {
      const data = await requestPvpApi("post", "/api/pvp/quick", {});
      // В обеих ветках заходим в комнату: создатель должен увидеть её код
      // и дождаться соперника, а не остаться в лобби с уведомлением.
      openRoom(
        data.game_id,
        data.joined
          ? `Соперник найден: комната ${data.game_id}.`
          : `Создана комната ${data.game_id}. Ожидаем соперника…`,
      );
      await fetchRooms();
    } catch (reason) {
      setError(reason.message || "Не удалось начать быстрый матч");
    } finally {
      setLoading(false);
    }
  };

  return (
    <section className="pvp-lobby" aria-label="Лобби парных партий">
      <header className="pvp-lobby-header">
        <h2>Лобби открытых партий</h2>
        <p className="pvp-lobby-sub">Список обновляется каждые 5 секунд. Нажмите «Присоединиться», чтобы занять свободное место.</p>
      </header>

      {error && <div className="pvp-lobby-error" role="alert">{error}</div>}
      {notice && <p className="pvp-lobby-notice" role="status">{notice}</p>}

      <div className="pvp-lobby-list">
        {rooms.length === 0 && (
          <p className="pvp-lobby-empty">Открытых комнат нет. Начните «Быстрый матч» - комната создастся автоматически.</p>
        )}
        {rooms.map((room) => (
          <article key={room.game_id} className="pvp-lobby-card">
            <div className="pvp-lobby-room-info">
              <strong className="pvp-lobby-host">{room.host_name || "Игрок"}</strong>
              <span className="pvp-lobby-elo">{room.host_elo == null ? "Рейтинг не указан" : `${room.host_elo} ELO`}</span>
              <span className="pvp-lobby-tc">{room.time_control / 60}+{room.increment}</span>
            </div>
            <span className="pvp-lobby-waiting">{waitingLabel(room.waiting_seconds)}</span>
            <button type="button" className="pvp-lobby-join" onClick={() => void joinRoom(room.game_id)}
              disabled={!user || loading}>
              Присоединиться
            </button>
          </article>
        ))}
      </div>

      <div className="pvp-lobby-actions">
        <button type="button" className="pvp-lobby-quick" onClick={() => void quickMatch()} disabled={!user || loading}>
          {loading ? "Подбираем соперника…" : "Быстрый матч"}
        </button>
        {!user && <p className="pvp-lobby-login-note">Чтобы играть, <button type="button" onClick={onRegister}>войдите в аккаунт</button>.</p>}
      </div>
    </section>
  );
}
