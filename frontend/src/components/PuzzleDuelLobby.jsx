import { useCallback, useEffect, useRef, useState } from "react";
import { getDuelLobby } from "../duelApi.js";
import { DUEL_FORMAT_INFO, DUEL_FORMAT_IDS, normalizeDuelCode } from "../duelRoute.js";

const POLL_MS = 5000;

function waitingLabel(seconds) {
  const minutes = Math.max(0, Math.floor(Number(seconds || 0) / 60));
  return `ждёт ${minutes} мин`;
}

export default function PuzzleDuelLobby({
  user,
  format,
  onFormat,
  pending,
  onCreate,
  onJoin,
  onQuick,
  onRegister,
  active,
}) {
  const [code, setCode] = useState("");
  const [rooms, setRooms] = useState([]);
  const [lobbyError, setLobbyError] = useState("");
  const formatGroupRef = useRef(null);

  const onFormatKeyDown = (event, index) => {
    const keys = ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End"];
    if (!keys.includes(event.key)) return;
    event.preventDefault();
    let nextIndex = index;
    if (event.key === "ArrowRight" || event.key === "ArrowDown") {
      nextIndex = (index + 1) % DUEL_FORMAT_IDS.length;
    } else if (event.key === "ArrowLeft" || event.key === "ArrowUp") {
      nextIndex = (index - 1 + DUEL_FORMAT_IDS.length) % DUEL_FORMAT_IDS.length;
    } else if (event.key === "Home") {
      nextIndex = 0;
    } else if (event.key === "End") {
      nextIndex = DUEL_FORMAT_IDS.length - 1;
    }
    onFormat(DUEL_FORMAT_IDS[nextIndex]);
    window.requestAnimationFrame(() => {
      formatGroupRef.current?.querySelectorAll('[role="radio"]')[nextIndex]?.focus();
    });
  };

  const fetchRooms = useCallback(async () => {
    if (!user) return;
    try {
      const data = await getDuelLobby(format);
      setRooms(Array.isArray(data?.rooms) ? data.rooms : []);
      setLobbyError("");
    } catch (reason) {
      setLobbyError(reason.message || "Не удалось загрузить список дуэлей");
    }
  }, [format, user]);

  useEffect(() => {
    if (!user || !active) {
      setRooms([]);
      return undefined;
    }
    let cancelled = false;
    const load = async () => {
      if (cancelled) return;
      await fetchRooms();
    };
    void load();
    const timer = window.setInterval(() => void load(), POLL_MS);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [active, fetchRooms, user]);

  const info = DUEL_FORMAT_INFO[format] || DUEL_FORMAT_INFO.series;

  return (
    <div className="duel-lobby">
      <section className="duel-card duel-lobby-formats" aria-labelledby="duel-formats-title">
        <h2 id="duel-formats-title">Выберите формат дуэли</h2>
        <div className="duel-format-grid" role="radiogroup" aria-label="Формат дуэли" ref={formatGroupRef}>
          {DUEL_FORMAT_IDS.map((id, index) => {
            const item = DUEL_FORMAT_INFO[id];
            const selected = format === id;
            const titleId = `duel-format-${id}-title`;
            const summaryId = `duel-format-${id}-summary`;
            return (
              <button
                key={id}
                type="button"
                role="radio"
                aria-checked={selected}
                aria-labelledby={titleId}
                aria-describedby={summaryId}
                tabIndex={selected ? 0 : -1}
                className={`duel-format-card${selected ? " is-selected" : ""}`}
                onClick={() => onFormat(id)}
                onKeyDown={(event) => onFormatKeyDown(event, index)}
              >
                <span className="duel-format-top">
                  <b id={titleId}>{item.title}</b>
                  <span className="duel-format-badge">{item.badge}</span>
                </span>
                <span className="duel-format-summary" id={summaryId}>{item.summary}</span>
                <span className="duel-format-rules">
                  {item.rules.map((rule) => <span key={rule}>· {rule}</span>)}
                </span>
              </button>
            );
          })}
        </div>
        <p className="duel-lobby-selected">Выбран формат: <b>{info.title}</b>. {info.summary}</p>
      </section>

      <section className="duel-card duel-lobby-start" aria-labelledby="duel-start-title">
        <h2 id="duel-start-title">Сыграть дуэль</h2>
        <div className="duel-lobby-actions">
          <div className="duel-lobby-action">
            <h3>Создать комнату</h3>
            <p>Получите код из 5 знаков, ссылку и QR для друга.</p>
            <button type="button" className="duel-primary" disabled={pending} onClick={() => onCreate(format)}>
              Создать комнату
            </button>
          </div>
          <div className="duel-lobby-action">
            <h3>Быстрый подбор</h3>
            <p>Сервер найдёт соперника в выбранном формате или создаст новую комнату.</p>
            <button type="button" className="duel-primary" disabled={pending} onClick={() => onQuick(format)}>
              {pending ? "Подбираем соперника…" : "Быстрый подбор"}
            </button>
          </div>
          <form
            className="duel-lobby-action duel-join-form"
            onSubmit={(event) => {
              event.preventDefault();
              onJoin(code);
            }}
          >
            <h3>Войти по коду</h3>
            <p>Есть код из 5 знаков от друга? Введите его здесь.</p>
            <label htmlFor="duel-code">Код комнаты</label>
            <div className="duel-enter">
              <input
                id="duel-code"
                value={code}
                autoComplete="off"
                autoCapitalize="characters"
                spellCheck={false}
                placeholder="AAAAA"
                onChange={(event) => setCode(normalizeDuelCode(event.target.value))}
              />
              <button type="submit" className="duel-secondary" disabled={pending || code.length !== 5}>
                Войти по коду
              </button>
            </div>
          </form>
        </div>
        {!user && (
          <p className="duel-login-note">
            Чтобы создать комнату, войти по коду или запустить подбор,{" "}
            <button type="button" onClick={onRegister}>войдите в аккаунт</button>.
          </p>
        )}
      </section>

      <section className="duel-card duel-lobby-rooms" aria-labelledby="duel-rooms-title">
        <div className="duel-lobby-rooms-head">
          <h2 id="duel-rooms-title">Открытые дуэли</h2>
          <span className="duel-lobby-format-tag">{info.title} · обновляется раз в 5 секунд</span>
        </div>
        {lobbyError && <div className="duel-inline-error" role="alert">{lobbyError}</div>}
        {!user ? (
          <p className="duel-lobby-empty">Войдите в аккаунт, чтобы увидеть открытые дуэли и присоединиться.</p>
        ) : lobbyError ? null : rooms.length === 0 ? (
          <p className="duel-lobby-empty">Открытых дуэлей в этом формате пока нет. Создайте комнату или нажмите «Быстрый подбор».</p>
        ) : (
          <ul className="duel-rooms-list">
            {rooms.map((room) => (
              <li key={room.game_id} className="duel-room-row">
                <span className="duel-room-host">
                  <b title={room.host_name || "Игрок"}>{room.host_name || "Игрок"}</b>
                  <small>{room.host_elo == null ? "Рейтинг не указан" : `${room.host_elo} ELO`}</small>
                </span>
                <span className="duel-room-code">{room.game_id}</span>
                <span className="duel-room-waiting">{waitingLabel(room.waiting_seconds)}</span>
                <button
                  type="button"
                  className="duel-secondary"
                  disabled={!user || pending}
                  onClick={() => onJoin(room.game_id)}
                >
                  Присоединиться
                </button>
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  );
}
