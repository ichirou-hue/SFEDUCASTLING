import { useCallback, useEffect, useRef, useState } from "react";
import { getDuelLobby } from "../duelApi.js";
import { DUEL_FORMAT_INFO, DUEL_FORMAT_IDS, normalizeDuelCode } from "../duelRoute.js";

const POLL_MS = 5000;

function waitingLabel(seconds) {
  const minutes = Math.max(0, Math.floor(Number(seconds || 0) / 60));
  return `ждёт ${minutes} мин`;
}

function roomsPerPage() {
  if (window.matchMedia("(max-width: 760px)").matches) {
    return window.matchMedia("(max-height: 620px)").matches ? 1 : 2;
  }
  return 4;
}

function RulesModal({ onClose }) {
  const closeRef = useRef(null);

  useEffect(() => {
    closeRef.current?.focus();
    const onKeyDown = (event) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onClose]);

  return (
    <div
      className="duel-modal-backdrop"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <section className="duel-modal-card" role="dialog" aria-modal="true" aria-label="Правила форматов дуэли">
        <h2>Правила форматов</h2>
        <div className="duel-modal-formats">
          {DUEL_FORMAT_IDS.map((id) => {
            const item = DUEL_FORMAT_INFO[id];
            return (
              <div key={id} className="duel-modal-format">
                <h3>{item.title}</h3>
                <span className="duel-format-badge">{item.badge}</span>
                <p>{item.summary}</p>
                <ul>
                  {item.rules.map((rule) => <li key={rule}>{rule}</li>)}
                </ul>
              </div>
            );
          })}
        </div>
        <button ref={closeRef} type="button" className="duel-primary" onClick={onClose}>Закрыть</button>
      </section>
    </div>
  );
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
  const [view, setView] = useState("play");
  const [roomPage, setRoomPage] = useState(0);
  const [pageSize, setPageSize] = useState(roomsPerPage);
  const [rulesOpen, setRulesOpen] = useState(false);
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

  useEffect(() => {
    const update = () => setPageSize(roomsPerPage());
    window.addEventListener("resize", update);
    return () => window.removeEventListener("resize", update);
  }, []);

  const pageCount = Math.max(1, Math.ceil(rooms.length / pageSize));
  const currentPage = Math.min(roomPage, pageCount - 1);
  const pageRooms = rooms.slice(currentPage * pageSize, (currentPage + 1) * pageSize);

  useEffect(() => {
    if (roomPage > pageCount - 1) setRoomPage(pageCount - 1);
  }, [pageCount, roomPage]);

  useEffect(() => {
    setRoomPage(0);
  }, [format]);

  const info = DUEL_FORMAT_INFO[format] || DUEL_FORMAT_INFO.series;

  return (
    <div className="duel-lobby">
      <section className="duel-card duel-lobby-card" aria-label="Лобби дуэли задач">
        <header className="duel-lobby-top">
          <div className="duel-lobby-views" role="tablist" aria-label="Разделы лобби дуэли">
            <button
              type="button"
              role="tab"
              aria-selected={view === "play"}
              className={`duel-lobby-view${view === "play" ? " is-active" : ""}`}
              onClick={() => setView("play")}
            >
              Играть
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={view === "rooms"}
              className={`duel-lobby-view${view === "rooms" ? " is-active" : ""}`}
              onClick={() => setView("rooms")}
            >
              Комнаты{rooms.length ? ` · ${rooms.length}` : ""}
            </button>
          </div>
          <button type="button" className="duel-text-button duel-rules-toggle" onClick={() => setRulesOpen(true)}>
            Правила форматов
          </button>
        </header>

        {view === "play" ? (
          <div className="duel-lobby-panel duel-lobby-play">
            <h2 id="duel-formats-title" className="duel-lobby-title">Выберите формат дуэли</h2>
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

            <div className="duel-lobby-actions-compact">
              <div className="duel-lobby-buttons">
                <button type="button" className="duel-primary" disabled={pending} onClick={() => onCreate(format)}>
                  Создать комнату
                </button>
                <button type="button" className="duel-secondary duel-quick" disabled={pending} onClick={() => onQuick(format)}>
                  {pending ? "Подбираем соперника…" : "Быстрый подбор"}
                </button>
              </div>
              <form
                className="duel-join-inline"
                onSubmit={(event) => {
                  event.preventDefault();
                  onJoin(code);
                }}
              >
                <label htmlFor="duel-code">Код от друга</label>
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
              {!user && (
                <p className="duel-login-note">
                  Чтобы создать комнату, войти по коду или запустить подбор,{" "}
                  <button type="button" onClick={onRegister}>войдите в аккаунт</button>.
                </p>
              )}
            </div>
          </div>
        ) : (
          <div className="duel-lobby-panel duel-lobby-rooms-panel">
            <div className="duel-lobby-rooms-head">
              <h2 id="duel-rooms-title">Открытые дуэли</h2>
              <div className="duel-format-pills" role="radiogroup" aria-label="Формат дуэли">
                {DUEL_FORMAT_IDS.map((id) => (
                  <button
                    key={id}
                    type="button"
                    role="radio"
                    aria-checked={format === id}
                    className={`duel-format-pill${format === id ? " is-active" : ""}`}
                    onClick={() => onFormat(id)}
                  >
                    {DUEL_FORMAT_INFO[id].title}
                  </button>
                ))}
              </div>
            </div>
            <p className="duel-lobby-format-tag">{info.title} · обновляется раз в 5 секунд</p>
            {!user ? (
              <p className="duel-lobby-empty">Войдите в аккаунт, чтобы увидеть открытые дуэли и присоединиться.</p>
            ) : rooms.length === 0 ? (
              <div className="duel-rooms-empty">
                <span className="duel-rooms-empty__icon" aria-hidden="true">♞</span>
                <strong>Пока нет открытых дуэлей</strong>
                <p>Создайте комнату или запустите быстрый подбор — соперник найдётся в выбранном формате.</p>
                <div className="duel-rooms-empty__actions">
                  <button type="button" className="duel-primary" disabled={pending} onClick={() => onCreate(format)}>
                    Создать комнату
                  </button>
                  <button type="button" className="duel-secondary" disabled={pending} onClick={() => onQuick(format)}>
                    Быстрый подбор
                  </button>
                </div>
              </div>
            ) : (
              <>
                <ul className="duel-rooms-list">
                  {pageRooms.map((room) => (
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
                {pageCount > 1 && (
                  <div className="duel-pager" aria-label="Страницы открытых дуэлей">
                    <button
                      type="button"
                      className="duel-secondary"
                      aria-label="Предыдущая страница"
                      disabled={currentPage === 0}
                      onClick={() => setRoomPage((value) => Math.max(0, value - 1))}
                    >
                      ‹
                    </button>
                    <span aria-live="polite">{currentPage + 1} / {pageCount}</span>
                    <button
                      type="button"
                      className="duel-secondary"
                      aria-label="Следующая страница"
                      disabled={currentPage >= pageCount - 1}
                      onClick={() => setRoomPage((value) => Math.min(pageCount - 1, value + 1))}
                    >
                      ›
                    </button>
                  </div>
                )}
              </>
            )}
          </div>
        )}

        {lobbyError && <div className="duel-inline-error" role="alert">{lobbyError}</div>}
      </section>
      {rulesOpen && <RulesModal onClose={() => setRulesOpen(false)} />}
    </div>
  );
}
