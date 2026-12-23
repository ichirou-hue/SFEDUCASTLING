import { useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { Chess } from "chess.js";
import { bandTournamentApi, getAccessToken, getStoredUser } from "../api.js";
import { formatApiError } from "../apiErrors.js";
import { promotionColorForMove } from "../promotion.js";
import { playMoveSound } from "../moveSound.js";
import useBoardAnnotations from "../useBoardAnnotations.js";
import GameBoardSurface, { MOVE_ANIMATION_MS } from "./GameBoardSurface.jsx";
import PromotionDialog from "./PromotionDialog.jsx";
import "./BandTournament.css";

const opponents = ["Разведчик", "Тактик", "Стратег", "Чемпион"];
const figures = ["♞", "♝", "♜", "♛"];
const labels = {
  win: "Победа! Следующий соперник открыт.",
  loss: "Мат. Повтори этот этап, предыдущие победы сохранены.",
  draw: "Ничья. Чтобы пройти дальше, выиграй повторную партию.",
  resigned: "Ты сдался. Можно повторить этот этап.",
};

function FinalRequirements({ access, onRefresh, busy }) {
  const { modules, completed, total, wins, wins_required, elo, unlocked } = access;
  const waiting = wins === wins_required && !unlocked;
  const next = modules.find(m => !m.completed && m.tasks_total > 0);
  return <section className="bt-requirements" aria-label="Условия выхода в финал">
    <div className="bt-criteria">
      <strong>{unlocked ? "Финал открыт" : "До финала"} · {elo} Elo</strong>
      <span>Победы <b>{wins}/{wins_required}</b></span>
      {total > 0 && <span>Модули <b>{completed}/{total}</b></span>}
    </div>
    {total > 0 && <ul className="bt-modules">{modules.map(m => {
      const percent = m.tasks_total ? Math.floor(m.tasks_solved * 100 / m.tasks_total) : 0;
      const label = <>
        <span>{m.title}</span><b>{m.completed ? "✓ 100%" : m.tasks_total ? percent + "%" : "Нет заданий"}</b>
        <span className="bt-meter" aria-hidden="true"><i style={{ width: percent + "%" }} /></span>
        {m.tasks_total > 0 && <small>{m.tasks_solved} из {m.tasks_total} заданий</small>}
        {m.tasks_total > 0 && !m.completed && <small>К урокам →</small>}
      </>;
      return <li key={m.slug} className={m.completed ? "passed" : ""}>
        {m.tasks_total && !m.completed
          ? <Link to={"/training?module=" + encodeURIComponent(m.slug)}>{label}</Link>
          : <div>{label}</div>}
      </li>;
    })}</ul>}
    {modules.some(m => !m.tasks_total) &&
      <p role="status">Часть курса недоступна. Попроси администратора проверить загрузку заданий.</p>}
    {waiting && <div className="bt-study">
      <p>Заверши оставшиеся модули этой корзины. Все три победы сохранятся.</p>
      {next && <Link to={"/training?module=" + encodeURIComponent(next.slug)}>
        Продолжить обучение →
      </Link>}
      <button type="button" disabled={busy} onClick={onRefresh}>Обновить прогресс</button>
    </div>}
  </section>;
}

function Board({ game, lastMove, onMove, busy, flipped = false }) {
  const box = useRef(null);
  const id = useId();
  const [width, setWidth] = useState(0);
  const [from, select] = useState(null);
  const [cursor, setCursor] = useState(null);
  const [drag, setDrag] = useState(null);
  const [promotion, promote] = useState(null);
  const fen = game.fen();
  const { circles, toggleCircle, handleBoardMouseDown } = useBoardAnnotations({ fen });
  const blocked = busy || !onMove || game.turn() !== "w";
  const canPlay = !blocked && !promotion;

  useLayoutEffect(() => {
    const host = box.current;
    const measure = () => setWidth(Math.floor(host.getBoundingClientRect().width));
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(host);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    select(null);
    setDrag(null);
    setCursor(null);
    promote(null);
  }, [fen, busy, flipped]);

  function drop(origin, to) {
    if (!canPlay || !origin || !to || game.get(origin)?.color !== "w") return false;
    if (!game.moves({ square: origin, verbose: true }).some(move => move.to === to)) return false;
    select(null);
    const color = promotionColorForMove(game, origin, to);
    if (color) {
      promote({ color, uci: origin + to });
      return false;
    }
    onMove(origin + to);
    return true;
  }

  function click(square) {
    if (!canPlay) return;
    if (from && from !== square && game.get(square)?.color !== "w") {
      drop(from, square);
      return;
    }
    select(game.get(square)?.color === "w" && square !== from ? square : null);
  }

  // Стрелки перемещают курсор с учётом ориентации. Enter выбирает поле.
  function handleKey(event) {
    if (!canPlay || event.target !== box.current) return;
    const steps = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] };
    const square = cursor || "e2";
    if (event.key === "Escape") {
      select(null);
      setCursor(null);
    } else if (event.key === "Enter" || event.key === " ") {
      setCursor(square);
      click(square);
    } else if (Object.hasOwn(steps, event.key)) {
      const [x, y] = steps[event.key];
      const sign = flipped ? -1 : 1;
      const col = "abcdefgh".indexOf(square[0]) + x * sign;
      const row = Number(square[1]) + y * sign;
      if (col >= 0 && col < 8 && row >= 1 && row <= 8) setCursor("abcdefgh"[col] + row);
    } else return;
    event.preventDefault();
  }

  const source = drag?.square || from;
  const targets = source ? game.moves({ square: source, verbose: true }).map(m => m.to) : [];
  return <div ref={box} className="bt-board eval-board-surface" onMouseDown={handleBoardMouseDown}
    role="group" tabIndex={onMove ? 0 : undefined}
    aria-label="Шахматная доска. Стрелки перемещают курсор, Enter выбирает поле."
    onKeyDown={handleKey} onBlur={() => setCursor(null)} onPointerDown={() => setCursor(null)}
    onFocus={e => { if (canPlay && e.target.matches(":focus-visible")) setCursor("e2"); }}>
    {cursor && <span className="bt-sr" aria-live="polite">
      {cursor} {game.get(cursor)?.type || ""}{from === cursor ? ", выбрано" : ""}
    </span>}
    {width > 0 && <GameBoardSurface
      id={id} boardWidth={width} boardFlipped={flipped} fen={fen} game={game}
      lastMove={lastMove} cursor={cursor} selectedSquare={source} legalMovesForSelected={targets}
      circles={circles} dragFrom={drag}
      onPieceDrop={drop} onSquareClick={click} onSquareRightClick={toggleCircle}
      isDraggablePiece={({ piece }) => canPlay && piece?.[0] === "w"}
      onPieceDragBegin={(piece, square) => setDrag({ piece, square })}
      onPieceDragEnd={() => setDrag(null)}
    />}
    {promotion && !blocked && <PromotionDialog color={promotion.color}
      onCancel={() => promote(null)}
      onSelect={type => { promote(null); onMove(promotion.uci + type); }} />}
  </div>;
}

const animationDone = () => new Promise(resolve => setTimeout(resolve, MOVE_ANIMATION_MS + 45));

function updateProfile() {
  window.dispatchEvent(new Event("sfedu-progress-updated"));
  window.dispatchEvent(new Event("sfedu-assessment-updated"));
}

export default function BandTournament({ onRegister }) {
  const [state, setState] = useState(null);
  const [preview, setPreview] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [confirm, setConfirm] = useState(false);
  const [flipped, setFlipped] = useState(false);
  const uid = getStoredUser()?.id;
  const sequence = useRef(0);
  const inFlight = useRef(false);

  async function send(action = "status", uci) {
    if (inFlight.current) return;
    inFlight.current = true;
    const pending = ++sequence.current;
    const current = () => sequence.current === pending && uid === getStoredUser()?.id;
    setBusy(true);
    setError("");
    setConfirm(false);
    try {
      // Сервер возвращает сразу два полухода. Показываем их по очереди,
      // сохраняя исходную подтверждённую позицию на случай отказа.
      if (uci) {
        setPreview([...state.moves, uci]);
        playMoveSound();
      }
      const [data] = await Promise.all([
        bandTournamentApi[action](state?.version, uci),
        uci ? animationDone() : null,
      ]);
      if (!current()) return;
      if (uci && data.moves.length === state.moves.length + 2) {
        setPreview(data.moves);
        playMoveSound();
        await animationDone();
        if (!current()) return;
      }
      setState(data);
      if (action === "start" || (action !== "status" && !data.active)) updateProfile();
    } catch (e) {
      if (!current()) return;
      setPreview(null);
      if (action !== "status" && ([403, 409].includes(e.response?.status) || !e.response)) {
        // Ответ мог потеряться после записи в БД. Не повторяем POST автоматически.
        try {
          const latest = await bandTournamentApi.status();
          if (!current()) return;
          setState(latest);
          updateProfile();
          if (e.response?.status === 403) {
            setError(formatApiError(e.response.data?.detail));
            return;
          }
          setError(latest.version === state.version
            ? "Действие не подтверждено. Позиция обновлена, попробуй ещё раз."
            : "Партия изменилась. Загружена актуальная позиция.");
          return;
        } catch {
          if (!current()) return;
        }
      }
      setError(formatApiError(e.response?.data?.detail, "Не удалось связаться с сервером турнира."));
    } finally {
      if (sequence.current === pending) {
        inFlight.current = false;
        setPreview(null);
        setBusy(false);
      }
    }
  }

  useEffect(() => {
    setState(null);
    if (getAccessToken()) void send();
    return () => { sequence.current += 1; inFlight.current = false; };
  }, [uid]);

  // Ученик мог закончить курс в другой вкладке. Возвращаясь к турниру,
  // заново получаем условия с сервера, даже если версия партии та же.
  useEffect(() => {
    if (!state?.final_access) return;
    if (state.active && (state.stage !== state.final_access.wins_required || state.final_access.unlocked)) return;
    const refresh = () => { if (!document.hidden) void send(); };
    window.addEventListener("focus", refresh);
    document.addEventListener("visibilitychange", refresh);
    return () => {
      window.removeEventListener("focus", refresh);
      document.removeEventListener("visibilitychange", refresh);
    };
  }, [state, uid]);

  const history = useMemo(() => {
    const game = new Chess();
    const moves = [];
    let lastMove = null;
    for (const move of preview || state?.moves || []) {
      lastMove = game.move(move);
      moves.push(lastMove.san);
    }
    const text = moves.map((m, i) => i % 2 ? m : (1 + i / 2) + ". " + m).slice(-10).join(" ");
    return { game, lastMove, text, check: game.isCheck() };
  }, [preview, state?.moves]);

  if (!getAccessToken()) return <section className="bt-root">
    <div className="bt-panel">
      <h1>Турнир за повышение</h1>
      <p>Начни с рейтинга 500. Победи трёх соперников и пройди модули корзины, чтобы выйти в финал.</p>
      <button type="button" className="bt-action" onClick={onRegister}>Создать аккаунт</button>
    </div>
  </section>;
  const level = state?.opponent_elo ?? state?.levels[state.stage];
  const access = state?.final_access;
  const atFinal = Boolean(state?.levels.length && state.stage === state.levels.length - 1);
  const blocked = atFinal && !access?.unlocked;
  const playing = state?.active && !blocked;
  const last = state?.last_result;
  const title = state?.complete ? "Высший уровень открыт" : "Турнир за повышение";
  return <section className="bt-root" aria-busy={busy}>
    {error && <div className="bt-error" role="alert">{error}
      <button type="button" onClick={() => send()} disabled={busy}>Обновить</button></div>}
    {!state && !error && <p role="status">Загружаем турнир…</p>}
    {state && <>
      <header className="bt-head">
        <div><div className="bt-kicker">{state.name} ({state.band} из {state.thresholds.length})</div>
          <h1>{title}</h1></div>
        <div className="bt-rating"><span>Твой рейтинг</span><strong>{state.rating}</strong></div>
      </header>
      {!state.active && last && <p className="bt-notice" role="status">
        {last === "promoted" ? `Финал выигран! Открыт уровень «${state.name}». Рейтинг — ${state.rating}.` : last === "win" && blocked ? "Третья победа! До финала осталось закончить обучение." : labels[last]}
      </p>}
      {state.active && blocked && <p className="bt-notice" role="status">
        Финальная партия приостановлена. После обучения продолжишь с сохранённой позиции.
      </p>}
      {last && !state.active && state.moves.length > 0 && (
        <details className="bt-last" key={state.version}>
          <summary>Последняя позиция · бот {state.last_level}</summary>
          <Board game={history.game} lastMove={history.lastMove} busy flipped={flipped} />
          <p>{history.text}</p>
        </details>
      )}
      {state.complete ? <div className="bt-victory"><span>♛</span><h2>Высшая корзина</h2>
        <p>Твой уровень — «Продвинутый».</p></div> :
        <div className={"bt-layout" + (playing ? " playing" : "")}>
          {playing && <Board game={history.game} lastMove={history.lastMove}
            busy={busy || confirm} flipped={flipped} onMove={uci => send("move", uci)} />}
          <div className="bt-panel">
            <div className="bt-target">
              <div><div className="bt-kicker">Цель · {state.next_name}</div>
                <strong>{state.levels.at(-1)} <span>Elo</span></strong></div>
              <span>{state.stage} из {state.levels.length} побед</span>
            </div>
            <ol className="bt-list">{state.levels.map((rating, i) => {
              const done = i < state.stage, current = i === state.stage;
              return <li key={rating} aria-current={current ? "step" : undefined}
                className={done ? "done" : current && !blocked ? "current" : "locked"}>
                <span className="bt-figure" aria-hidden="true">{figures[i]}</span>
                <div><small>{i === state.levels.length - 1 ? "Финал" : "Этап " + (i + 1)}</small>
                  <strong>{opponents[i]} {current ? level : rating} Elo</strong></div>
                <span>{done ? "✓ Победа" : current && blocked ? "Нужно обучение" : current ? (playing ? "Maia3" : "Твой матч") : "Закрыто"}</span>
              </li>;
            })}</ol>
            {!playing && !blocked && <button type="button" className="bt-action" disabled={busy} onClick={() => send("start")}>
                {["draw", "loss", "resigned"].includes(last) ? "Реванш" : atFinal ? "Играть в финале" : "Играть"} против бота {level} →</button>}
            {!playing && access && <FinalRequirements access={access} busy={busy} onRefresh={() => send()} />}
            {blocked ? (access ? null : <p role="alert">Обнови сервер для проверки допуска к финалу.</p>) : !playing ? <>
              <p>{atFinal ? "Победи чемпиона, чтобы перейти на следующий уровень."
                : access?.total ? "Играй и проходи модули в любом порядке. Для финала нужны три победы и все модули корзины."
                : "Победи соперников по порядку. После ничьей или поражения ты останешься на текущем этапе."}</p>

            </> : <>
              <div className="bt-opponent">
                <span>{state.stage === state.levels.length - 1 ? "Финал" : "Этап " + (state.stage + 1)} · {opponents[state.stage]}</span><strong>{level} Elo</strong>
              </div>
              <strong role="status">{busy
                ? (preview && history.game.turn() === "b" ? "Бот обдумывает ход…" : "Обновляем позицию…")
                : history.check ? "Шах! Твой ход" : "Твой ход · ты играешь белыми"}</strong>
              <p className="bt-history">{history.text || "Выбери фигуру и поле для хода."}</p>
              {confirm ? <div>Сдать партию? Этап можно переиграть.
                <div className="bt-controls"><button type="button" onClick={() => setConfirm(false)}>Продолжить</button>
                  <button type="button" onClick={() => send("resign")} disabled={busy}>Да, сдаться</button></div>
              </div> : <div className="bt-controls">
                <button type="button" onClick={() => setFlipped(v => !v)} disabled={busy}
                  aria-pressed={flipped} aria-label="Перевернуть доску">↺ Доска</button>
                <button type="button" className="bt-resign" onClick={() => setConfirm(true)} disabled={busy}>Сдаться</button>
              </div>}
            </>}
          </div>
        </div>}
      <nav className="bt-cups" aria-label="Рубежи турнира">
        {state.thresholds.map((r, i) =>
          <span key={r} aria-current={i + 1 === state.band ? "step" : undefined}
            className={i + 1 <= state.band ? "earned" : ""}>{r}</span>)}
      </nav>
    </>}
  </section>;
}
