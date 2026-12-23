import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Chess } from "chess.js";
import { Link, useParams, useSearchParams } from "react-router-dom";
import {
  fetchGameMistake, fetchGameMistakes, submitGameMistakeAttempt,
  fetchMistakeRecoveryStatus, startMistakeRecovery, importLocalMistakeGames,
  getStoredUser,
} from "../api.js";
import { getLocalBotGames } from "../localBotGames.js";
import MiniBoard from "./MiniBoard.jsx";
import { GameArchive } from "./GameReviewPage.jsx";
import "./GameMistakesPage.css";

const TOPICS = {
  tactics: "Тактика", "king-safety": "Безопасность короля", endgames: "Эндшпиль",
  openings: "Дебют", middlegame: "Миттельшпиль", pieces: "Шахматная азбука",
};
const STATES = { new: "Не разобрано", in_progress: "В работе", solved: "Исправлено" };
const QUALITY = {
  best: "Лучший", excellent: "Отличный", good: "Хороший",
  inaccuracy: "Неточность", mistake: "Ошибка", blunder: "Зевок",
};
const LIMIT = 18;

function formatCp(cp, mate = null) {
  if (mate != null) return "Матовая оценка";
  if (cp == null || !Number.isFinite(Number(cp))) return "—";
  const value = Number(cp) / 100;
  return `${value >= 0 ? "+" : ""}${value.toFixed(2)}`;
}

function errorText(err) {
  const raw = err?.response?.data?.detail || err?.message || "Не удалось выполнить запрос";
  return typeof raw === "string" ? raw : "Некорректный ответ сервера";
}

function gameDate(value) {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "Дата неизвестна" :
    new Intl.DateTimeFormat("ru-RU", { dateStyle: "medium" }).format(date);
}

function prepareLocalGames(userId) {
  return getLocalBotGames(userId).map((stored) => {
    try {
      const chess = new Chess();
      chess.loadPgn(stored.pgn);
      const moves = chess.history({ verbose: true }).map((move) =>
        `${move.from}${move.to}${move.promotion || ""}`);
      if (moves.length < 2) return null;
      return {
        client_game_id: String(stored.id), moves,
        player_color: stored.playerColor === "b" ? "b" : "w",
        elo: Number.isInteger(Number(stored.elo)) ? Number(stored.elo) : null,
        result: ["1-0", "0-1", "1/2-1/2"].includes(stored.result) ? stored.result : "*",
        played_at: stored.playedAt || null,
      };
    } catch { return null; }
  }).filter(Boolean).slice(0, 30);
}

export default function GameMistakesPage() {
  const { mistakeId } = useParams();
  const [searchParams, setSearchParams] = useSearchParams();
  const tab = mistakeId ? "mistakes" : searchParams.get("tab") === "history" ? "history" : "mistakes";
  const isHistory = !mistakeId && tab === "history";
  const [items, setItems] = useState([]);
  const [total, setTotal] = useState(0);
  const status = searchParams.get("status");
  const filter = ["new", "in_progress", "solved"].includes(status) ? status : "";
  const number = Number(searchParams.get("page"));
  const page = Number.isSafeInteger(number * LIMIT) && Number.isInteger(number) && number > 0 ? number - 1 : 0;
  function listParams(nextFilter, nextPage) {
    const params = new URLSearchParams();
    if (nextFilter) params.set("status", nextFilter);
    if (nextPage) params.set("page", String(nextPage + 1));
    return params;
  }
  const query = listParams(filter, page).toString();
  const suffix = query ? `?${query}` : "";
  const [entry, setEntry] = useState(null);
  const [overview, setOverview] = useState(null);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const listLoadedRef = useRef(false);
  const listRequestRef = useRef(0);
  const [syncBusy, setSyncBusy] = useState(false);
  const [busy, setBusy] = useState(false);
  const [promotion, setPromotion] = useState("q");
  const [showFen, setShowFen] = useState(null);
  const [result, setResult] = useState(null);
  const [hintShown, setHintShown] = useState(false);
  const [previewBest, setPreviewBest] = useState(false);
  const userId = Number(getStoredUser()?.id);
  const localGames = useMemo(() => prepareLocalGames(userId), [userId]);
  const anonymousGames = useMemo(() => prepareLocalGames(null), []);

  const refresh = useCallback(async () => {
    if (mistakeId) {
      const data = await fetchGameMistake(mistakeId);
      setEntry(data);
      return;
    }
    if (tab === "history") return;
    const requestId = ++listRequestRef.current;
    const [mistakes, counts] = await Promise.all([
      fetchGameMistakes({ status: filter || undefined, offset: page * LIMIT, limit: LIMIT }),
      fetchMistakeRecoveryStatus(),
    ]);
    if (requestId !== listRequestRef.current) return;
    setItems(mistakes.items || []);
    setTotal(mistakes.total || 0);
    setOverview(counts);
  }, [mistakeId, filter, page, tab]);

  useEffect(() => {
    let alive = true;
    setError("");
    if (mistakeId) {
      setLoading(true);
      setRefreshing(false);
      setResult(null); setHintShown(false); setShowFen(null); setPreviewBest(false); setEntry(null);
      fetchGameMistake(mistakeId).then((data) => {
        if (alive) setEntry(data);
      }).catch((err) => { if (alive) setError(errorText(err)); })
        .finally(() => { if (alive) setLoading(false); });
    } else if (isHistory) {
      setLoading(false);
      setRefreshing(false);
    } else {
      // При смене фильтра или страницы не размонтируем список: иначе
      // страница схлопывается и браузер сбрасывает прокрутку наверх.
      if (!listLoadedRef.current) setLoading(true);
      else setRefreshing(true);
      refresh()
        .catch((err) => { if (alive) setError(errorText(err)); })
        .finally(() => {
          if (!alive) return;
          listLoadedRef.current = true;
          setLoading(false);
          setRefreshing(false);
        });
    }
    return () => {
      alive = false;
      listRequestRef.current += 1;
    };
  }, [refresh, mistakeId, isHistory]);

  const jobState = overview?.job?.state;
  const jobRunning = jobState === "scheduled" || jobState === "running";
  useEffect(() => {
    if (mistakeId || isHistory || !jobRunning) return undefined;
    const poll = window.setInterval(() => {
      refresh().then(() => window.dispatchEvent(new Event("sfedu-progress-updated")))
        .catch((err) => setError(errorText(err)));
    }, 4500);
    return () => window.clearInterval(poll);
  }, [mistakeId, isHistory, jobRunning, refresh]);

  async function recover(kind) {
    if (syncBusy || jobRunning) return;
    setSyncBusy(true); setError(""); setNotice("");
    try {
      if (kind === "anonymous" && !window.confirm(
        "Перенести партии, сыгранные без входа, в текущий аккаунт? Они станут частью вашей личной статистики."
      )) return;
      const response = kind === "local"
        ? await importLocalMistakeGames(localGames)
        : kind === "anonymous"
          ? await importLocalMistakeGames(anonymousGames)
          : await startMistakeRecovery();
      setNotice(response.message || "Обработка архива запущена");
      await refresh();
    } catch (err) { setError(errorText(err)); }
    finally { setSyncBusy(false); }
  }

  const fen = entry?.fen_before;
  const bestFen = useMemo(() => {
    if (!fen || !result?.best_move_uci) return null;
    try {
      const chess = new Chess(fen);
      const uci = result.best_move_uci;
      const made = chess.move({
        from: uci.slice(0, 2), to: uci.slice(2, 4),
        ...(uci.length === 5 ? { promotion: uci[4] } : {}),
      });
      return made ? chess.fen() : null;
    } catch { return null; }
  }, [fen, result?.best_move_uci]);
  const canShowBest = Boolean(result && (hintShown || result.attempted_uci === result.best_move_uci));
  const boardFen = previewBest && canShowBest && bestFen ? bestFen : showFen || fen;
  const boardRef = useRef(null);
  const [boardWidth, setBoardWidth] = useState(0);
  useEffect(() => {
    if (!boardRef.current) return;
    const observer = new ResizeObserver(([box]) => setBoardWidth(Math.floor(box.contentRect.width)));
    observer.observe(boardRef.current);
    return () => observer.disconnect();
  }, [entry?.id, loading]);

  const showingBest = previewBest && canShowBest;
  const move = showingBest ? result.best_move_uci : result?.attempted_uci ?? entry?.played_move_uci;
  const arrow = useMemo(() => {
    if (!/^[a-h][1-8][a-h][1-8][qrbn]?$/.test(move)) return [];
    return [{ from: move.slice(0, 2), to: move.slice(2, 4), color: result ? undefined : "#c42e28" }];
  }, [move, result]);

  async function tryMove(from, to) {
    if (!entry || busy || showFen || previewBest) return false;
    let uci;
    try {
      const game = new Chess(entry.fen_before);
      const piece = game.get(from);
      if (!piece || piece.color !== entry.player_color) return false;
      const needsPromotion = piece.type === "p" && (to[1] === "1" || to[1] === "8");
      const made = game.move({ from, to, ...(needsPromotion ? { promotion } : {}) });
      if (!made) return false;
      uci = `${made.from}${made.to}${made.promotion || ""}`;
    } catch { return false; }
    setBusy(true); setError(""); setPreviewBest(false);
    try {
      const attempt = await submitGameMistakeAttempt(entry.id, { uci, hint_used: hintShown });
      setResult(attempt);
      const game = new Chess(entry.fen_before);
      game.move({ from, to, promotion });
      setShowFen(game.fen());
      setEntry((old) => old ? { ...old, status: attempt.status } : old);
      fetchGameMistake(entry.id).then(setEntry).catch(() => {});
      window.dispatchEvent(new Event("sfedu-progress-updated"));
    } catch (err) { setError(errorText(err)); }
    finally { setBusy(false); }
    return false;
  }

  const allCount = overview?.saved_mistakes ?? total;
  const solvedCount = overview?.solved_mistakes ?? items.filter((m) => m.status === "solved").length;
  const blundersCount = overview?.blunders ?? items.filter((m) => m.classification === "blunder").length;
  const remainingCount = overview?.remaining_mistakes ?? (allCount - solvedCount);

  return (
    <main className="game-mistakes-page">
      <div className="game-mistakes-container">
        <header className="game-mistakes-hero">
          <div className="game-mistakes-hero-content">

            <h1>Разбор <em>партий</em></h1>

            {mistakeId && (
              <div className="game-mistakes-hero-actions">
                <Link className="gm-btn gm-btn-primary" to={`/mistakes${suffix}`}>← К списку ошибок</Link>
              </div>
            )}
          </div>
          <div className="game-mistakes-hero-art" aria-hidden="true"><span>♞</span></div>
        </header>

        {!mistakeId && (
          <nav className="game-mistakes-tabs" aria-label="Разделы разбора">
            <Link
              to="/mistakes"
              className={tab === "mistakes" ? "is-active" : ""}
              aria-current={tab === "mistakes" ? "page" : undefined}
            >
              Мои ошибки
            </Link>
            <Link
              to="/mistakes?tab=history"
              className={tab === "history" ? "is-active" : ""}
              aria-current={tab === "history" ? "page" : undefined}
            >
              {isHistory ? <h2>История партий</h2> : "История партий"}
            </Link>
          </nav>
        )}

        {!isHistory && error && <div className="game-mistakes-alert" role="alert"><span>!</span>{error}</div>}
        {!isHistory && notice && <div className="game-mistakes-notice" role="status">{notice}</div>}
        {!isHistory && loading && (
          <div className="game-mistakes-loading" role="status">
            {mistakeId ? "Загружаем позицию…" : "Загружаем шахматный архив…"}
          </div>
        )}

        {isHistory && (
          <section className="game-mistakes-history" aria-label="Архив">
            <GameArchive />
          </section>
        )}

        {!mistakeId && !isHistory && !loading && <>
          {allCount === 0 && overview?.server_games === 0 && !localGames.length && !anonymousGames.length && !jobRunning ? (
            <section className="archive-start game-mistakes-empty">
              <h2>Разбери первую партию</h2>
              <p>Здесь можно переиграть позиции, в которых ты ошибся. Подойдёт и партия из твоего архива.</p>
              <Link className="gm-btn gm-btn-primary" to="/play">Играть с ботом</Link>
              <Link className="gm-btn gm-btn-outline" to="/mistakes?tab=history">Открыть историю партий</Link>
            </section>
          ) : <>
          <section className="game-mistakes-kpis" aria-label="Статистика ошибок">
            <div className="gm-kpi"><span className="gm-kpi-icon" aria-hidden="true">♟</span><span className="gm-kpi-name">Всего ошибок</span><strong>{allCount}</strong><small>Сохранены для разбора</small></div>
            <div className="gm-kpi"><span className="gm-kpi-icon gm-kpi-icon--danger" aria-hidden="true">!</span><span className="gm-kpi-name">Зевки</span><strong>{blundersCount}</strong><small>Серьёзные ошибки</small></div>
            <div className="gm-kpi"><span className="gm-kpi-icon gm-kpi-icon--amber" aria-hidden="true">↻</span><span className="gm-kpi-name">Ждут исправления</span><strong>{remainingCount}</strong><small>Позиции для практики</small></div>
            <div className="gm-kpi"><span className="gm-kpi-icon gm-kpi-icon--success" aria-hidden="true">✓</span><span className="gm-kpi-name">Исправлено</span><strong>{solvedCount}</strong><small>Без подсказки</small></div>
          </section>

          <section className="game-mistakes-recovery" aria-label="Восстановление старых партий">
            <div className="gm-recovery-icon" aria-hidden="true">♜</div>
            <div className="gm-recovery-copy">
              <h2>{allCount > 0 ? "Проверить старые партии" : "Партии есть, а ошибок нет?"}</h2>
              <p>Ранее сыгранные партии не переносились автоматически. Восстанови ошибки из базы и из архива этого браузера.</p>
              <div className="gm-recovery-stats">
                <span><b>{overview?.server_games ?? "—"}</b> партий на сервере</span>
                <span><b>{overview?.unscored_games ?? "—"}</b> без оценки Stockfish</span>
                <span><b>{localGames.length}</b> на этом устройстве</span>
                {anonymousGames.length > 0 && <span><b>{anonymousGames.length}</b> без авторизации</span>}
              </div>
              {jobRunning && <p className="gm-recovery-status" role="status"><span className="gm-spinner"/> {overview?.job?.message || "Идёт обработка…"} · обработано: {overview?.job?.processed || 0}</p>}
              {jobState === "finished" && <p className="gm-recovery-status">{overview.job.message} Новых ошибок: {overview.job.added || 0}.</p>}
            </div>
            <div className="gm-recovery-actions">
              <button type="button" className="gm-btn gm-btn-primary" onClick={() => recover("server")} disabled={syncBusy || jobRunning || !overview?.server_games}>
                {syncBusy || jobRunning ? "Обработка…" : "Проверить серверный архив"}
              </button>
              <button type="button" className="gm-btn gm-btn-outline" onClick={() => recover("local")} disabled={syncBusy || jobRunning || localGames.length === 0}>
                Импортировать с устройства {localGames.length ? `(${localGames.length})` : ""}
              </button>
              {anonymousGames.length > 0 && <button type="button" className="gm-btn gm-btn-quiet" onClick={() => recover("anonymous")} disabled={syncBusy || jobRunning}>
                Привязать анонимные партии ({anonymousGames.length})
              </button>}
            </div>
          </section>

          <section
            className={`game-mistakes-library${refreshing ? " is-refreshing" : ""}`}
            aria-busy={refreshing || undefined}
          >
            <div className="gm-library-top">
              <div><p className="game-mistakes-eyebrow">ТРЕНАЖЁР</p><h2>Сохранённые позиции</h2></div>
              <div className="gm-filter" role="group" aria-label="Фильтр по статусу">
                {[["", "Все"], ["new", "Не разобрано"], ["in_progress", "В работе"], ["solved", "Исправлено"]].map(([value, name]) =>
                  <button
                    type="button"
                    key={value}
                    className={filter === value ? "is-active" : ""}
                    aria-pressed={filter === value}
                    onClick={() => { setSearchParams(listParams(value, 0), { replace: true }); }}
                  >
                    {name}
                  </button>
                )}
              </div>
            </div>
            {!items.length ? <div className="game-mistakes-empty">
              <div className="gm-empty-illustration" aria-hidden="true"><span>♙</span><i/><b>?</b></div>
              <h3>{allCount && filter ? "По этому фильтру позиций нет" : "Здесь появятся твои позиции"}</h3>
              <p>{allCount && filter
                ? "Выбери другой статус, чтобы увидеть сохранённые ошибки."
                : overview?.server_games || localGames.length || anonymousGames.length
                  ? "Найден архив партий. Нажми «Проверить серверный архив» или «Импортировать с устройства» выше, чтобы восстановить ошибки."
                  : "Сыграй партию под своим аккаунтом. Если партии уже были, проверь, что ты вошёл в тот же аккаунт и используешь прежний браузер."}</p>
              <Link to="/mistakes?tab=history" className="gm-btn gm-btn-quiet">Открыть историю партий ↗</Link>
            </div> : <div className="game-mistakes-grid">
              {items.map((item) => <Link className="game-mistakes-card" key={item.id} to={`/mistakes/${item.id}${suffix}`}>
                <div className="gm-card-top"><span className={`gm-severity ${item.classification === "blunder" ? "gm-severity-blunder" : ""}`}>{item.classification === "blunder" ? "?? ЗЕВОК" : "? ОШИБКА"}</span><span className={`gm-status gm-status-${item.status}`}>{STATES[item.status] || item.status}</span></div>
                <div className="gm-move-symbol" aria-hidden="true">{item.player_color === "w" ? "♘" : "♞"}</div>
                <strong>Ход {Math.ceil(item.ply / 2)}{item.player_color === "b" ? "…" : "."} {item.played_move_san || item.played_move_uci}</strong>
                <div className="gm-card-meta"><span>{TOPICS[item.topic_slug] || "Тема не определена"}</span><time dateTime={item.created_at || undefined}>{gameDate(item.created_at)}</time></div>
                <div className="gm-card-bottom">Разобрать позицию <span aria-hidden="true">↗</span></div>
              </Link>)}
            </div>}
            {total > LIMIT && <nav className="game-mistakes-pagination" aria-label="Страницы ошибок">
              <button disabled={page === 0} onClick={() => setSearchParams(listParams(filter, page - 1))}>← Назад</button>
              <span>{page + 1} / {Math.ceil(total / LIMIT)}</span>
              <button disabled={(page + 1) * LIMIT >= total} onClick={() => setSearchParams(listParams(filter, page + 1))}>Далее →</button>
            </nav>}
          </section>
          </>}
        </>}

        {mistakeId && !isHistory && !loading && entry && <section className="game-mistakes-detail">
          <div className="game-mistakes-board-col">
            <div className="gm-panel-heading"><span>ПРАКТИЧЕСКАЯ ПОЗИЦИЯ</span><b>Ход за {entry.player_color === "w" ? "белых" : "чёрных"}</b></div>
            <div className="game-mistakes-board" ref={boardRef}>
              {boardWidth > 0 && <MiniBoard fen={boardFen} width={boardWidth}
                orientation={entry.player_color === "w" ? "white" : "black"}
                arePiecesDraggable={!busy && !showFen && !previewBest} onPieceDrop={tryMove} arrows={arrow}/>}
            </div>
            <p>{showingBest ? "Лучший ход" : result ? "Ваш вариант" : arrow.length ? "Красная стрелка показывает ход из партии. Найдите продолжение сильнее" : "Найдите лучший ход"}</p>
            <label className="game-mistakes-promotion">Превращение пешки
              <select value={promotion} onChange={(event) => setPromotion(event.target.value)} disabled={busy}>
                <option value="q">Ферзь</option><option value="r">Ладья</option><option value="b">Слон</option><option value="n">Конь</option>
              </select>
            </label>
            {showFen && <button className="gm-btn gm-btn-primary" onClick={() => { setShowFen(null); setResult(null); setPreviewBest(false); }}>Попробовать ещё раз ↻</button>}
            {busy && <p role="status">Stockfish оценивает ход…</p>}
          </div>
          <div className="game-mistakes-info">
            <div className="gm-detail-label">РАБОТА НАД ОШИБКОЙ</div>
            <h2>{entry.classification === "blunder" ? "Зевок в партии" : "Ошибка в партии"}</h2>
            <div className="gm-detail-move"><span>В партии сыграно</span><strong>{entry.played_move_san || entry.played_move_uci}</strong><span className={`gm-status gm-status-${entry.status}`}>{STATES[entry.status]}</span></div>
            <div className="gm-detail-vals"><div><small>До ошибки</small><strong>{formatCp(entry.eval_before_cp == null ? null : entry.eval_before_cp * (entry.player_color === "w" ? 1 : -1))}</strong></div><div><small>После ошибки</small><strong>{formatCp(entry.eval_after_cp == null ? null : entry.eval_after_cp * (entry.player_color === "w" ? 1 : -1))}</strong></div></div>
            <p className="gm-detail-explainer">Оценка в пешках с точки зрения игрока. Тема: <b>{TOPICS[entry.topic_slug] || "пока не определена"}</b>.</p>
            <Link to={`/review/game/server-${entry.game_id}${suffix}`} className="gm-detail-link">↗ Посмотреть исходную партию</Link>
            {result && <div className={`game-mistakes-result ${result.successful ? "gm-result-success" : "gm-result-retry"}`} role="status">
              <h3>{result.successful ? "Позиция исправлена" : "Можно найти ход сильнее"}</h3>
              <p>Твой ход: <strong>{result.attempted_san}</strong> · {QUALITY[result.classification]} · точность {result.score}%</p>
              <p>Новая оценка: <strong>{formatCp(result.eval_player_cp, result.mate)}</strong> · потеря относительно лучшего: {(result.loss_vs_best / 100).toFixed(2)} пешки.</p>
              {!hintShown ? <button className="gm-btn gm-btn-quiet" onClick={() => setHintShown(true)}>Показать лучший ход и объяснение (подсказка)</button>
                : <p>Рекомендация Stockfish: <strong>{result.best_move_san}</strong>, оценка {formatCp(result.best_eval_player_cp, result.best_mate)}. После подсказки следующие попытки не считаются самостоятельными.</p>}
            </div>}
            {result && canShowBest && result.human_explanation && <section className="gm-coach" aria-label="Объяснение хода простыми словами">
              <div className="gm-coach-eyebrow"><span aria-hidden="true">♙</span> ТРЕНЕР ОБЪЯСНЯЕТ</div>
              <h3>{result.human_explanation.title}</h3>
              <p className="gm-coach-main">{result.human_explanation.summary}</p>
              {result.human_explanation.facts?.length > 0 && <div className="gm-coach-facts">
                {result.human_explanation.facts.map((fact, index) => <p key={index}>{fact}</p>)}
              </div>}
              {result.human_explanation.comparison && <div className="gm-coach-contrast">
                <strong>А что с другим ходом?</strong>
                <p>{result.human_explanation.comparison}</p>
              </div>}
              <p className="gm-coach-tip"><strong>Запомни:</strong> {result.human_explanation.tip}</p>
              {bestFen && <button type="button" className="gm-btn gm-btn-outline gm-coach-preview"
                onClick={() => setPreviewBest((value) => !value)}>
                {previewBest ? "← Вернуть мой ход на доску" : `▶ Показать ${result.best_move_san} на доске`}
              </button>}
              <small>{result.human_explanation.basis}</small>
            </section>}
            {entry.attempts?.length > 0 && <div className="game-mistakes-attempts"><h3>История попыток</h3>
              <ul>{entry.attempts.slice(-10).reverse().map((attempt) =>
                <li key={attempt.id}><span>{attempt.attempted_san}</span><span>{attempt.score}%</span><span>{attempt.successful ? "Исправлено" : "Не исправлено"}</span></li>)}</ul>
            </div>}
          </div>
        </section>}
      </div>
    </main>
  );
}
