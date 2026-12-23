import { useState, useEffect, useRef } from "react";
import { Link } from "react-router-dom";
import { Chess } from "chess.js";
import { requestPvpApi as api, getStoredUser } from "../api.js";
import MiniBoard from "./MiniBoard.jsx";

const rush = "/api/learning/puzzles/rush";
const duel = "/api/pvp/puzzle-duel";
const clock = (seconds) => Math.floor(seconds / 60) + ":" + String(seconds % 60).padStart(2, "0");

export default function Arena() {
  const [game, setGame] = useState(null);
  const [code, setCode] = useState("");
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);
  const [best, setBest] = useState(0);
  const [seconds, setSeconds] = useState(0);
  const [moves, setMoves] = useState([]);
  const [from, setFrom] = useState(null);
  const [width, setWidth] = useState(300);
  const [promotion, setPromotion] = useState(null);
  const host = useRef(null);
  const serial = useRef(0);
  const deadline = useRef(0);
  const key = "arena-active-" + getStoredUser()?.id;
  const path = game && (game.duel ? duel : rush) + "/" + game.session_id;
  const puzzle = game?.puzzle;

  function accept(data) {
    deadline.current = Date.now() + 1000 * data.remaining;
    setSeconds(Math.ceil(data.remaining));
    setGame(data);
    setBest(data.personal_best);
    setFrom(null);
    setPromotion(null);
    if (data.ended) sessionStorage.removeItem(key);
    else sessionStorage.setItem(key, (data.duel ? duel : rush) + "/" + data.session_id);
  }
  async function send(url, body, method = "POST") {
    const id = ++serial.current;
    setError("");
    setPending(true);
    try {
      const data = await api(method, url, body);
      if (id !== serial.current) return;
      accept(data);
      if (data.reply) setMoves([...moves, body.moves.at(-1), data.reply]);
      else if (!url.includes("/hint?")) setMoves([]);
    } catch (e) {
      if (id === serial.current) setError(e.message);
    } finally {
      if (id === serial.current) setPending(false);
    }
  }
  useEffect(() => {
    api("GET", rush + "/best")
      .then((r) => setBest(r.personal_best))
      .catch(() => {});
    const saved = sessionStorage.getItem(key);
    if (saved && /^\/api\/(learning\/puzzles\/rush|pvp\/puzzle-duel)\/[A-F0-9]{8}$/.test(saved))
      send(saved, null, "GET");
    return () => {
      serial.current++;
    };
  }, []);
  useEffect(() => {
    if (!host.current) return;
    const observer = new ResizeObserver(([entry]) => setWidth(Math.floor(entry.contentRect.width)));
    observer.observe(host.current);
    return () => observer.disconnect();
  }, [Boolean(puzzle)]);
  useEffect(() => {
    if (!game || game.ended || pending) return;
    let active = true,
      loading = false;
    const id = serial.current;
    const timer = setInterval(async () => {
      const left = Math.max(0, Math.ceil((deadline.current - Date.now()) / 1000));
      setSeconds(left);
      if (loading || (left && !game.duel)) return;
      loading = true;
      try {
        const data = await api("GET", path);
        if (!active || serial.current !== id) return;
        if (error) setError("");
        if (data.ended || data.puzzle?.id !== puzzle?.id) {
          setMoves([]);
          accept(data);
        } else setGame((prev) => ({ ...prev, opponent: data.opponent }));
      } catch (e) {
        if (active) setError(e.message);
      } finally {
        loading = false;
      }
    }, 1000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [path, game?.ended, puzzle?.id, pending]);
  const board = new Chess(puzzle?.fen);
  for (const move of moves) board.move(move);
  const targets = from ? board.moves({ square: from, verbose: true }) : [];
  const squares = {};
  if (game?.hint && !moves.length) squares[game.hint] = { backgroundColor: "#ffcb47" };
  if (from) squares[from] = { backgroundColor: "#ffe486" };
  for (const move of targets)
    squares[move.to] = { background: "radial-gradient(circle,#17392aa8 19%,transparent 21%)" };
  function play(start, to, promote) {
    if (pending || !start || !puzzle) return false;
    const choice = board.moves({ square: start, verbose: true }).find((m) => m.to === to);
    if (!choice) return false;
    if (choice.promotion && !promote) {
      setPromotion([start, to]);
      return false;
    }
    send(game.duel ? path + "/answer" : rush + "/answer", {
      session_id: game.session_id,
      puzzle_id: puzzle.id,
      moves: [...moves.filter((_, i) => i % 2 === 0), start + to + (promote || "")],
    });
    return false;
  }
  return (
    <main className="club arena">
      <Link to="/puzzles">← К задачам</Link>
      <h1>{game ? (game.duel ? "Дуэль" : "Три минуты") : "Тактика"}</h1>
      {!game ? (
        <div className="club-grid arena-choice">
          <section>
            <strong className="club-hero">3:00</strong>
            <h2>Против часов</h2>
            <p>Решайте до первой ошибки. Каждая верная комбинация приносит очко.</p>
            <p className="arena-best">{best ? `Личный рекорд ${best}` : "Первый забег задаст твой рекорд"}</p>
            <button className="gold" disabled={pending} onClick={() => send(rush + "/start")}>
              {pending ? "Подключаемся…" : "Начать забег"}
            </button>
          </section>
          <section>
            <strong className="club-hero">1 на 1</strong>
            <h2>С другом</h2>
            <p>У вас одинаковые позиции. Кто первым решит пять задач за пять минут, тот и победил.</p>
            <button disabled={pending} onClick={() => send(duel)}>
              Создать дуэль
            </button>
            <form
              onSubmit={(e) => {
                e.preventDefault();
                send(duel + "/" + code + "/join");
              }}
            >
              <input
                aria-label="Код дуэли"
                placeholder="Код дуэли"
                maxLength={8}
                value={code}
                onChange={(e) => setCode(e.target.value.toUpperCase().replace(/[^A-F0-9]/g, ""))}
              />
              <button disabled={pending || code.length !== 8}>Войти</button>
            </form>
          </section>
        </div>
      ) : (
        <div className="arena-layout">
          {puzzle && (
            <div ref={host} className="arena-board">
              <MiniBoard
                width={width}
                fen={board.fen()}
                orientation={board.turn() === "w" ? "white" : "black"}
                squares={squares}
                arePiecesDraggable={!pending}
                onPieceDrop={(a, b) => play(a, b)}
                onSquareClick={(sq) =>
                  targets.some((m) => m.to === sq)
                    ? play(from, sq)
                    : setFrom(board.get(sq)?.color === board.turn() ? sq : null)
                }
              />
            </div>
          )}
          <section>
            <strong className="club-hero">
              {game.ended
                ? game.duel
                  ? game.won === null
                    ? "Ничья"
                    : game.won
                      ? "Победа!"
                      : "Победил друг"
                  : game.ended === "mistake"
                    ? "Ошибка"
                    : "Время вышло"
                : clock(seconds)}
            </strong>
            <h2>
              {game.duel
                ? "Вы " + game.score + " : " + (game.opponent ?? 0) + " Друг"
                : "Решено " + game.score}
            </h2>
            {!game.ended && <progress max={game.duel ? 300 : 180} value={seconds} />}
            {!game.ended &&
              !puzzle &&
              (game.opponent === null ? (
                <>
                  <p>Отправьте этот код другу</p>
                  <button
                    onClick={() =>
                      navigator.clipboard
                        .writeText(game.session_id)
                        .catch(() => setError("Скопируйте код вручную"))
                    }
                  >
                    {game.session_id} ⧉
                  </button>
                </>
              ) : (
                <p>{game.correct === false ? "Ошибка. " : "Ответ принят. "}Ждём ход друга.</p>
              ))}
            {puzzle && (
              <>
                <p>
                  {board.turn() === "w" ? "Ход белых" : "Ход чёрных"}
                  {moves.length ? ". Продолжите комбинацию" : ""}
                </p>
                <p>Сложность {puzzle.rating}</p>
                {promotion &&
                  ["q", "r", "b", "n"].map((p, i) => (
                    <button key={p} onClick={() => play(...promotion, p)}>
                      {["Ферзь", "Ладья", "Слон", "Конь"][i]}
                    </button>
                  ))}
                {!game.duel && !moves.length && !game.hint && (
                  <button disabled={pending} onClick={() => send(path + "/hint?puzzle_id=" + puzzle.id)}>
                    Использовать подсказку
                  </button>
                )}
              </>
            )}
            {!game.duel && <p>Личный рекорд {best}</p>}
            <button
              disabled={pending}
              onClick={() => {
                if (game.duel && !game.ended) api("POST", path + "/leave").catch(() => {});
                serial.current++;
                sessionStorage.removeItem(key);
                setGame(null);
                setMoves([]);
                setError("");
                setPending(false);
              }}
            >
              {game.ended ? "Играть ещё" : game.duel && game.opponent !== null ? "Сдаться" : "Выйти"}
            </button>
          </section>
        </div>
      )}
      {error && <p role="alert">{error}</p>}
    </main>
  );
}
