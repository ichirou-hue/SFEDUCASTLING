import { useEffect, useRef, useState } from "react";
import { getStoredUser, requestPvpApi } from "../api.js";
import "./ProfileStatistics.css";

const endpoint = "/api/profile/statistics";
const modes = { all: "Все партии", maia3: "Maia", pvp: "PvP", tournament: "Турнир" };
const results = { wins: "Победы", draws: "Ничьи", losses: "Поражения" };
const number = n => n == null ? "—" : n.toLocaleString("ru-RU");
const pct = n => n == null ? "—" : number(n) + "%";
const elo = n => n == null ? "—" : number(n) + " Elo";

function Accuracy({ rows }) {
  return <div>
    <h3>Точность игры</h3>
    <table className="ps-table">
      <thead><tr><th>Этап</th><th>Ходов</th><th>Точность</th><th>Рекорд</th></tr></thead>
      <tbody>{rows.map(row => <tr key={row.key}>
        <th scope="row">{row.title}</th>
        <td>{number(row.moves)}</td>
        <td><span className="ps-meter" aria-hidden="true"><i style={{width: (row.percent ?? 0) + "%"}} /></span>
          {pct(row.percent)}</td>
        <td>{pct(row.best)}</td>
      </tr>)}</tbody>
    </table>
  </div>;
}

function Records({ data }) {
  const { records: r, by_mode: played } = data;
  return <div>
    <h3>Личные рекорды</h3>
    <dl className="ps-records">
      <div><dt>Побед подряд</dt><dd>{data.games > data.undated ? number(r.streak) : "—"}</dd></div>
      <div><dt>Бриллиантов за партию</dt><dd>{number(r.most_brilliant)}</dd></div>
      {(played.maia3 || played.tournament) ? <div><dt>Сильнейший побеждённый бот</dt><dd>{elo(r.best_bot)}</dd></div> : null}
      {played.pvp ? <div><dt>Сильнейший побеждённый игрок</dt><dd>{elo(r.best_player)}</dd></div> : null}
      <div><dt>Самый быстрый мат, ходов</dt><dd>{number(r.fastest_mate)}</dd></div>
    </dl>
  </div>;
}

function Overview({ data, mode }) {
  const scored = data.accuracy.at(-1).moves;
  return <>
    <dl className="ps-kpis">
      <div><dt>Сыграно партий</dt><dd>{number(data.games)}</dd>
        <small>Свои ходы · {number(data.moves)}</small></div>
      <div><dt>Процент побед</dt><dd>{pct(data.win_percent)}</dd>
        <small>Победы · {number(data.wins)} из {number(data.games)}</small></div>
      <div><dt>Бриллиантовые ходы</dt><dd><span aria-hidden="true">◆ </span>{scored ? number(data.brilliant) : "—"}</dd>
        <small>По оценённым ходам</small></div>
      <div><dt>Текущий рейтинг</dt><dd>{number(data.rating)}</dd>
        <small>Максимум · {number(data.peak)}</small></div>
    </dl>
    {data.games ? <>
      <div className="ps-results">
        {Object.entries(results).map(([key,title]) =>
          <span key={key} className={key}>{title} <b>{number(data[key])}</b></span>)}
        {mode === "all" && <small>{["maia3", "pvp", "tournament"].map(key =>
          modes[key] + " " + number(data.by_mode[key] || 0)).join("  ·  ")}</small>}
      </div>
      <div className="ps-stripe" aria-hidden="true">{Object.keys(results).map(key =>
        data[key] > 0 && <span key={key} className={key} style={{flex: data[key]}} />)}</div>
      <div className="ps-columns"><Accuracy rows={data.accuracy} /><Records data={data} /></div>
    </> : <p className="ps-empty">В этой выборке пока нет завершённых партий.</p>}
  </>;
}

export default function ProfileStatistics({ userId }) {
  const [mode, setMode] = useState("all");
  const [period, setPeriod] = useState("all");
  const [data, setData] = useState(null);
  const [revision, setRevision] = useState(0);
  const [error, setError] = useState("");
  const [analysisError, setAnalysisError] = useState("");
  const [progress, setProgress] = useState(null);
  const running = useRef(null);

  useEffect(() => () => { running.current = null; }, []);
  useEffect(() => {
    let cancelled = false;
    setError("");
    setData(null);
    requestPvpApi("GET", endpoint + "?mode=" + mode + "&period=" + period)
      .then(result => { if (!cancelled) setData(result); })
      .catch(() => { if (!cancelled) setError("Не удалось загрузить статистику."); });
    return () => { cancelled = true; };
  }, [mode, period, revision]);

  async function analyze() {
    if (running.current) return;
    const job = { stop: false };
    running.current = job;
    setAnalysisError("");
    try {
      for (const [i, match] of data.pending.entries()) {
        if (job.stop || running.current !== job || getStoredUser()?.id !== userId) break;
        setProgress(i + 1);
        await requestPvpApi("POST", endpoint + "/analyze/" + match.mode + "/" + match.number);
      }
    } catch (e) {
      if (running.current === job) setAnalysisError(e.message || "Разбор прерван. Можно продолжить позже.");
    } finally {
      if (running.current === job) {
        running.current = null;
        setProgress(null);
        setRevision(v => v + 1);
        window.dispatchEvent(new Event("sfedu-reviews-updated"));
      }
    }
  }

  return <section className="profile-stats" aria-label="Игровая статистика">
    <div className="ps-head">
      <h2>Игровая статистика</h2>
      <div className="ps-modes" role="group" aria-label="Тип партии">
        {Object.entries(modes).map(([key, title]) =>
          <button type="button" key={key} disabled={progress != null} aria-pressed={mode === key}
            onClick={() => { setAnalysisError(""); setMode(key); }}>{title}</button>)}
      </div>
      <select aria-label="Период статистики" value={period} disabled={progress != null}
        onChange={e => { setAnalysisError(""); setPeriod(e.target.value); }}>
        <option value="all">Всё время</option>
        {[7, 30, 90].map(days => <option value={days} key={days}>{days} дней</option>)}
      </select>
    </div>
    {error ? <div role="alert">{error} <button type="button" onClick={() => setRevision(v => v + 1)}>Повторить</button></div>
      : !data ? <p role="status">Загружаем партии…</p> : <>
        <Overview data={data} mode={mode} />
        {data.games > 0 && <div className="ps-foot">
          <span role="status">{progress ? (progress < 0 ? "Завершаем текущий разбор…" :
            `Разбираем партию ${progress} из ${data.pending.length}…`) :
            `Полностью разобрано партий ${data.analyzed} из ${data.games}`}</span>
          {data.pending.length > 0 && (progress
            ? <button type="button" disabled={progress < 0} onClick={() => { running.current.stop = true; setProgress(-1); }}>Остановить после партии</button>
            : <button type="button" onClick={analyze}>Разобрать оставшиеся · {data.pending.length}</button>)}
          <details>
            <summary>Как считаем</summary>
            <p>Учитываем завершённые партии на сайте. Процент побед считаем от всех партий, включая ничьи.
              Текущий и максимальный рейтинги относятся ко всему профилю. Рейтинг соперника берём из записи на момент игры.</p>
            <p>Точность считаем от трёх оценённых ходов игрока. Для строки «Вся партия» объединяем ходы всех этапов.
              Рекорд партии берём из её разбора. Для рекордов нужен полный разбор и минимум собственных ходов
              по этапам — {data.accuracy.map(row => row.title.toLowerCase() + " " + row.minimum).join(", ")}.</p>
            <p>Прочерк означает, что данных пока недостаточно. Stockfish разбирает оставшиеся партии по очереди.
              Во время разбора оставьте профиль открытым. Результаты завершённых разборов сохраняются.</p>
          </details>
        </div>}
        {data.undated > 0 && <p>Архивный матч без даты учтён только за всё время и исключён из серий.</p>}
        {data.invalid > 0 && <p>Партий без доступной записи ходов — {data.invalid}. Учтён только результат.</p>}
        {analysisError && <p role="alert">{analysisError}</p>}
      </>}
  </section>;
}
