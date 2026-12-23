import { useEffect, useRef, useState } from "react";
import { getStoredUser, requestPvpApi } from "../api.js";
import {
  MODE_OPTIONS,
  PERIOD_OPTIONS,
  emptyFilterMessage,
  modeLabel,
  normalizeStatistics,
  periodLabel,
  statisticsQuery,
} from "../profileStatisticsModel.js";
import "./ProfileStatistics.css";

const endpoint = "/api/profile/statistics";
const results = { wins: "Победы", draws: "Ничьи", losses: "Поражения" };

const formatNumber = (value) => {
  if (value === null || value === undefined) return "—";
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  return number.toLocaleString("ru-RU");
};
const pct = (value) => {
  if (value === null || value === undefined) return "—";
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  return `${number.toLocaleString("ru-RU", { maximumFractionDigits: 1 })}%`;
};
const elo = (value) => (value === null || value === undefined ? "—" : `${formatNumber(value)} Elo`);

function Accuracy({ rows }) {
  return (
    <div className="ps-accuracy">
      <h3>Точность игры</h3>
      <table className="ps-table">
        <thead>
          <tr>
            <th>Этап</th>
            <th className="ps-col-moves">Ходов</th>
            <th className="ps-col-accuracy">Точность</th>
            <th className="ps-col-best">Рекорд</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => {
            const width = row.percent == null ? 0 : Math.max(0, Math.min(100, row.percent));
            return (
              <tr key={row.key}>
                <th scope="row">{row.title}</th>
                <td className="ps-col-moves">{formatNumber(row.moves)}</td>
                <td className="ps-col-accuracy">
                  <div className="ps-accuracy-cell">
                    <span className="ps-meter" aria-hidden="true">
                      <i style={{ width: `${width}%` }} />
                    </span>
                    <span className="ps-accuracy-value">{pct(row.percent)}</span>
                  </div>
                </td>
                <td className="ps-col-best">{pct(row.best)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function Records({ data }) {
  const { records: r, by_mode: played } = data;
  return (
    <div className="ps-records-block">
      <h3>Личные рекорды</h3>
      <dl className="ps-records">
        <div><dt>Побед подряд</dt><dd>{data.games > data.undated ? formatNumber(r.streak) : "—"}</dd></div>
        <div><dt>Бриллиантов за партию</dt><dd>{formatNumber(r.most_brilliant)}</dd></div>
        {(played.maia3 || played.tournament) ? (
          <div><dt>Сильнейший побеждённый бот</dt><dd>{elo(r.best_bot)}</dd></div>
        ) : null}
        {played.pvp ? (
          <div><dt>Сильнейший побеждённый игрок</dt><dd>{elo(r.best_player)}</dd></div>
        ) : null}
        <div><dt>Самый быстрый мат, ходов</dt><dd>{formatNumber(r.fastest_mate)}</dd></div>
      </dl>
    </div>
  );
}

function FilterSummary({ data, mode }) {
  if (mode !== "all") return null;
  return (
    <small className="ps-by-mode">
      {["maia3", "pvp", "tournament"].map((key, index) => (
        <span key={key}>
          {index > 0 && <span className="ps-by-mode__sep" aria-hidden="true">·</span>}
          {modeLabel(key)} <b>{formatNumber(data.by_mode[key] || 0)}</b>
        </span>
      ))}
    </small>
  );
}

function Overview({ data, mode, period }) {
  const overall = data.accuracy.find((row) => row.key === "overall") || data.accuracy.at(-1);
  const scored = overall?.moves || 0;

  if (!data.games) {
    return (
      <div className="ps-empty" role="status">
        <span className="ps-empty-icon" aria-hidden="true">♟</span>
        <strong>Нет завершённых партий</strong>
        <p>{emptyFilterMessage(mode, period)}</p>
      </div>
    );
  }

  return (
    <>
      <dl className="ps-kpis">
        <div>
          <dt>Сыграно партий</dt>
          <dd>{formatNumber(data.games)}</dd>
          <small>Свои ходы · {formatNumber(data.moves)}</small>
        </div>
        <div>
          <dt>Процент побед</dt>
          <dd>{pct(data.win_percent)}</dd>
          <small>Победы · {formatNumber(data.wins)} из {formatNumber(data.games)}</small>
        </div>
        <div>
          <dt>Бриллиантовые ходы</dt>
          <dd><span aria-hidden="true">◆ </span>{scored ? formatNumber(data.brilliant) : "—"}</dd>
          <small>По оценённым ходам</small>
        </div>
        <div>
          <dt>Рейтинг профиля</dt>
          <dd>{formatNumber(data.rating)}</dd>
          <small>Максимум · {formatNumber(data.peak)}</small>
        </div>
      </dl>

      <div className="ps-results">
        {Object.entries(results).map(([key, title]) => (
          <span key={key} className={key}>{title} <b>{formatNumber(data[key])}</b></span>
        ))}
        <FilterSummary data={data} mode={mode} />
      </div>
      <div className="ps-stripe" aria-hidden="true">
        {Object.keys(results).map((key) => (
          data[key] > 0 && <span key={key} className={key} style={{ flex: data[key] }} />
        ))}
      </div>
      <div className="ps-columns">
        <Accuracy rows={data.accuracy} />
        <Records data={data} />
      </div>
    </>
  );
}

function StatsSkeleton() {
  return (
    <div className="ps-skeleton" aria-hidden="true">
      {[0, 1, 2, 3].map((key) => (
        <div className="ps-skeleton-card" key={key}>
          <span className="ps-skeleton-line is-label" />
          <span className="ps-skeleton-line is-value" />
          <span className="ps-skeleton-line is-hint" />
        </div>
      ))}
      <div className="ps-skeleton-table">
        {[0, 1, 2, 3].map((key) => (
          <span className="ps-skeleton-line is-row" key={key} />
        ))}
      </div>
      <div className="ps-skeleton-records">
        {[0, 1, 2, 3].map((key) => (
          <span className="ps-skeleton-line is-row" key={key} />
        ))}
      </div>
    </div>
  );
}

export default function ProfileStatistics({ userId }) {
  const [mode, setMode] = useState("all");
  const [period, setPeriod] = useState("all");
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [revision, setRevision] = useState(0);
  const [error, setError] = useState("");
  const [analysisError, setAnalysisError] = useState("");
  const [progress, setProgress] = useState(null);
  const [progressTotal, setProgressTotal] = useState(0);
  const running = useRef(null);
  const requestId = useRef(0);

  useEffect(() => () => { running.current = null; }, []);

  useEffect(() => {
    const id = ++requestId.current;
    let cancelled = false;
    setLoading(true);
    setError("");
    requestPvpApi("GET", `${endpoint}${statisticsQuery(mode, period)}`)
      .then((result) => {
        if (cancelled || id !== requestId.current) return;
        setData(normalizeStatistics(result));
        setError("");
      })
      .catch(() => {
        if (cancelled || id !== requestId.current) return;
        setError("Не удалось загрузить статистику.");
      })
      .finally(() => {
        if (!cancelled && id === requestId.current) setLoading(false);
      });
    return () => { cancelled = true; };
  }, [mode, period, revision]);

  async function analyze() {
    if (running.current || !data || loading) return;
    const pending = data.pending.slice();
    if (!pending.length) return;
    const job = { stop: false, total: pending.length };
    running.current = job;
    setAnalysisError("");
    setProgressTotal(job.total);
    try {
      for (const [i, match] of pending.entries()) {
        if (job.stop || running.current !== job || getStoredUser()?.id !== userId) break;
        setProgress(i + 1);
        await requestPvpApi("POST", `${endpoint}/analyze/${match.mode}/${match.number}`);
      }
    } catch (e) {
      if (running.current === job) setAnalysisError(e.message || "Разбор прерван. Можно продолжить позже.");
    } finally {
      if (running.current === job) {
        running.current = null;
        setProgress(null);
        setProgressTotal(0);
        setRevision((v) => v + 1);
        window.dispatchEvent(new Event("sfedu-reviews-updated"));
      }
    }
  }

  const analyzing = progress != null;
  const updating = loading && data != null;

  return (
    <section className="profile-stats" aria-label="Игровая статистика" aria-busy={loading}>
      <header className="ps-head">
        <div className="ps-heading">
          <h2>Игровая статистика</h2>
          <p>Сводка по выбранным режиму и периоду</p>
        </div>
        <div className="ps-controls">
          <div className="ps-modes" role="group" aria-label="Тип партии">
            {MODE_OPTIONS.map(([key, title]) => (
              <button
                type="button"
                key={key}
                disabled={analyzing}
                aria-pressed={mode === key}
                onClick={() => { setAnalysisError(""); setMode(key); }}
              >
                {title}
              </button>
            ))}
          </div>
          <select
            aria-label="Период статистики"
            value={period}
            disabled={analyzing}
            onChange={(e) => { setAnalysisError(""); setPeriod(e.target.value); }}
          >
            {PERIOD_OPTIONS.map(([value, label]) => (
              <option value={value} key={value}>{label}</option>
            ))}
          </select>
        </div>
      </header>

      <span className="ps-sr" role="status">
        {loading ? `Загружаем статистику: ${modeLabel(mode)}, ${periodLabel(period)}…` : ""}
      </span>

      {error ? (
        <div className="ps-error" role="alert">
          <p>{error}</p>
          <button type="button" onClick={() => setRevision((v) => v + 1)} disabled={loading}>
            Повторить
          </button>
        </div>
      ) : !data ? (
        <StatsSkeleton />
      ) : (
        <div className={`ps-content${updating ? " is-updating" : ""}`}>
            <Overview data={data} mode={mode} period={period} />
            {data.games > 0 && (
              <div className="ps-foot">
                <span role="status">
                  {progress ? (
                    progress < 0 ? "Завершаем текущий разбор…" : `Разбираем партию ${progress} из ${progressTotal}…`
                  ) : (
                    `Полностью разобрано партий ${data.analyzed} из ${data.games}`
                  )}
                </span>
                {(progress != null || data.pending.length > 0) && (
                  <button
                    type="button"
                    disabled={loading || progress < 0}
                    onClick={() => {
                      if (running.current) {
                        running.current.stop = true;
                        setProgress(-1);
                      } else {
                        void analyze();
                      }
                    }}
                  >
                    {progress != null ? "Остановить после партии" : `Разобрать оставшиеся · ${data.pending.length}`}
                  </button>
                )}
                <details>
                  <summary>Как считаем</summary>
                  <p>
                    Учитываем завершённые партии на сайте. Процент побед считаем от всех партий, включая ничьи.
                    Текущий и максимальный рейтинги относятся ко всему профилю. Рейтинг соперника берём из записи на момент игры.
                  </p>
                  <p>
                    Точность считаем от трёх оценённых ходов игрока. Для строки «Вся партия» объединяем ходы всех этапов.
                    Рекорд партии берём из её разбора. Для рекордов нужен полный разбор и минимум собственных ходов
                    по этапам — {data.accuracy.map((row) => row.title.toLowerCase() + " " + row.minimum).join(", ")}.
                  </p>
                  <p>
                    Прочерк означает, что данных пока недостаточно. Stockfish разбирает оставшиеся партии по очереди.
                    Во время разбора оставьте профиль открытым. Результаты завершённых разборов сохраняются.
                  </p>
                </details>
              </div>
            )}
            {data.undated > 0 && (
              <p className="ps-note">Архивный матч без даты учтён только за всё время и исключён из серий.</p>
            )}
            {data.invalid > 0 && (
              <p className="ps-note">Партий без доступной записи ходов — {data.invalid}. Учтён только результат.</p>
            )}
            {analysisError && <p className="ps-note ps-note--error" role="alert">{analysisError}</p>}
          </div>
      )}
    </section>
  );
}
