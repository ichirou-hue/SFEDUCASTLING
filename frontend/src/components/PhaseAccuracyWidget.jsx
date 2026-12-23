import { useEffect, useMemo, useState } from "react";
import { fetchPhaseAccuracy, getAccessToken } from "../api.js";
import { Link } from "react-router-dom";
import { levelLabel } from "../skillLevels.js";
import "./PhaseAccuracyWidget.css";

const CHART = { width: 740, height: 202, left: 123, right: 617, top: 26, bottom: 178 };
const MIN_MOVES_FOR_INSIGHT = 5;
const PENDING_KEY = "sfedu-phase-accuracy-pending";
const GAME_COUNT_KEY = "sfedu-phase-accuracy-game-count";
const ANALYSIS_WAIT_MS = 180_000;

function pointFor(phase, index) {
  const x = CHART.left + (index * (CHART.right - CHART.left)) / 2;
  const y = CHART.top + ((100 - phase.accuracy_percent) / 100) * (CHART.bottom - CHART.top);
  return { x, y };
}

function curvePath(items) {
  if (items.length < 2) return "";
  const runs = [];
  items.forEach((item) => {
    const currentRun = runs[runs.length - 1];
    if (!currentRun || item.index !== currentRun[currentRun.length - 1].index + 1) runs.push([]);
    runs[runs.length - 1].push(item);
  });

  return runs.filter((run) => run.length > 1).map((run) => {
    const segments = run.slice(0, -1).map((item, index) => {
      const nextItem = run[index + 1];
      const point = item.point;
      const next = nextItem.point;
      // Horizontal tangents keep every segment inside its two measured values.
      const mid = (point.x + next.x) / 2;
      return `C ${mid} ${point.y}, ${mid} ${next.y}, ${next.x} ${next.y}`;
    });
    return `M ${run[0].point.x} ${run[0].point.y} ${segments.join(" ")}`;
  }).join(" ");
}

function insightFor(phases, gamesAnalyzed) {
  if (!gamesAnalyzed) return "Завершите партию, чтобы увидеть оценки своих ходов.";
  const sampled = phases
    .filter(phase => phase.strength_level !== "insufficient" && phase.moves_scored >= MIN_MOVES_FOR_INSIGHT && phase.accuracy_percent != null)
    .sort((a, b) => b.accuracy_percent - a.accuracy_percent);
  if (sampled.length < 2) {
    return "Для сравнения нужны два этапа, на каждом из которых есть хотя бы пять оценённых ходов в двух или более партиях.";
  }
  const strongest = sampled[0];
  const weakest = sampled.at(-1);
  const gap = strongest.accuracy_percent - weakest.accuracy_percent;
  if (gap < 3) return "Разница между этапами меньше трёх процентных пунктов.";
  const locations = { opening: "дебюте", middlegame: "миттельшпиле", endgame: "эндшпиле" };
  return `Точнее всего вы играете в ${locations[strongest.key]} (${strongest.accuracy_percent.toLocaleString("ru-RU")}%).
    В ${locations[weakest.key]} точность составляет ${weakest.accuracy_percent.toLocaleString("ru-RU")} %.`;
}

function pluralize(count, forms) {
  const category = new Intl.PluralRules("ru").select(count);
  return forms[category] || forms.other;
}

function formatPercentValue(value) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return "—";
  return `${Number(value).toLocaleString("ru-RU", { maximumFractionDigits: 1 })}%`;
}

/*
 * Подпись к этапу. В решённых позициях ход оценивается по потере
 * в сантипешках и весит меньше, поэтому рядом с процентом показываем
 * именно число ходов, попавших в расчёт, а не все оценки этапа.
 */
function scoredLabel(phase) {
  const count = phase.moves_scored ?? phase.moves_evaluated;
  const word = pluralize(count, { one: "ход", few: "хода", many: "ходов" });
  return count ? `${count} ${word}` : "Нет оценок";
}

function ErrorCount({ count, forms, tone }) {
  return (
    <span className={`phase-accuracy__error phase-accuracy__error--${tone}`}>
      <strong>{count}</strong> {pluralize(count, forms)}
    </span>
  );
}

function AccuracyChart({ phases, selectedKey, onSelect }) {
  const plotted = phases
    .map((phase, index) => ({ phase, index, point: phase.accuracy_percent == null ? null : pointFor(phase, index) }))
    .filter((item) => item.point);
  const path = curvePath(plotted);
  const areaPath = plotted.length === phases.length && path
    ? `${path} L ${plotted.at(-1).point.x} ${CHART.bottom} L ${plotted[0].point.x} ${CHART.bottom} Z`
    : "";

  return (
    <div className="phase-accuracy__chart-wrap">
      <svg
        className="phase-accuracy__chart"
        viewBox={`0 0 ${CHART.width} ${CHART.height}`}
        role="group"
        aria-label="График точности ходов по этапам шахматной партии"
      >
        <defs>
          <linearGradient id="phaseAccuracyLine" x1="0" x2="1" y1="0" y2="0">
            <stop offset="0%" stopColor="#4c9b75" />
            <stop offset="52%" stopColor="#74b99a" />
            <stop offset="100%" stopColor="#d7ae68" />
          </linearGradient>
          <linearGradient id="phaseAccuracyFill" x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" stopColor="#6aa88d" stopOpacity="0.2" />
            <stop offset="100%" stopColor="#6aa88d" stopOpacity="0.015" />
          </linearGradient>
        </defs>

        {[100, 75, 50, 25, 0].map((value) => {
          const y = CHART.top + ((100 - value) / 100) * (CHART.bottom - CHART.top);
          return (
            <g key={value} className="phase-accuracy__grid-row">
              <text x="12" y={y + 4}>{value}%</text>
              <line x1="68" x2="730" y1={y} y2={y} />
            </g>
          );
        })}

        {areaPath && <path className="phase-accuracy__area" d={areaPath} />}
        {path && <path className="phase-accuracy__curve" d={path} />}

        {phases.map((phase, index) => {
          const point = phase.accuracy_percent == null ? null : pointFor(phase, index);
          const selected = selectedKey === phase.key;
          return (
            <g
              key={phase.key}
              className={`phase-accuracy__point${selected ? " is-selected" : ""}${point ? "" : " is-empty"}`}
              role={point ? "button" : undefined}
              tabIndex={point ? 0 : -1}
              aria-label={`${phase.label}: ${point ? formatPercentValue(phase.accuracy_percent) : "пока нет данных"}, ${scoredLabel(phase)}`}
              aria-pressed={point ? selected : undefined}
              onClick={() => onSelect(phase.key)}
              onKeyDown={(event) => {
                if (event.key === "Enter" || event.key === " ") {
                  event.preventDefault();
                  onSelect(phase.key);
                }
              }}
            >
              <title>{`${phase.label}: ${point ? formatPercentValue(phase.accuracy_percent) : "нет данных"}, ${scoredLabel(phase)}`}</title>
              {point ? (
                <>
                  <circle className="phase-accuracy__point-halo" cx={point.x} cy={point.y} r="15" />
                  <circle className="phase-accuracy__point-core" cx={point.x} cy={point.y} r="7" />
                  <line x1={point.x} x2={point.x} y1={point.y + 10} y2={CHART.bottom + 12}
                    stroke="currentColor" strokeDasharray="3 5" opacity={selected ? 0.48 : 0.14} />
                </>
              ) : null}
            </g>
          );
        })}
      </svg>
    </div>
  );
}

function PhaseComparison({ phases, comparisons }) {
  const [days, setDays] = useState(30);
  const list = Array.isArray(comparisons) ? comparisons : [];
  const period = list.find(item => item.days === days);
  if (!period) return null;
  const date = value => typeof value === "string" && value
    ? value.split("-").slice(1).reverse().join(".")
    : "";
  const fmt = value => {
    const number = Number(value);
    return value == null || !Number.isFinite(number)
      ? "—"
      : number.toLocaleString("ru-RU", { maximumFractionDigits: 1 }) + "%";
  };
  return <section className="skill-change" aria-label="Динамика точности">
    <div className="skill-change__header">
      <h3>Динамика точности</h3>
      <div role="group" aria-label="Длительность периода">
        {list.map(item => <button key={item.days} type="button" onClick={() => setDays(item.days)}
          aria-pressed={days === item.days}>{item.days} дней</button>)}
      </div>
    </div>
    <p>Сравнение двух периодов по {days} дней. Для каждого процента нужны хотя бы три оценённых хода.</p>
    <table aria-live="polite">
      <thead><tr><th>Этап</th><th>{date(period.previous_start)} – {date(period.previous_end)}</th>
        <th>{date(period.start)} – {date(period.end)}</th><th>Изменение</th></tr></thead>
      <tbody>{period.phases.map(p => <tr key={p.key}>
        <th scope="row">{phases.find(x => x.key === p.key)?.label}</th>
        <td>{fmt(p.previous)}<small>Ходов {p.previous_moves}</small></td>
        <td>{fmt(p.current)}<small>Ходов {p.current_moves}</small></td>
        <td className={p.delta > 0 ? "gain" : p.delta < 0 ? "drop" : ""}>
          {p.delta == null ? "—" : (p.delta > 0 ? "+" : "") + p.delta.toLocaleString("ru-RU") + " п. п."}
        </td>
      </tr>)}</tbody>
    </table>
  </section>;
}

function PhasePractice({ phase }) {
  const topics = phase.topic_evidence || [];
  const focus = phase.focus_topics || [];
  if (!topics.length && !focus.length) return null;
  return <div className="skill-practice">
    {topics.length > 0 && <div>
      <strong>Темы распознанных ошибок</strong>
      {topics.map(topic => <Link key={topic.slug} to={"/puzzles?topic=" + topic.slug}>
        {topic.title} · {topic.errors} →
      </Link>)}
    </div>}
    {focus.length > 0 && <div>
      <span>В персональном наборе больше внимания получат задачи по этому этапу.</span>
      <Link to="/puzzles?adaptive=1">Начать тренировку →</Link>
    </div>}
  </div>;
}

export default function PhaseAccuracyWidget() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(false);
  const [errorStatus, setErrorStatus] = useState(null);
  const [selectedKey, setSelectedKey] = useState(null);

  const load = async (silent = false) => {
    if (!getAccessToken()) {
      setLoading(false);
      return null;
    }
    if (!silent) setLoading(true);
    if (!silent) {
      setError(false);
      setErrorStatus(null);
    }
    try {
      const result = await fetchPhaseAccuracy();
      setData(result);
      localStorage.setItem(GAME_COUNT_KEY, String(result.games_analyzed || 0));
      return result;
    } catch (err) {
      if (!silent) {
        setError(true);
        setErrorStatus(err?.response?.status || null);
      }
      return null;
    } finally {
      if (!silent) setLoading(false);
    }
  };

  useEffect(() => {
    let cancelled = false;
    let pollTimer = null;
    let pollDeadline = null;
    let baseline = null;
    try {
      const pending = JSON.parse(localStorage.getItem(PENDING_KEY) || "null");
      if (pending && Date.now() - pending.requestedAt < ANALYSIS_WAIT_MS) {
        baseline = Number.isFinite(pending.baseline) ? pending.baseline : null;
      } else {
        localStorage.removeItem(PENDING_KEY);
      }
    } catch {
      localStorage.removeItem(PENDING_KEY);
    }

    const stopPolling = (clearPending = false) => {
      if (pollTimer) window.clearInterval(pollTimer);
      if (pollDeadline) window.clearTimeout(pollDeadline);
      pollTimer = null;
      pollDeadline = null;
      if (clearPending) localStorage.removeItem(PENDING_KEY);
    };

    const startPolling = (startingCount = null) => {
      if (pollTimer || cancelled) return;
      if (baseline == null) baseline = startingCount;
      const poll = async () => {
        const result = await load(true);
        if (result && baseline != null && result.games_analyzed > baseline) {
          stopPolling(true);
        }
      };
      pollTimer = window.setInterval(poll, 5000);
      pollDeadline = window.setTimeout(() => stopPolling(true), ANALYSIS_WAIT_MS);
    };

    if (!getAccessToken()) {
      setLoading(false);
      return undefined;
    }
    fetchPhaseAccuracy()
      .then((result) => {
        if (!cancelled) {
          setData(result);
          localStorage.setItem(GAME_COUNT_KEY, String(result.games_analyzed || 0));
          if (localStorage.getItem(PENDING_KEY)) startPolling(result.games_analyzed || 0);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(true);
          setErrorStatus(err?.response?.status || null);
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    const handleGameFinished = () => {
      try {
        const pending = JSON.parse(localStorage.getItem(PENDING_KEY) || "null");
        baseline = Number.isFinite(pending?.baseline) ? pending.baseline : null;
      } catch {
        baseline = null;
      }
      if (baseline == null) {
        load(true).then((result) => {
          if (!cancelled) startPolling(result?.games_analyzed || 0);
        });
      } else {
        startPolling();
      }
    };
    const refresh = () => load(true);
    window.addEventListener("sfedu-reviews-updated", refresh);
    window.addEventListener("sfedu-game-finished", handleGameFinished);
    return () => {
      cancelled = true;
      stopPolling();
      window.removeEventListener("sfedu-reviews-updated", refresh);
      window.removeEventListener("sfedu-game-finished", handleGameFinished);
    };
  }, []);

  const phases = useMemo(() => (
    (Array.isArray(data?.phases) ? data.phases : [])
      .filter((phase) => phase && typeof phase === "object" && typeof phase.key === "string")
      .map((phase) => {
        const rawScored = Number(phase.moves_scored);
        const rawEvaluated = Number(phase.moves_evaluated);
        const scored = Number.isFinite(rawScored) && rawScored > 0
          ? rawScored
          : (Number.isFinite(rawEvaluated) ? rawEvaluated : 0);
        const rawErrors = phase.errors && typeof phase.errors === "object" && !Array.isArray(phase.errors)
          ? phase.errors
          : {};
        const errorNumber = (value) => {
          const number = Number(value);
          return Number.isFinite(number) && number > 0 ? number : 0;
        };
        const notable = Array.isArray(phase.topic_evidence)
          ? phase.topic_evidence
            .filter((topic) => topic && typeof topic === "object" && typeof topic.slug === "string")
            .map((topic) => ({
              slug: topic.slug,
              title: typeof topic.title === "string" && topic.title ? topic.title : topic.slug,
              errors: errorNumber(topic.errors),
            }))
          : [];
        return {
          ...phase,
          label: typeof phase.label === "string" && phase.label ? phase.label : phase.key,
          accuracy_percent: phase.accuracy_percent != null && Number.isFinite(Number(phase.accuracy_percent))
            ? Number(phase.accuracy_percent)
            : null,
          moves_total: Number(phase.moves_total) || 0,
          moves_scored: Number(scored) || 0,
          moves_decided: Number(phase.moves_decided) || 0,
          moves_without_eval: Number(phase.moves_without_eval) || 0,
          games_count: Number(phase.games_count) || 0,
          errors: {
            inaccuracy: errorNumber(rawErrors.inaccuracy),
            mistake: errorNumber(rawErrors.mistake),
            blunder: errorNumber(rawErrors.blunder),
          },
          errors_per_100_moves: phase.errors_per_100_moves != null
            && phase.errors_per_100_moves !== ""
            && Number.isFinite(Number(phase.errors_per_100_moves))
            ? Number(phase.errors_per_100_moves)
            : null,
          strength_level: typeof phase.strength_level === "string" ? phase.strength_level : "insufficient",
          topic_evidence: notable,
          focus_topics: Array.isArray(phase.focus_topics)
            ? phase.focus_topics.filter((topic) => typeof topic === "string")
            : [],
        };
      })
  ), [data]);
  const comparisons = useMemo(() => (
    (Array.isArray(data?.comparisons) ? data.comparisons : [])
      .filter((item) => item && typeof item === "object" && Array.isArray(item.phases))
      .map((item) => {
        const nullable = (value) => {
          if (value === null || value === undefined || value === "") return null;
          const number = Number(value);
          return Number.isFinite(number) ? number : null;
        };
        return {
          days: Number(item.days) || 0,
          previous_start: typeof item.previous_start === "string" ? item.previous_start : "",
          previous_end: typeof item.previous_end === "string" ? item.previous_end : "",
          start: typeof item.start === "string" ? item.start : "",
          end: typeof item.end === "string" ? item.end : "",
          phases: item.phases
            .filter((phase) => phase && typeof phase === "object" && typeof phase.key === "string")
            .map((phase) => ({
              key: phase.key,
              previous: nullable(phase.previous),
              current: nullable(phase.current),
              previous_moves: Number(phase.previous_moves) || 0,
              current_moves: Number(phase.current_moves) || 0,
              delta: nullable(phase.delta),
            })),
        };
      })
      .filter((item) => item.days > 0 && item.phases.length > 0)
  ), [data]);
  const selected = useMemo(
    () => phases.find((phase) => phase.key === selectedKey)
      || [...phases].filter((phase) => phase.accuracy_percent != null)
        .sort((a, b) => a.accuracy_percent - b.accuracy_percent)[0]
      || phases[0],
    [phases, selectedKey],
  );

  const hasAccessToken = Boolean(getAccessToken());
  if (!hasAccessToken) {
    return (
      <section className="phase-accuracy phase-accuracy--message" aria-labelledby="phase-accuracy-title">
        <div>
          <h2 id="phase-accuracy-title">Точность по этапам</h2>
          <span role="status">Войдите в аккаунт, чтобы загрузить анализ ваших партий.</span>
        </div>
      </section>
    );
  }
  if (loading) {
    return (
      <section
        className="phase-accuracy phase-accuracy--loading"
        aria-labelledby="phase-accuracy-title"
        aria-busy="true"
      >
        <div>
          <h2 id="phase-accuracy-title">Точность по этапам</h2>
          <span role="status">Загружаем оценки ходов…</span>
        </div>
      </section>
    );
  }
  if (error) {
    const errorMessage = errorStatus === 401 || errorStatus === 403
      ? "Войдите в аккаунт заново."
      : "Не удалось загрузить оценки ходов. Попробуйте ещё раз.";
    return (
      <section className="phase-accuracy phase-accuracy--message" aria-labelledby="phase-accuracy-title">
        <div>
          <h2 id="phase-accuracy-title">Точность по этапам</h2>
          <span role="alert">{errorMessage}</span>
        </div>
        <button type="button" onClick={() => load()}>Повторить</button>
      </section>
    );
  }
  if (!data || !phases.length) {
    return (
      <section className="phase-accuracy phase-accuracy--message" aria-labelledby="phase-accuracy-title">
        <div>
          <h2 id="phase-accuracy-title">Точность по этапам</h2>
          <span role="status">Пока нет данных для графика. Завершите партию - после её сохранения появятся оценки ходов.</span>
        </div>
        <button type="button" onClick={() => load()}>Обновить</button>
      </section>
    );
  }

  const insight = insightFor(phases, data.games_analyzed);
  const selectedErrors = selected?.errors || {};

  return (
    <section className="phase-accuracy" aria-labelledby="phase-accuracy-title">
      <header className="phase-accuracy__header">
        <div>
          <h2 id="phase-accuracy-title">Точность по этапам</h2>
          <p>Все партии за всё время · Maia, PvP и турнир</p>
        </div>
      </header>

      <details className="phase-method">
        <summary>Как считаем точность</summary>
        <p>Первые 10 полных ходов считаем дебютом. С 11-го по 20-й ход к дебюту относим только позиции из книги дебютов.</p>
        <p>В эндшпиле у обеих сторон вместе остаётся до 13 очков фигур, либо у каждой стороны до 13 очков и на доске нет ферзей. Ферзь стоит 9, ладья 5, слон и конь по 3. Остальные позиции после дебюта относятся к миттельшпилю.</p>
        <p>Для каждого хода сравниваем шансы на победу до и после него. При шансах до 15% или от 85% включительно считаем потерю оценки в сантипешках. Усредняем арифметическое и гармоническое средние точности ходов. Ходы без оценки пропускаем.</p>
        <p>Уровень этапа появляется после пяти оценённых ходов минимум в двух партиях. Ниже 50% — очень слабый,
          от 50% — слабый, от 65% — средний, от 80% — сильный, от 90% — очень сильный.</p>
        <p>Сравнение периодов учитывает дату партии. Матчи без даты входят только в итог за всё время.</p>
      </details>
      <div className="phase-accuracy__insight">

        <span>{insight}</span>
      </div>

      {phases.some(phase => phase.accuracy_percent != null) && (
        <AccuracyChart phases={phases} selectedKey={selected?.key} onSelect={setSelectedKey} />
      )}

      <div className="phase-accuracy__summary" role="group" aria-label="Показатели по этапам">
        {phases.map((phase) => (
          <button
            type="button"
            key={phase.key}
            className={`phase-accuracy__summary-item${selected?.key === phase.key ? " is-selected" : ""}`}
            onClick={() => setSelectedKey(phase.key)}
            aria-pressed={selected?.key === phase.key}
          >
            <span>{phase.label}</span>
            <strong>{phase.accuracy_percent == null ? "Мало ходов" : formatPercentValue(phase.accuracy_percent)}</strong>
            <small>{scoredLabel(phase)} · партий {phase.games_count ?? 0}</small>
            <b className="skill-tag" data-level={phase.strength_level}>{levelLabel(phase.strength_level, true)}</b>
          </button>
        ))}
      </div>

      {selected && (
        <div className="phase-accuracy__details" aria-live="polite">
          <div className="phase-accuracy__details-heading">
            <strong>Оценено {selected.moves_scored} из {selected.moves_total}</strong>
            <span>В решённых позициях оценено {selected.moves_decided ?? 0}</span>
            <span>Без оценки {selected.moves_without_eval ?? 0}</span>
          </div>
          {selected.moves_scored > 0 && <div className="phase-quality" aria-hidden="true">
            {["blunder", "mistake", "inaccuracy"].map(key =>
              <span key={key} className={key} style={{width: `${100 * (selectedErrors[key] || 0) / selected.moves_scored}%`}} />)}
          </div>}
          <div className="phase-accuracy__errors">
            <ErrorCount count={Math.max(0, selected.moves_scored - Object.values(selectedErrors).reduce((a,b) => a+b, 0))}
              forms={{ one: "ход без ошибок", few: "хода без ошибок", many: "ходов без ошибок" }} tone="clean" />
            <ErrorCount count={selectedErrors.inaccuracy || 0} forms={{ one: "неточность", few: "неточности", many: "неточностей" }} tone="soft" />
            <ErrorCount count={selectedErrors.mistake || 0} forms={{ one: "ошибка", few: "ошибки", many: "ошибок" }} tone="medium" />
            <ErrorCount count={selectedErrors.blunder || 0} forms={{ one: "грубая ошибка", few: "грубые ошибки", many: "грубых ошибок" }} tone="strong" />
            {selected.errors_per_100_moves != null && (
              <span className="phase-accuracy__error phase-accuracy__error--soft">
                Ошибок на 100 ходов <strong>{selected.errors_per_100_moves}</strong>
              </span>
            )}
          </div>
          <PhasePractice phase={selected} />
        </div>
      )}
      <PhaseComparison phases={phases} comparisons={comparisons} />
    </section>
  );
}
