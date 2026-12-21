import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { fetchAdminAnalytics } from "../api.js";
import { adminErrorMessage, adminNumberFormat } from "../adminFormat.js";
import { Skeleton, StatCard } from "./AdminUi.jsx";
import "./AdminAnalyticsPanel.css";

const RU_MONTH = new Intl.DateTimeFormat("ru-RU", { month: "short", year: "2-digit", timeZone: "UTC" });
const fmt = adminNumberFormat;
const COLORS = ["#e3bf79", "#78bb96", "#7cb3d7", "#d692ad", "#a5a1df", "#e2a36f"];
const PERIODS = [6, 12, 24];

function monthLabel(value) {
  if (!/^\d{4}-\d{2}$/.test(String(value))) return String(value || "");
  return RU_MONTH.format(new Date(`${value}-01T00:00:00Z`));
}

/*
 * Плавная кривая между точками: монотонная кубическая интерполяция
 * (Fritsch-Carlson). В отличие от Catmull-Rom не даёт «перелётов»:
 * плоские участки остаются плоскими, рост не проваливается ниже
 * базовой линии - кривая не выходит за пределы соседних точек.
 */
function smoothPath(points) {
  const count = points.length;
  if (count === 0) return "";
  if (count === 1) return `M ${points[0].x.toFixed(2)} ${points[0].y.toFixed(2)}`;

  // Шаги по X и наклоны сегментов.
  const dx = [];
  const slope = [];
  for (let i = 0; i < count - 1; i++) {
    const h = points[i + 1].x - points[i].x;
    dx.push(h);
    slope.push(h === 0 ? 0 : (points[i + 1].y - points[i].y) / h);
  }

  // Тангенсы Fritsch-Carlson: на смене направления - ноль,
  // на монотонном участке - гармонически взвешенный наклон.
  const tangents = new Array(count);
  tangents[0] = slope[0];
  tangents[count - 1] = slope[count - 2];
  for (let i = 1; i < count - 1; i++) {
    if (slope[i - 1] * slope[i] <= 0) {
      tangents[i] = 0;
    } else {
      const w1 = 2 * dx[i] + dx[i - 1];
      const w2 = dx[i] + 2 * dx[i - 1];
      tangents[i] = (3 * (dx[i - 1] + dx[i])) / (w2 / slope[i - 1] + w1 / slope[i]);
    }
  }

  // Контрольные точки Безье из тангенсов.
  let d = `M ${points[0].x.toFixed(2)} ${points[0].y.toFixed(2)}`;
  for (let i = 0; i < count - 1; i++) {
    const h = dx[i] / 3;
    const c1x = points[i].x + h;
    const c1y = points[i].y + tangents[i] * h;
    const c2x = points[i + 1].x - h;
    const c2y = points[i + 1].y - tangents[i + 1] * h;
    d += ` C ${c1x.toFixed(2)} ${c1y.toFixed(2)} ${c2x.toFixed(2)} ${c2y.toFixed(2)} ${points[i + 1].x.toFixed(2)} ${points[i + 1].y.toFixed(2)}`;
  }
  return d;
}

// Подписи месяцев - равномерным шагом от последнего (актуального)
// месяца назад: текущий месяц всегда подписан, «жмущихся пар» нет.
function monthLabelEvery(count) {
  return count <= 6 ? 1 : count <= 12 ? 2 : 4;
}

/* Микро-график тренда для KPI-карточки. */
function Sparkline({ rows, field, tone = "green" }) {
  const width = 132;
  const height = 38;
  const values = rows.map((row) => Math.max(0, Number(row[field] || 0)));
  const n = values.length;
  if (n === 0) return null;
  const max = Math.max(1, ...values);
  const x = (i) => ((i + 0.5) / n) * width;
  const y = (v) => height - 3 - (v / max) * (height - 8);
  const pts = values.map((value, i) => ({ x: x(i), y: y(value) }));
  const line = smoothPath(pts);
  const area = `${line} L ${x(n - 1).toFixed(2)} ${height} L ${x(0).toFixed(2)} ${height} Z`;
  return (
    <svg
      className={`ga-spark ga-spark--${tone}`}
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="none"
      aria-hidden="true"
    >
      <path className="ga-spark__area" d={area} />
      <path className="ga-spark__line" d={line} />
    </svg>
  );
}

/* KPI-карточка: значение + дельта + спарклайн тренда. */
function KpiCard({ label, value, delta = null, spark = null }) {
  const deltaClass =
    delta > 0 ? " ga-kpi__delta--up" : delta < 0 ? " ga-kpi__delta--down" : "";
  return (
    <div className="ga-kpi">
      <div className="ga-kpi__top">
        <span className="ga-kpi__label">{label}</span>
        {delta != null && delta !== 0 && (
          <span className={`ga-kpi__delta${deltaClass}`}>
            {delta > 0 ? `↑${delta}` : `↓${-delta}`}
          </span>
        )}
      </div>
      <strong className="ga-kpi__value">{value}</strong>
      {spark}
    </div>
  );
}

/*
 * Hero-график «Активность»: полная ширина, плавные кривые, перекрестие
 * и всплывающая карточка со значениями месяца при наведении.
 */
function HeroChart({ rows }) {
  const width = 760;
  const height = 320;
  const left = 48;
  const right = 16;
  const top = 24;
  const bottom = 44;
  const plotW = width - left - right;
  const plotH = height - top - bottom;
  const n = Math.max(rows.length, 1);
  const visited = rows.map((row) => Math.max(0, Number(row.active_users || 0)));
  const played = rows.map((row) => Math.max(0, Number(row.players_with_games || 0)));
  const peak = Math.max(0, ...visited, ...played);
  const step = Math.max(1, Math.ceil(peak / 4));
  const maxY = step * 4;
  const x = (i) => left + ((i + 0.5) / n) * plotW;
  const y = (v) => top + plotH * (1 - v / maxY);
  const visitedPts = visited.map((value, i) => ({ x: x(i), y: y(value) }));
  const playedPts = played.map((value, i) => ({ x: x(i), y: y(value) }));
  const visitedLine = smoothPath(visitedPts);
  const playedLine = smoothPath(playedPts);
  const visitedArea = `${visitedLine} L ${x(n - 1).toFixed(2)} ${top + plotH} L ${x(0).toFixed(2)} ${top + plotH} Z`;
  const labelEvery = monthLabelEvery(n);
  const isMonthLabeled = (i) => (n - 1 - i) % labelEvery === 0;
  // Наведение: индекс месяца + пиксельные координаты точки относительно
  // контейнера (устойчиво к горизонтальному скроллу на узких экранах).
  // Работает с мышью, касанием (pointer) и клавиатурой (стрелки на обёртке).
  const wrapRef = useRef(null);
  const svgRef = useRef(null);
  const [hover, setHover] = useState(null);

  const hoverAt = (index) => {
    const svgEl = svgRef.current;
    const wrapEl = wrapRef.current;
    if (!rows.length || !svgEl || !wrapEl) return;
    const safeIndex = Math.max(0, Math.min(n - 1, index));
    const svgRect = svgEl.getBoundingClientRect();
    const wrapRect = wrapEl.getBoundingClientRect();
    if (!svgRect.width || !wrapRect.width) return;
    const pointLeft = (x(safeIndex) / width) * svgRect.width + (svgRect.left - wrapRect.left);
    const pointTop =
      (Math.min(y(visited[safeIndex]), y(played[safeIndex])) / height) * svgRect.height +
      (svgRect.top - wrapRect.top);
    setHover({ index: safeIndex, left: pointLeft, top: pointTop });
  };

  const onPlotPointer = (event) => {
    const svgEl = svgRef.current;
    if (!svgEl || !rows.length) return;
    const svgRect = svgEl.getBoundingClientRect();
    if (!svgRect.width) return;
    const px = ((event.clientX - svgRect.left) / svgRect.width) * width;
    const index = Math.max(0, Math.min(n - 1, Math.floor(((px - left) / plotW) * n)));
    hoverAt(index);
  };

  const onChartKeyDown = (event) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End", "Escape"].includes(event.key)) return;
    if (event.key === "Escape") {
      setHover(null);
      return;
    }
    event.preventDefault();
    if (!rows.length) return;
    if (hover == null) {
      hoverAt(event.key === "Home" ? 0 : n - 1);
      return;
    }
    let next = hover.index;
    if (event.key === "Home") next = 0;
    else if (event.key === "End") next = n - 1;
    else if (event.key === "ArrowLeft") next = Math.max(0, hover.index - 1);
    else next = Math.min(n - 1, hover.index + 1);
    hoverAt(next);
  };

  const fx = hover != null && x(hover.index) / width > 0.75;
  const fy = hover != null &&
    Math.min(y(visited[hover.index]), y(played[hover.index])) / height < 0.28;

  return (
    <div
      className="ga-hero__wrap"
      ref={wrapRef}
      tabIndex={0}
      role="group"
      aria-label="График активности по месяцам. Стрелки влево и вправо переключают месяц."
      onKeyDown={onChartKeyDown}
      onBlur={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget)) setHover(null);
      }}
    >
      <svg
        ref={svgRef}
        className="ga-chart ga-hero__chart"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label="Активность пользователей по месяцам: посещали и играли"
      >
        <defs>
          <linearGradient id="ga-hero-area" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" className="ga-chart__area-a" />
            <stop offset="100%" className="ga-chart__area-b" />
          </linearGradient>
        </defs>
        {[0, 1, 2, 3, 4].map((tick) => {
          const count = tick * step;
          const pos = y(count);
          return (
            <g key={tick}>
              <line x1={left} x2={width - right} y1={pos} y2={pos} className="ga-chart__grid" />
              <text x={left - 10} y={pos + 4} textAnchor="end" className="ga-chart__tick">{fmt.format(count)}</text>
            </g>
          );
        })}
        {rows.map((row, i) => isMonthLabeled(i) && (
          <line key={`guide-${row.month}`} x1={x(i)} x2={x(i)} y1={top} y2={top + plotH} className="ga-chart__guide" />
        ))}
        <path d={visitedArea} fill="url(#ga-hero-area)" />
        <path d={visitedLine} className="ga-chart__line ga-chart__line--green" fill="none" strokeWidth="3.5" strokeLinecap="round" />
        <path d={playedLine} className="ga-chart__line ga-chart__line--gold" fill="none" strokeWidth="3.5" strokeLinecap="round" />
        {rows.map((row, i) => (
          <g key={`dot-${row.month}`}>
            <circle cx={x(i)} cy={y(played[i])} r="3.5" className="ga-chart__pt ga-chart__pt--gold" strokeWidth="1.8" />
            <circle cx={x(i)} cy={y(visited[i])} r="3.5" className="ga-chart__pt ga-chart__pt--green" strokeWidth="1.8" />
          </g>
        ))}
        {hover != null && rows[hover.index] != null && (
          <g className="ga-hero__cross">
            <line x1={x(hover.index)} x2={x(hover.index)} y1={top} y2={top + plotH} />
            <circle cx={x(hover.index)} cy={y(visited[hover.index])} r="6" className="ga-chart__pt ga-chart__pt--green" strokeWidth="2.4" />
            <circle cx={x(hover.index)} cy={y(played[hover.index])} r="6" className="ga-chart__pt ga-chart__pt--gold" strokeWidth="2.4" />
          </g>
        )}
        {rows.map((row, i) => isMonthLabeled(i) && (
          <text key={`month-${row.month}`} x={x(i)} y={height - 13} textAnchor="middle" className="ga-chart__month">{monthLabel(row.month)}</text>
        ))}
        {/* Прозрачная подложка ловит наведение/касание по всему полю. */}
        <rect
          x={left}
          y={top}
          width={plotW}
          height={plotH}
          fill="transparent"
          onPointerMove={onPlotPointer}
          onPointerDown={onPlotPointer}
          onPointerLeave={(event) => {
            // На тач-экранах pointerleave приходит сразу после тапа -
            // подсказка должна остаться видимой до следующего касания.
            if (event.pointerType !== "touch") setHover(null);
          }}
        />
      </svg>
      {hover != null && rows[hover.index] != null && (
        <div
          className={[
            "ga-hero__tip",
            fx ? "ga-hero__tip--fx" : "",
            fy ? "ga-hero__tip--fy" : "",
          ].filter(Boolean).join(" ")}
          style={{ left: hover.left, top: hover.top }}
        >
          <strong>{monthLabel(rows[hover.index].month)}</strong>
          <span><i className="ga-hero__tip-dot ga-hero__tip-dot--green" />Посетили: {fmt.format(visited[hover.index])}</span>
          <span><i className="ga-hero__tip-dot ga-hero__tip-dot--gold" />Играли: {fmt.format(played[hover.index])}</span>
        </div>
      )}
      <span className="ga-sr-only" aria-live="polite">
        {hover != null && rows[hover.index] != null
          ? `${monthLabel(rows[hover.index].month)}: посетили ${fmt.format(visited[hover.index])}, играли ${fmt.format(played[hover.index])}`
          : ""}
      </span>
    </div>
  );
}

/*
 * Вторичные графики (половина ширины): столбики регистраций и плавная
 * линия роста базы. Подписи и направляющие - как в hero.
 */
function TimeChart({ rows, field, kind = "line", label }) {
  const width = 1150;
  const height = 200;
  const left = 48;
  const right = 16;
  const top = 16;
  const bottom = 36;
  const plotW = width - left - right;
  const plotH = height - top - bottom;
  const values = rows.map((row) => Math.max(0, Number(row[field] || 0)));
  const peak = Math.max(0, ...values);
  const step = Math.max(1, Math.ceil(peak / 4));
  const maxY = step * 4;
  const n = Math.max(rows.length, 1);
  const barW = Math.min(42, (plotW / n) * 0.62);
  // Единая шкала X - центры «слотов»: подписи месяцев не обрезаются краем.
  const x = (index) => left + ((index + 0.5) / n) * plotW;
  const y = (value) => top + plotH * (1 - value / maxY);
  const pts = values.map((value, i) => ({ x: x(i), y: y(value) }));
  const linePath = smoothPath(pts);
  const areaPath = n > 0
    ? `${linePath} L ${x(n - 1).toFixed(2)} ${top + plotH} L ${x(0).toFixed(2)} ${top + plotH} Z`
    : "";
  const labelEvery = monthLabelEvery(n);
  const isMonthLabeled = (index) => (n - 1 - index) % labelEvery === 0;

  return (
    <div className="ga-chart-scroller">
      <svg className="ga-chart ga-chart--wide" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${label}, по месяцам`}>
        <defs>
          <linearGradient id={`ga-area-${field}`} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" className="ga-chart__area-a" />
            <stop offset="100%" className="ga-chart__area-b" />
          </linearGradient>
        </defs>
        {[0, 1, 2, 3, 4].map((tick) => {
          const count = tick * step;
          const pos = y(count);
          return (
            <g key={tick}>
              <line x1={left} x2={width - right} y1={pos} y2={pos} className="ga-chart__grid" />
              <text x={left - 10} y={pos + 4} textAnchor="end" className="ga-chart__tick">{fmt.format(count)}</text>
            </g>
          );
        })}
        {rows.map((row, i) => isMonthLabeled(i) && (
          <line key={`guide-${row.month}`} x1={x(i)} x2={x(i)} y1={top} y2={top + plotH} className="ga-chart__guide" />
        ))}
        {kind === "line" && rows.length > 0 && <>
          <path d={areaPath} fill={`url(#ga-area-${field})`} />
          <path d={linePath} className="ga-chart__line ga-chart__line--green" fill="none" strokeWidth="3.5" strokeLinecap="round" />
        </>}
        {rows.map((row, i) => (
          <g key={row.month} className="ga-chart__point">
            {kind === "bar" ? (
              <rect className="ga-chart__bar" x={x(i) - barW / 2} y={y(values[i])} width={barW} height={Math.max(0, top + plotH - y(values[i]))} rx="5" />
            ) : (
              <>
                <circle className="ga-chart__hit" cx={x(i)} cy={y(values[i])} r="13" fill="transparent">
                  <title>{`${monthLabel(row.month)}: ${fmt.format(values[i])}`}</title>
                </circle>
                <circle className="ga-chart__dot" cx={x(i)} cy={y(values[i])} r="4" strokeWidth="2" />
              </>
            )}
            <title>{`${monthLabel(row.month)}: ${fmt.format(values[i])}`}</title>
            {isMonthLabeled(i) && (
              <text x={x(i)} y={height - 13} textAnchor="middle" className="ga-chart__month">{monthLabel(row.month)}</text>
            )}
          </g>
        ))}
      </svg>
    </div>
  );
}

/* Игры по режимам: одна сегмент-полоса + чипы-легенда. */
function ModesBar({ modes, total }) {
  if (!total) return <p className="ga-empty">За выбранный период на сервере нет сохранённых партий.</p>;
  return (
    <div className="ga-modesbar">
      <div
        className="ga-modesbar__track"
        role="meter"
        aria-label={`Сохранённых партий за период: ${fmt.format(total)}`}
        aria-valuemin={0}
        aria-valuemax={total}
        aria-valuenow={total}
      >
        {modes.map((mode, index) => {
          const percent = total ? (100 * mode.count) / total : 0;
          return (
            <div
              key={mode.name}
              className="ga-modesbar__seg"
              title={`${mode.name}: ${fmt.format(mode.count)} (${percent.toFixed(1)}%)`}
              style={{ width: `${percent}%`, backgroundColor: COLORS[index % COLORS.length] }}
            />
          );
        })}
      </div>
      <div className="ga-modesbar__legend">
        {modes.map((mode, index) => {
          const percent = total ? (100 * mode.count) / total : 0;
          return (
            <span key={mode.name} className="ga-modesbar__chip">
              <i style={{ backgroundColor: COLORS[index % COLORS.length] }} />
              <span className="ga-modesbar__name">{mode.name}</span>
              <strong>{fmt.format(mode.count)}</strong>
              <small>{Math.round(percent)}%</small>
            </span>
          );
        })}
      </div>
    </div>
  );
}

function AnalyticsSkeleton() {
  return (
    <>
      <div className="ga-stats" aria-hidden="true">
        {Array.from({ length: 4 }, (_, index) => (
          <div key={index} className="ga-kpi">
            <Skeleton h={11} w="52%" mb={9} />
            <Skeleton h={26} w="38%" mb={12} />
            <Skeleton h={36} w="100%" />
          </div>
        ))}
      </div>
      <article className="ga-card" aria-hidden="true">
        <Skeleton h={17} w="30%" mb={16} />
        <Skeleton h={230} w="100%" />
      </article>
      <div className="ga-panels" aria-hidden="true">
        {Array.from({ length: 2 }, (_, index) => (
          <article key={index} className="ga-card">
            <Skeleton h={17} w="34%" mb={16} />
            <Skeleton h={170} w="100%" />
          </article>
        ))}
      </div>
    </>
  );
}

export default function AdminAnalyticsPanel() {
  const [months, setMonths] = useState(12);
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [revision, setRevision] = useState(0);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    fetchAdminAnalytics(months)
      .then((result) => { if (active) setData(result); })
      .catch((err) => {
        if (!active) return;
        // Старые данные не сбрасываем: при обновлении/ошибке дашборд не мигает.
        setError(adminErrorMessage(err, {
          forbidden: "Для просмотра аналитики необходимы права администратора.",
          fallback: "Не удалось загрузить аналитику.",
        }));
      })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [months, revision]);

  const rows = useMemo(() => data?.months || [], [data]);
  const totals = data?.totals || {};
  const pvp = data?.pvp;
  const period = data?.period;

  // Дельта «играли за месяц» к предыдущему месяцу - из уже загруженного ряда.
  const playedDelta = useMemo(() => {
    if (rows.length < 2) return null;
    const series = rows.map((row) => Number(row.players_with_games || 0));
    return series[series.length - 1] - series[series.length - 2];
  }, [rows]);

  return (
    <section className="ga" aria-label="Аналитика платформы" aria-busy={loading}>
      <header className="ga-head">
        <h1>Аналитика платформы</h1>
        <div className="ga-actions">
          <div className="ga-segment" role="group" aria-label="Период статистики">
            {PERIODS.map((option) => (
              <button
                key={option}
                type="button"
                className={`ga-segment__btn${months === option ? " ga-segment__btn--active" : ""}`}
                aria-pressed={months === option}
                onClick={() => setMonths(option)}
              >
                {option} мес
              </button>
            ))}
          </div>
          <button type="button" onClick={() => setRevision((n) => n + 1)} disabled={loading}>
            Обновить
          </button>
        </div>
      </header>

      {error && <div role="alert" className="ga-error">{error}</div>}
      {loading && !data && <AnalyticsSkeleton />}
      {data && <>
        {period?.from && period?.to && (
          <p className="ga-period">Данные за {monthLabel(period.from)} — {monthLabel(period.to)}</p>
        )}

        <div className="ga-stats" aria-label="Сводка за период">
          <KpiCard
            label="Пользователей всего"
            value={fmt.format(totals.users)}
            spark={<Sparkline rows={rows} field="total_users" />}
          />
          <KpiCard
            label="Новых пользователей"
            value={fmt.format(totals.new_users)}
            spark={<Sparkline rows={rows} field="new_users" />}
          />
          <KpiCard
            label="Играли за месяц"
            value={fmt.format(totals.players_this_month)}
            delta={playedDelta}
            spark={<Sparkline rows={rows} field="players_with_games" tone="gold" />}
          />
          <KpiCard
            label="Сохранённых партий"
            value={fmt.format(totals.saved_games)}
            spark={<Sparkline rows={rows} field="saved_games" />}
          />
        </div>

        <div className="ga-panels">
          <article className="ga-card ga-card--wide">
            <div className="ga-card__heading">
              <div><h2>Активность по месяцам</h2><p>Уникальные посетители и игроки с сохранённой партией</p></div>
              <div className="ga-legends">
                <span className="ga-series-legend"><i className="ga-series-legend__green" />Посетили</span>
                <span className="ga-series-legend"><i className="ga-series-legend__gold" />Играли</span>
              </div>
            </div>
            <HeroChart rows={rows} />
          </article>

          <article className="ga-card ga-card--wide">
            <div className="ga-card__heading"><div><h2>Новые регистрации</h2><p>Количество новых аккаунтов за месяц</p></div></div>
            <TimeChart rows={rows} field="new_users" kind="bar" label="Регистрации" />
          </article>

          <article className="ga-card ga-card--wide">
            <div className="ga-card__heading"><div><h2>Рост базы пользователей</h2><p>Накопительное количество существующих аккаунтов</p></div></div>
            <TimeChart rows={rows} field="total_users" label="Всего пользователей" />
          </article>

          <article className="ga-card ga-card--wide">
            <div className="ga-card__heading">
              <div><h2>PvP-статистика</h2><p>Партии между игроками за выбранный период</p></div>
            </div>
            {pvp && pvp.games > 0 ? (
              <>
                <div className="ga-pvp-metrics">
                  <StatCard label="PvP-партий" value={fmt.format(pvp.games)} />
                  <StatCard label="Уникальных игроков" value={fmt.format(pvp.players)} />
                  <StatCard label="Ничьих" value={fmt.format(pvp.draws)} />
                </div>
                <TimeChart rows={rows} field="pvp_games" kind="bar" label="PvP-партии" />
                {(pvp.top_players || []).length > 0 && (
                  <div className="ga-pvp-top">
                    {(pvp.top_players || []).map((player, index) => (
                      <Link
                        key={player.user_id}
                        to={`/admin?user=${player.user_id}`}
                        className="ga-pvp-chip"
                        title={`Открыть профиль: ${player.login}`}
                      >
                        <span className="ga-pvp-chip__rank">{index + 1}</span>
                        <span className="ga-pvp-chip__name">{player.login}</span>
                        <strong>{fmt.format(player.games)}</strong>
                      </Link>
                    ))}
                  </div>
                )}
              </>
            ) : (
              <p className="ga-empty">За выбранный период PvP-партий нет.</p>
            )}
          </article>

          <article className="ga-card ga-card--wide">
            <div className="ga-card__heading">
              <div><h2>Игры по режимам</h2><p>Распределение сохранённых на сервере партий по движку соперника</p></div>
              <strong className="ga-card__total">{fmt.format(totals.saved_games)} партий</strong>
            </div>
            <ModesBar modes={data.game_modes || []} total={totals.saved_games || 0} />
          </article>
        </div>

        <details className="ga-footnote">
          <summary>Как считаются показатели</summary>
          <p>
            Зелёная линия означает отмеченное посещение (включая обновление сессии), золотая —
            уникальных пользователей с сохранённой партией. Исторический рост отражает существующие
            аккаунты (удалённые не учитываются). Игры подсчитаны только по таблице <code>games</code> —
            локальные записи браузера не включены. В текущей реализации клиент отправляет завершённые
            партии с движком Maia3; другие режимы появятся в диаграмме, когда их партии начнут
            сохраняться сервером.
          </p>
        </details>
      </>}
    </section>
  );
}
