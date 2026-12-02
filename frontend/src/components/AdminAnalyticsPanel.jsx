import { useEffect, useMemo, useState } from "react";
import { fetchAdminAnalytics } from "../api.js";
import "./AdminAnalyticsPanel.css";

const RU_MONTH = new Intl.DateTimeFormat("ru-RU", { month: "short", year: "2-digit", timeZone: "UTC" });
const fmt = new Intl.NumberFormat("ru-RU");
const COLORS = ["#e3bf79", "#78bb96", "#7cb3d7", "#d692ad", "#a5a1df", "#e2a36f"];

function monthLabel(value) {
  if (!/^\d{4}-\d{2}$/.test(String(value))) return String(value || "");
  return RU_MONTH.format(new Date(`${value}-01T00:00:00Z`));
}

function StatsCard({ label, value, hint }) {
  return (
    <div className="ga-stat">
      <span className="ga-stat__label">{label}</span>
      <strong className="ga-stat__value">{fmt.format(value ?? 0)}</strong>
      <span className="ga-stat__hint">{hint}</span>
    </div>
  );
}

function TimeChart({ rows, field, secondaryField = null, kind = "line", label }) {
  const width = 760;
  const height = 242;
  const left = 44;
  const right = 12;
  const top = 18;
  const bottom = 38;
  const plotW = width - left - right;
  const plotH = height - top - bottom;
  const values = rows.map((row) => Math.max(0, Number(row[field] || 0)));
  const secondValues = secondaryField ? rows.map((row) => Math.max(0, Number(row[secondaryField] || 0))) : [];
  const peak = Math.max(0, ...values, ...secondValues);
  const step = Math.max(1, Math.ceil(peak / 4));
  const maxY = step * 4;
  const n = Math.max(rows.length, 1);
  const barW = Math.min(42, (plotW / n) * 0.62);
  const x = (index) => kind === "bar"
    ? left + ((index + 0.5) / n) * plotW
    : left + (rows.length === 1 ? plotW / 2 : (index / (rows.length - 1)) * plotW);
  const y = (value) => top + plotH * (1 - value / maxY);
  const points = values.map((value, i) => `${x(i)},${y(value)}`).join(" ");
  const secondPoints = secondValues.map((value, i) => `${x(i)},${y(value)}`).join(" ");
  const firstX = x(0);
  const lastX = x(Math.max(0, rows.length - 1));
  const area = rows.length > 0
    ? `M ${firstX} ${top + plotH} L ${points.replaceAll(" ", " L ")} L ${lastX} ${top + plotH} Z`
    : "";
  const labelEvery = n <= 6 ? 1 : n <= 12 ? 2 : 4;

  return (
    <div className="ga-chart-scroller">
      <svg className="ga-chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${label}, по месяцам`}>
        <defs>
          <linearGradient id={`ga-area-${field}`} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#77b894" stopOpacity="0.34" />
            <stop offset="100%" stopColor="#77b894" stopOpacity="0.025" />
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
        {kind === "line" && rows.length > 0 && <>
          <path d={area} fill={`url(#ga-area-${field})`} />
          <polyline points={points} fill="none" stroke="#77c19b" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" />
          {secondaryField && <polyline points={secondPoints} fill="none" stroke="#e3bf79" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" />}
        </>}
        {rows.map((row, i) => (
          <g key={row.month}>
            {kind === "bar" ? (
              <rect x={x(i) - barW / 2} y={y(values[i])} width={barW} height={Math.max(0, top + plotH - y(values[i]))} rx="5" fill="#d9b677" />
            ) : (
              <circle cx={x(i)} cy={y(values[i])} r="4" fill="#e2c489" stroke="#214336" strokeWidth="2" />
            )}
            {secondaryField && <circle cx={x(i)} cy={y(secondValues[i])} r="4" fill="#e3bf79" stroke="#214336" strokeWidth="2"><title>{`${monthLabel(row.month)}: играли ${fmt.format(secondValues[i])}`}</title></circle>}
            <title>{`${monthLabel(row.month)}: ${fmt.format(values[i])}`}</title>
            {(i % labelEvery === 0 || i === rows.length - 1) && (
              <text x={x(i)} y={height - 13} textAnchor="middle" className="ga-chart__month">{monthLabel(row.month)}</text>
            )}
          </g>
        ))}
      </svg>
    </div>
  );
}

function ModesChart({ modes, total }) {
  if (!total) return <p className="ga-empty">За выбранный период на сервере нет сохранённых партий.</p>;
  return (
    <div className="ga-modes">
      {modes.map((mode, index) => {
        const percent = total ? (100 * mode.count) / total : 0;
        return (
          <div className="ga-mode" key={mode.name}>
            <div className="ga-mode__head">
              <span><i className="ga-mode__dot" style={{ backgroundColor: COLORS[index % COLORS.length] }} />{mode.name}</span>
              <strong>{fmt.format(mode.count)} <small>({percent.toFixed(1)}%)</small></strong>
            </div>
            <div className="ga-mode__track" role="meter" aria-label={`${mode.name}: ${fmt.format(mode.count)} партий`} aria-valuemin={0} aria-valuemax={total} aria-valuenow={mode.count}>
              <div className="ga-mode__fill" style={{ width: `${percent}%`, backgroundColor: COLORS[index % COLORS.length] }} />
            </div>
          </div>
        );
      })}
    </div>
  );
}

function readableError(error) {
  const status = error?.response?.status;
  if (status === 401) return "Сессия истекла. Войдите снова.";
  if (status === 403) return "Для просмотра аналитики необходимы права администратора.";
  return error?.response?.data?.detail || error?.message || "Не удалось загрузить аналитику.";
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
      .catch((err) => { if (active) { setData(null); setError(readableError(err)); } })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [months, revision]);

  const rows = useMemo(() => data?.months || [], [data]);
  const totals = data?.totals || {};
  const period = data?.period;

  return (
    <section className="ga" aria-label="Аналитика платформы">
      <header className="ga-head">
        <div>
          <div className="ga-eyebrow">GIGACHESS · СТАТИСТИКА</div>
          <h1>Аналитика платформы</h1>
          <p>Посещения, регистрации и сохранённые партии по календарным месяцам.</p>
        </div>
        <div className="ga-actions">
          <label htmlFor="ga-months">Период</label>
          <select id="ga-months" value={months} onChange={(event) => setMonths(Number(event.target.value))}>
            <option value={6}>6 месяцев</option>
            <option value={12}>12 месяцев</option>
            <option value={24}>24 месяца</option>
          </select>
          <button type="button" onClick={() => setRevision((n) => n + 1)} disabled={loading}>Обновить</button>
        </div>
      </header>
      {error && <div role="alert" className="ga-error">{error}</div>}
      {loading && <div role="status" className="ga-loading">Загружаем статистику…</div>}
      {!loading && data && <>
        <p className="ga-period">Данные за {monthLabel(period.from)} — {monthLabel(period.to)} · включая текущий неполный месяц</p>
        <div className="ga-stats">
          <StatsCard label="Пользователей всего" value={totals.users} hint="Текущие аккаунты" />
          <StatsCard label="Новых пользователей" value={totals.new_users} hint="За выбранный период" />
          <StatsCard label="Играли за месяц" value={totals.players_this_month} hint="Уникальные игроки с сохранённой партией" />
          <StatsCard label="Сохранённых партий" value={totals.saved_games} hint="За выбранный период" />
        </div>
        <div className="ga-panels">
          <article className="ga-card ga-card--wide">
            <div className="ga-card__heading">
              <div><h2>Активность по месяцам</h2><p>Уникальные посетители и игроки с сохранённой партией</p></div>
              <div className="ga-legends"><span className="ga-series-legend"><i className="ga-series-legend__green" />Посетили</span><span className="ga-series-legend"><i className="ga-series-legend__gold" />Играли</span></div>
            </div>
            <TimeChart rows={rows} field="active_users" secondaryField="players_with_games" label="Активность пользователей: посещали и играли" />
          </article>
          <article className="ga-card">
            <div className="ga-card__heading"><div><h2>Новые регистрации</h2><p>Количество новых аккаунтов за месяц</p></div></div>
            <TimeChart rows={rows} field="new_users" kind="bar" label="Регистрации" />
          </article>
          <article className="ga-card">
            <div className="ga-card__heading"><div><h2>Рост базы пользователей</h2><p>Накопительное количество существующих аккаунтов</p></div></div>
            <TimeChart rows={rows} field="total_users" label="Всего пользователей" />
          </article>
          <article className="ga-card ga-card--wide">
            <div className="ga-card__heading"><div><h2>Игры по режимам</h2><p>Распределение сохранённых на сервере партий по движку соперника</p></div><strong className="ga-card__total">{fmt.format(totals.saved_games)} партий</strong></div>
            <ModesChart modes={data.game_modes || []} total={totals.saved_games || 0} />
          </article>
        </div>
        <footer className="ga-footnote">
          <strong>Как считаются показатели:</strong> зелёная линия означает отмеченное посещение (включая обновление сессии), золотая — уникальных пользователей с сохранённой партией. Исторический рост отражает существующие аккаунты (удалённые не учитываются). Игры подсчитаны только по таблице <code>games</code> — локальные записи браузера не включены. В текущей реализации клиент отправляет завершённые партии с движком Maia3; другие режимы появятся в диаграмме, когда их партии начнут сохраняться сервером.
        </footer>
      </>}
    </section>
  );
}
