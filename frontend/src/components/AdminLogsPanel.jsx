import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { fetchAdminAppLogs, fetchAdminAuditLogs } from "../api.js";
import { adminErrorMessage, adminNumberFormat, formatAdminDateTime, pluralRu } from "../adminFormat.js";
import { AdminSegment, AdminSelect, Skeleton } from "./AdminUi.jsx";
import "./AdminLogsPanel.css";

const PERIODS = [
  { value: 1, label: "24 часа" },
  { value: 7, label: "7 дней" },
  { value: 30, label: "30 дней" },
];

const SERVER_LEVELS = [
  { value: "", label: "Все уровни" },
  { value: "INFO", label: "INFO и выше" },
  { value: "WARNING", label: "WARNING и выше" },
  { value: "ERROR", label: "ERROR и выше" },
  { value: "CRITICAL", label: "CRITICAL и выше" },
];

// Компактные чипы сводки над журналом сервера; level=null - «Всего».
const SUMMARY_BLOCKS = [
  { key: "total", label: "Всего", level: null, tone: "total" },
  { key: "INFO", label: "INFO", level: "INFO", tone: "info" },
  { key: "WARNING", label: "WARNING", level: "WARNING", tone: "warning" },
  { key: "ERROR", label: "ERROR", level: "ERROR", tone: "error" },
  { key: "CRITICAL", label: "CRITICAL", level: "CRITICAL", tone: "critical" },
];

const SOURCES = [
  { key: "server", label: "Сервер" },
  { key: "audit", label: "Действия пользователей" },
];

const SERVER_PAGE_SIZE = 50;
const AUDIT_PAGE_SIZE = 25;
// Тихое обновление при возврате на вкладку/окно не чаще, чем раз в минуту.
const SILENT_REFRESH_MS = 60 * 1000;
const fmt = adminNumberFormat;
const formatDate = (value) => formatAdminDateTime(value, { seconds: true });
const logsErrorMessage = (error) => adminErrorMessage(error, {
  forbidden: "Для просмотра логов необходимы права администратора.",
  fallback: "Не удалось загрузить логи.",
});

function useDebouncedValue(value, delay = 350) {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const timer = setTimeout(() => setDebounced(value.trim()), delay);
    return () => clearTimeout(timer);
  }, [value, delay]);
  return debounced;
}

function Periods({ days, onChange, disabled }) {
  return (
    <AdminSegment
      ariaLabel="Период"
      value={days}
      onChange={onChange}
      disabled={disabled}
      options={PERIODS}
    />
  );
}

function SelectField({ label, value, onChange, options, disabled }) {
  return (
    <div className="logs-field">
      <AdminSelect
        value={value || ""}
        onChange={(next) => onChange(next || null)}
        options={options}
        ariaLabel={label}
        disabled={disabled}
      />
    </div>
  );
}

function SearchField({ value, onChange, placeholder, label = "Поиск", disabled }) {
  return (
    <input
      type="search"
      className="admin-search logs-input"
      value={value}
      maxLength={200}
      disabled={disabled}
      placeholder={placeholder}
      aria-label={label}
      onChange={(event) => onChange(event.target.value)}
    />
  );
}

function Pagination({ pagination, loading, onPrev, onNext }) {
  if (!pagination) return null;
  const total = pagination.total || 0;
  const limit = pagination.limit || 1;
  const offset = pagination.offset || 0;
  if (total <= limit && offset === 0) return null;
  const page = Math.floor(offset / limit) + 1;
  const pages = Math.max(1, Math.ceil(total / limit));
  return (
    <nav className="adm-pagination logs-pagination" aria-label="Страницы журнала">
      <button
        type="button"
        className="admin-btn"
        disabled={offset === 0 || loading}
        onClick={onPrev}
      >
        Назад
      </button>
      <span>
        Страница {page} из {pages}
      </span>
      <button
        type="button"
        className="admin-btn"
        disabled={!pagination.has_more || loading}
        onClick={onNext}
      >
        Далее
      </button>
    </nav>
  );
}

function LogsSkeleton() {
  return (
    <div className="logs-skeleton" aria-hidden="true">
      {Array.from({ length: 6 }, (_, index) => (
        <div key={index} className="logs-skeleton__row">
          <Skeleton h={11} w="110px" />
          <Skeleton h={16} w="54px" />
          <Skeleton h={11} w="130px" />
          <Skeleton h={11} w="62%" />
        </div>
      ))}
    </div>
  );
}

function MetaList({ children }) {
  return <dl className="adm-meta-grid logs-meta">{children}</dl>;
}

function MetaItem({ label, children }) {
  return (
    <div>
      <dt>{label}</dt>
      <dd>{children || "—"}</dd>
    </div>
  );
}

function formatMetaValue(value) {
  if (value === null || value === undefined) return "—";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

function UserRef({ userId, login }) {
  if (!userId && !login) return "—";
  const text = login || `#${userId}`;
  if (!userId) return text;
  return (
    <Link to={`/admin?user=${userId}`} className="logs-user-link">
      {text}
    </Link>
  );
}

/* Переключатель источника с полноценным ARIA-tabs: одна остановка Tab,
 * стрелки/Home/End двигают выбор и фокус (roving tabindex). */
function LogsSourceTabs({ source, onChange }) {
  const tabRefs = useRef({});
  const keys = SOURCES.map((item) => item.key);

  const onKeyDown = (event) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const current = Math.max(0, keys.indexOf(source));
    let next = current;
    if (event.key === "Home") next = 0;
    else if (event.key === "End") next = keys.length - 1;
    else if (event.key === "ArrowLeft") next = (current - 1 + keys.length) % keys.length;
    else next = (current + 1) % keys.length;
    const nextKey = keys[next];
    onChange(nextKey);
    tabRefs.current[nextKey]?.focus();
  };

  return (
    <div className="adm-source-tabs logs-source" role="tablist" aria-label="Источник логов" onKeyDown={onKeyDown}>
      {SOURCES.map((item) => {
        const selected = source === item.key;
        return (
          <button
            key={item.key}
            ref={(node) => { tabRefs.current[item.key] = node; }}
            id={`logs-tab-${item.key}`}
            type="button"
            role="tab"
            aria-selected={selected}
            aria-controls={`logs-panel-${item.key}`}
            tabIndex={selected ? 0 : -1}
            className={`adm-source-tab${selected ? " is-active" : ""}`}
            onClick={() => onChange(item.key)}
          >
            {item.label}
          </button>
        );
      })}
    </div>
  );
}

/* Компактные чипы «сколько каких записей» за период. Клик по уровню
 * применяет фильтр «уровень и выше», повторный - сбрасывает. */
function LogsSummary({ summary, level, onLevel }) {
  if (!summary || !summary.by_level) return null;
  const byLevel = summary.by_level || {};
  return (
    <div className="logs-summary adm-level-chips" role="group" aria-label="Количество записей по уровням">
      {SUMMARY_BLOCKS.map((item) => {
        const count = item.level === null ? summary.total : byLevel[item.level];
        const active = item.level === null ? !level : level === item.level;
        return (
          <button
            key={item.key}
            type="button"
            className={`logs-summary__card logs-summary__card--${item.tone} adm-level-chip adm-level-chip--${item.tone}${active ? " is-active" : ""}`}
            aria-pressed={active}
            title={item.level === null ? "Показать все уровни" : `Фильтр: ${item.label} и выше`}
            onClick={() => onLevel(item.level !== null && level === item.level ? null : item.level)}
          >
            <span className="logs-summary__label">{item.label}</span>
            <b className="logs-summary__value">{fmt.format(Number(count || 0))}</b>
          </button>
        );
      })}
    </div>
  );
}

function ActiveChips({ items, onClearAll }) {
  if (items.length === 0) {
    return (
      <div className="adm-chips" role="group" aria-label="Активные фильтры">
        <span className="adm-chips__label">Активные фильтры</span>
        <span className="adm-chips__none">не выбраны</span>
      </div>
    );
  }
  return (
    <div className="adm-chips" role="group" aria-label="Активные фильтры">
      <span className="adm-chips__label">Активные фильтры</span>
      {items.map((item) => (
        <button
          key={item.key}
          type="button"
          className="adm-chip adm-chip--active"
          title="Снять фильтр"
          onClick={item.onClear}
        >
          <span>{item.text}</span>
          <span className="adm-chip__x" aria-hidden="true">×</span>
        </button>
      ))}
      <button type="button" className="adm-link-btn" onClick={onClearAll}>
        Сбросить все
      </button>
    </div>
  );
}

/* HTTP-сводка из access-лога: запросы, 4xx/5xx и топ «код + эндпоинт».
 * Клик по строке ищет путь в журнале (существующий поиск по сообщению). */
function LogsHttpSummary({ http, query, onSearch, loading }) {
  if (!http || !http.requests) return null;
  const byClass = http.by_class || {};
  const fourXx = Number(byClass["4xx"] || 0);
  const fiveXx = Number(byClass["5xx"] || 0);
  const requests = Number(http.requests || 0);
  const okCount = Math.max(0, requests - fourXx - fiveXx);
  const endpoints = http.endpoints || [];
  const pairs = Number(http.pairs ?? endpoints.length);
  return (
    <section className="adm-panel logs-http" aria-label="HTTP-запросы и ошибки за период" aria-busy={loading}>
      <div className="logs-http__head">
        <h2>HTTP-запросы и ошибки</h2>
        <div className="logs-http__chips">
          <span className="logs-http__chip">запросов: {fmt.format(requests)}</span>
          <span className="logs-http__chip logs-http__chip--4xx">4xx: {fmt.format(fourXx)}</span>
          <span className="logs-http__chip logs-http__chip--5xx">5xx: {fmt.format(fiveXx)}</span>
        </div>
      </div>

      {requests > 0 && (
        <div
          className="logs-http__bar"
          role="img"
          aria-label={`Запросов ${requests}: без ошибок ${okCount}, 4xx ${fourXx}, 5xx ${fiveXx}`}
        >
          {okCount > 0 && (
            <span className="logs-http__bar-seg logs-http__bar-seg--ok" style={{ flexGrow: okCount }} />
          )}
          {fourXx > 0 && (
            <span className="logs-http__bar-seg logs-http__bar-seg--4xx" style={{ flexGrow: fourXx }} />
          )}
          {fiveXx > 0 && (
            <span className="logs-http__bar-seg logs-http__bar-seg--5xx" style={{ flexGrow: fiveXx }} />
          )}
        </div>
      )}

      {endpoints.length === 0 ? (
        <p className="logs-http__ok">За период ошибок 4xx и 5xx не было.</p>
      ) : (
        <>
          <ul className="logs-http__list">
            {endpoints.map((item) => {
              const active = Boolean(query) && query === item.path;
              const tone = Number(item.status) >= 500 ? "5xx" : "4xx";
              return (
                <li key={`${item.status}-${item.method}-${item.path}`}>
                  <button
                    type="button"
                    className={`logs-http__row logs-http__row--${tone}${active ? " logs-http__row--active" : ""}`}
                    aria-pressed={active}
                    title={active ? "Сбросить поиск по эндпоинту" : `Найти «${item.path}» в журнале`}
                    onClick={() => onSearch(active ? "" : item.path)}
                  >
                    <span className="logs-http__code">{item.status}</span>
                    <span className="logs-http__endpoint">{item.method} {item.path}</span>
                    <span className="logs-http__count">×{fmt.format(item.count || 0)}</span>
                    <time className="logs-http__time" dateTime={item.last_at}>
                      {formatDate(item.last_at)}
                    </time>
                  </button>
                </li>
              );
            })}
          </ul>
          {pairs > endpoints.length && (
            <p className="logs-http__more">
              И ещё {fmt.format(pairs - endpoints.length)}{" "}
              {pluralRu(pairs - endpoints.length, ["пара", "пары", "пар"])} «код + эндпоинт».
            </p>
          )}
        </>
      )}
    </section>
  );
}

function LogsSummarySkeleton() {
  return (
    <div className="adm-level-chips logs-skeleton-chips" aria-hidden="true">
      {Array.from({ length: 5 }, (_, index) => (
        <Skeleton key={index} h={24} w={76} />
      ))}
    </div>
  );
}

function LogsHttpSkeleton() {
  return (
    <section className="adm-panel logs-http logs-http--skeleton" aria-hidden="true">
      <div className="logs-http__head">
        <Skeleton h={14} w="32%" />
        <Skeleton h={18} w="160px" />
      </div>
      <Skeleton h={6} w="100%" />
      <Skeleton h={30} w="100%" />
      <Skeleton h={30} w="100%" />
    </section>
  );
}

function ServerLogs({ data, loading, error, days, level, query, expanded, setExpanded, onDays, onLevel, onQuery, onRefresh, onPrev, onNext }) {
  const [httpOpen, setHttpOpen] = useState(true);
  const items = data?.items || [];
  const pagination = data?.pagination;
  const http = data?.summary?.http;
  const showHttp = Boolean(http && Number(http.requests || 0) > 0);
  const hasFilters = Boolean(level) || query.trim() !== "";
  const filterChips = [];
  if (level) {
    const label = SERVER_LEVELS.find((option) => option.value === level)?.label || level;
    filterChips.push({ key: "level", text: `Уровень: ${label}`, onClear: () => onLevel(null) });
  }
  if (query.trim()) {
    const trimmed = query.trim();
    filterChips.push({
      key: "query",
      text: `Поиск: ${trimmed.length > 34 ? `${trimmed.slice(0, 34)}…` : trimmed}`,
      onClear: () => onQuery(""),
    });
  }
  return (
    <>
      <section className="adm-panel logs-band" aria-label="Управление журналом сервера">
        <div className="logs-toolbar">
          <Periods days={days} onChange={onDays} />
          <SelectField
            label="Уровень"
            value={level}
            onChange={onLevel}
            options={SERVER_LEVELS}
          />
          <SearchField
            value={query}
            onChange={onQuery}
            placeholder="Текст сообщения, логгер или эндпоинт"
          />
          <button type="button" className="admin-btn" onClick={onRefresh} disabled={loading}>
            Обновить
          </button>
        </div>
        <div className="logs-band__row">
          {loading && !data ? (
            <LogsSummarySkeleton />
          ) : (
            <LogsSummary summary={data?.summary} level={level} onLevel={onLevel} />
          )}
          {showHttp && (
            <button
              type="button"
              className="logs-http-toggle"
              aria-expanded={httpOpen}
              aria-controls={httpOpen ? "logs-http-panel" : undefined}
              title="HTTP-сводка за период"
              onClick={() => setHttpOpen((value) => !value)}
            >
              <span className="logs-http-toggle__title">HTTP</span>
              <span className="logs-http-toggle__meta">
                {fmt.format(Number(http.requests || 0))} запросов · 4xx{" "}
                {fmt.format(Number(http.by_class?.["4xx"] || 0))} · 5xx{" "}
                {fmt.format(Number(http.by_class?.["5xx"] || 0))}
              </span>
              <svg
                className="logs-http-toggle__chev"
                width="10"
                height="6"
                viewBox="0 0 10 6"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <path d="M1 1l4 4 4-4" />
              </svg>
            </button>
          )}
        </div>
        <ActiveChips
          items={filterChips}
          onClearAll={() => {
            onLevel(null);
            onQuery("");
          }}
        />
      </section>

      {httpOpen && (loading && !data ? (
        <div id="logs-http-panel">
          <LogsHttpSkeleton />
        </div>
      ) : showHttp ? (
        <div id="logs-http-panel">
          <LogsHttpSummary
            http={http}
            query={query}
            onSearch={onQuery}
            loading={loading}
          />
        </div>
      ) : null)}

      {error && <div role="alert" className="admin-warning">{error}</div>}

      <section className="adm-panel logs-card journal-panel" aria-busy={loading}>
        <div className="adm-panel__head">
          <h2>Журнал сервера</h2>
          {data && (
            <span className="adm-meta">
              {fmt.format(pagination?.total || 0)}{" "}
              {pluralRu(pagination?.total || 0, ["запись", "записи", "записей"])}
            </span>
          )}
        </div>

        {loading && !data ? (
          <LogsSkeleton />
        ) : items.length === 0 ? (
          <div className="logs-empty adm-empty-state" role="status">
            <strong>
              {!data
                ? "Журнал сервера не загружен"
                : data.available === false
                  ? "Файл журнала ещё не создан"
                  : hasFilters
                    ? "По выбранным фильтрам записей нет"
                    : "За выбранный период записей нет"}
            </strong>
            <span>
              {!data
                ? "Попробуйте обновить страницу."
                : data.available === false
                  ? "Сервер пока не записал ни одной записи."
                  : hasFilters
                    ? "Измените запрос, уровень фильтрации или сбросьте фильтры."
                    : "Проверьте период и уровень фильтрации или обновите данные."}
            </span>
            {data && data.available !== false && hasFilters && (
              <button
                type="button"
                className="admin-btn"
                onClick={() => {
                  onLevel(null);
                  onQuery("");
                }}
              >
                Сбросить фильтры
              </button>
            )}
          </div>
        ) : (
          <div className="adm-tbl-scroll">
            <table className="adm-table log-tbl">
              <thead>
                <tr>
                  <th scope="col">Время</th>
                  <th scope="col">Уровень</th>
                  <th scope="col">Источник</th>
                  <th scope="col">Сообщение</th>
                  <th scope="col"><span className="admin-sr-only">Раскрыть</span></th>
                </tr>
              </thead>
              <tbody>
                {items.map((item, index) => {
                  const key = `${item.created_at}-${item.level}-${item.logger}-${index}`;
                  const isExpanded = expanded === key;
                  const levelClass = String(item.level || "INFO").toLowerCase();
                  const detailId = `server-log-detail-${index}`;
                  return (
                    <Fragment key={key}>
                      <tr className={`log-row log-row--${levelClass}${isExpanded ? " is-open" : ""}`}>
                        <td className="adm-cell-time">
                          <time dateTime={item.created_at}>{formatDate(item.created_at)}</time>
                        </td>
                        <td>
                          <span className={`adm-lvl adm-lvl--${levelClass}`}>{item.level}</span>
                        </td>
                        <td>
                          <code className="log-source" title={item.logger}>{item.logger}</code>
                        </td>
                        <td className="log-c-msg">
                          <span className="adm-cell-msg" title={item.message || ""}>{item.message || "—"}</span>
                        </td>
                        <td className="log-c-chev">
                          <button
                            type="button"
                            className="adm-row-toggle"
                            aria-expanded={isExpanded}
                            aria-controls={isExpanded ? detailId : undefined}
                            aria-label={`${isExpanded ? "Свернуть" : "Раскрыть"} запись: ${item.level} — ${item.message || "без сообщения"}`}
                            onClick={() => setExpanded(isExpanded ? null : key)}
                          >
                            <svg width="12" height="8" viewBox="0 0 12 8" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M1 1.5 6 6.5l5-5" /></svg>
                          </button>
                        </td>
                      </tr>
                      {isExpanded && (
                        <tr id={detailId} className="detail-row">
                          <td colSpan={5}>
                            <div className="adm-log-detail">
                              <div className="adm-log-detail__main">
                                <p className="adm-log-fullmsg">{item.message || "—"}</p>
                                {item.details ? (
                                  <pre className="adm-detail-code" tabIndex={0}>{item.details}</pre>
                                ) : (
                                  <p className="adm-nodetails">
                                    Дополнительных данных и traceback у записи нет.
                                  </p>
                                )}
                              </div>
                              <MetaList>
                                <MetaItem label="Время">{formatDate(item.created_at)}</MetaItem>
                                <MetaItem label="Уровень">{item.level}</MetaItem>
                                <MetaItem label="Логгер"><code>{item.logger}</code></MetaItem>
                              </MetaList>
                            </div>
                          </td>
                        </tr>
                      )}
                    </Fragment>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}

        <Pagination
          pagination={pagination}
          loading={loading}
          onPrev={() => onPrev(SERVER_PAGE_SIZE)}
          onNext={() => onNext(SERVER_PAGE_SIZE)}
        />
      </section>
      <span className="admin-sr-only" aria-live="polite">
        {loading ? "Загрузка журнала" : `Загружено записей: ${items.length}`}
      </span>
    </>
  );
}

function AuditLogs({ data, loading, error, days, category, eventType, query, expanded, setExpanded, onDays, onCategory, onEventType, onQuery, onRefresh, onPrev, onNext }) {
  const items = data?.items || [];
  const pagination = data?.pagination;
  const categories = useMemo(
    () => [
      { value: "", label: "Все категории" },
      ...(data?.filters?.categories || []).map((item) => ({ value: item.key, label: item.label })),
    ],
    [data],
  );
  const eventTypes = useMemo(() => {
    const all = data?.filters?.event_types || [];
    const filtered = category ? all.filter((item) => item.category === category) : all;
    return [
      { value: "", label: "Все события" },
      ...filtered.map((item) => ({ value: item.key, label: item.label })),
    ];
  }, [data, category]);

  const hasFilters = Boolean(category || eventType) || query.trim() !== "";
  const filterChips = [];
  if (category) {
    const label = categories.find((item) => item.value === category)?.label || category;
    filterChips.push({ key: "category", text: `Категория: ${label}`, onClear: () => onCategory(null) });
  }
  if (eventType) {
    const label = eventTypes.find((item) => item.value === eventType)?.label || eventType;
    filterChips.push({ key: "event", text: `Событие: ${label}`, onClear: () => onEventType(null) });
  }
  if (query.trim()) {
    const trimmed = query.trim();
    filterChips.push({
      key: "query",
      text: `Поиск: ${trimmed.length > 34 ? `${trimmed.slice(0, 34)}…` : trimmed}`,
      onClear: () => onQuery(""),
    });
  }

  return (
    <>
      <section className="adm-panel logs-band logs-band--audit" aria-label="Управление журналом действий">
        <div className="logs-toolbar">
          <Periods days={days} onChange={onDays} />
          <SelectField
            label="Категория"
            value={category}
            onChange={onCategory}
            options={categories}
          />
          <SelectField
            label="Событие"
            value={eventType}
            onChange={onEventType}
            options={eventTypes}
          />
          <SearchField
            value={query}
            onChange={onQuery}
            placeholder="Логин, текст события, тип"
          />
          <button type="button" className="admin-btn" onClick={onRefresh} disabled={loading}>
            Обновить
          </button>
        </div>
        <ActiveChips
          items={filterChips}
          onClearAll={() => {
            onCategory(null);
            onEventType(null);
            onQuery("");
          }}
        />
      </section>

      {error && <div role="alert" className="admin-warning">{error}</div>}

      <section className="adm-panel logs-card" aria-busy={loading}>
        <div className="adm-panel__head">
          <h2>Действия пользователей</h2>
          {data && (
            <span className="adm-meta">
              {fmt.format(pagination?.total || 0)}{" "}
              {pluralRu(pagination?.total || 0, ["событие", "события", "событий"])}
            </span>
          )}
        </div>

        {loading && !data ? (
          <LogsSkeleton />
        ) : items.length === 0 ? (
          <div className="logs-empty adm-empty-state" role="status">
            <strong>
              {!data
                ? "Журнал действий не загружен"
                : hasFilters
                  ? "По выбранным фильтрам событий нет"
                  : "За выбранный период событий не зарегистрировано"}
            </strong>
            <span>
              {!data
                ? "Попробуйте обновить страницу."
                : hasFilters
                  ? "Снимите категорию, событие или измените запрос."
                  : "Попробуйте выбрать период пошире или обновите данные."}
            </span>
            {data && hasFilters && (
              <button
                type="button"
                className="admin-btn"
                onClick={() => {
                  onCategory(null);
                  onEventType(null);
                  onQuery("");
                }}
              >
                Сбросить фильтры
              </button>
            )}
          </div>
        ) : (
          <div className="adm-tbl-scroll">
            <table className="adm-table log-tbl audit-tbl">
              <thead>
                <tr>
                  <th scope="col">Время</th>
                  <th scope="col">Категория</th>
                  <th scope="col">Событие</th>
                  <th scope="col">Сообщение</th>
                  <th scope="col">Автор → Цель</th>
                  <th scope="col"><span className="admin-sr-only">Раскрыть</span></th>
                </tr>
              </thead>
              <tbody>
                {items.map((item) => {
                  const isExpanded = expanded === item.id;
                  const metaEntries = Object.entries(item.meta || {});
                  const detailId = `audit-log-detail-${item.id}`;
                  return (
                    <Fragment key={item.id}>
                      <tr className={`log-row log-row--audit${isExpanded ? " is-open" : ""}`}>
                        <td className="adm-cell-time">
                          <time dateTime={item.created_at}>{formatDate(item.created_at)}</time>
                        </td>
                        <td>
                          <span className="adm-tag">{item.category_label}</span>
                        </td>
                        <td>
                          <span className="adm-tag adm-tag--gold">{item.event_label}</span>
                        </td>
                        <td className="log-c-msg">
                          <span className="adm-cell-msg adm-cell-msg--wrap" title={item.summary}>
                            {item.summary}
                          </span>
                        </td>
                        <td>
                          <span className="adm-actor-pair">
                            <span>{item.actor_login || "—"}</span>
                            <span className="adm-actor-pair__arrow" aria-hidden="true">→</span>
                            <span>{item.target_login || "—"}</span>
                          </span>
                        </td>
                        <td className="log-c-chev">
                          <button
                            type="button"
                            className="adm-row-toggle"
                            aria-expanded={isExpanded}
                            aria-controls={isExpanded ? detailId : undefined}
                            aria-label={`${isExpanded ? "Свернуть" : "Раскрыть"} событие: ${item.event_label} — ${item.summary}`}
                            onClick={() => setExpanded(isExpanded ? null : item.id)}
                          >
                            <svg width="12" height="8" viewBox="0 0 12 8" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M1 1.5 6 6.5l5-5" /></svg>
                          </button>
                        </td>
                      </tr>
                      {isExpanded && (
                        <tr id={detailId} className="detail-row">
                          <td colSpan={6}>
                            <div className="adm-log-detail adm-log-detail--audit">
                              <div className="adm-log-detail__main">
                                <div className="adm-log-detail__bar">
                                  <span className="adm-kicker">Описание события</span>
                                  <code>{item.event_type}</code>
                                </div>
                                <p className="adm-log-fullmsg">{item.summary}</p>
                                <div className="adm-log-route">
                                  <span className="adm-chips__label">Автор → Цель</span>
                                  <span className="adm-actor-pair">
                                    <UserRef userId={item.actor_user_id} login={item.actor_login} />
                                    <span className="adm-actor-pair__arrow" aria-hidden="true">→</span>
                                    <UserRef userId={item.target_user_id} login={item.target_login} />
                                  </span>
                                </div>
                              </div>
                              <MetaList>
                                <MetaItem label="Время">{formatDate(item.created_at)}</MetaItem>
                                <MetaItem label="Событие">
                                  {item.event_label} <code>{item.event_type}</code>
                                </MetaItem>
                                <MetaItem label="Автор">
                                  <UserRef userId={item.actor_user_id} login={item.actor_login} />
                                </MetaItem>
                                <MetaItem label="Цель">
                                  <UserRef userId={item.target_user_id} login={item.target_login} />
                                </MetaItem>
                                <MetaItem label="Описание">{item.summary}</MetaItem>
                                {metaEntries.map(([key, value]) => (
                                  <MetaItem key={key} label={key}>
                                    {formatMetaValue(value)}
                                  </MetaItem>
                                ))}
                              </MetaList>
                            </div>
                          </td>
                        </tr>
                      )}
                    </Fragment>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}

        <Pagination
          pagination={pagination}
          loading={loading}
          onPrev={() => onPrev(AUDIT_PAGE_SIZE)}
          onNext={() => onNext(AUDIT_PAGE_SIZE)}
        />
      </section>
    </>
  );
}

export default function AdminLogsPanel() {
  const [source, setSource] = useState("server");

  const [serverDays, setServerDays] = useState(7);
  const [serverLevel, setServerLevel] = useState(null);
  const [serverQuery, setServerQuery] = useState("");
  const [serverOffset, setServerOffset] = useState(0);
  const [serverData, setServerData] = useState(null);
  const [serverLoading, setServerLoading] = useState(true);
  const [serverError, setServerError] = useState("");
  const [serverRevision, setServerRevision] = useState(0);
  const [serverExpanded, setServerExpanded] = useState(null);
  const debouncedServerQuery = useDebouncedValue(serverQuery);

  const [auditDays, setAuditDays] = useState(7);
  const [auditCategory, setAuditCategory] = useState(null);
  const [auditEventType, setAuditEventType] = useState(null);
  const [auditQuery, setAuditQuery] = useState("");
  const [auditOffset, setAuditOffset] = useState(0);
  const [auditData, setAuditData] = useState(null);
  const [auditLoading, setAuditLoading] = useState(true);
  const [auditError, setAuditError] = useState("");
  const [auditRevision, setAuditRevision] = useState(0);
  const [auditExpanded, setAuditExpanded] = useState(null);
  const debouncedAuditQuery = useDebouncedValue(auditQuery);

  // Время последних успешных загрузок - для тихого обновления при возврате на вкладку.
  const lastServerLoadedAt = useRef(0);
  const lastAuditLoadedAt = useRef(0);

  useEffect(() => {
    if (source !== "server") return undefined;
    let active = true;
    setServerLoading(true);
    setServerError("");
    fetchAdminAppLogs({
      days: serverDays,
      level: serverLevel || undefined,
      q: debouncedServerQuery || undefined,
      limit: SERVER_PAGE_SIZE,
      offset: serverOffset,
    })
      .then((result) => {
        if (!active) return;
        setServerData(result);
        lastServerLoadedAt.current = Date.now();
      })
      .catch((err) => {
        if (!active) return;
        // Последнюю удачную выдачу не сбрасываем: при ошибке обновления она остаётся.
        setServerError(logsErrorMessage(err));
      })
      .finally(() => {
        if (active) setServerLoading(false);
      });
    return () => { active = false; };
  }, [source, serverDays, serverLevel, debouncedServerQuery, serverOffset, serverRevision]);

  useEffect(() => {
    if (source !== "audit") return undefined;
    let active = true;
    setAuditLoading(true);
    setAuditError("");
    fetchAdminAuditLogs({
      days: auditDays,
      category: auditCategory || undefined,
      eventType: auditEventType || undefined,
      q: debouncedAuditQuery || undefined,
      limit: AUDIT_PAGE_SIZE,
      offset: auditOffset,
    })
      .then((result) => {
        if (!active) return;
        setAuditData(result);
        lastAuditLoadedAt.current = Date.now();
      })
      .catch((err) => {
        if (!active) return;
        setAuditError(logsErrorMessage(err));
      })
      .finally(() => {
        if (active) setAuditLoading(false);
      });
    return () => { active = false; };
  }, [source, auditDays, auditCategory, auditEventType, debouncedAuditQuery, auditOffset, auditRevision]);

  // Возврат на вкладку/окно спустя > минуты - тихо обновляем текущий источник,
  // не сбивая фильтры и страницу.
  useEffect(() => {
    const onVisibility = () => {
      if (document.visibilityState !== "visible") return;
      const lastLoadedAt = source === "server" ? lastServerLoadedAt.current : lastAuditLoadedAt.current;
      if (Date.now() - lastLoadedAt < SILENT_REFRESH_MS) return;
      if (source === "server") setServerRevision((value) => value + 1);
      else setAuditRevision((value) => value + 1);
    };
    document.addEventListener("visibilitychange", onVisibility);
    return () => document.removeEventListener("visibilitychange", onVisibility);
  }, [source]);

  const handleAuditCategory = (value) => {
    setAuditCategory(value);
    if (value && auditEventType) {
      const event = (auditData?.filters?.event_types || []).find((item) => item.key === auditEventType);
      if (event && event.category !== value) setAuditEventType(null);
    }
    setAuditOffset(0);
  };

  return (
    <section className="logs" aria-label="Логи" aria-busy={source === "server" ? serverLoading : auditLoading}>
      <header className="adm-head logs-head">
        <div>
          <h1>Логи</h1>
        </div>
        <div className="adm-head__actions">
          <LogsSourceTabs source={source} onChange={setSource} />
        </div>
      </header>

      <div
        id={`logs-panel-${source}`}
        className="logs-panel"
        role="tabpanel"
        aria-labelledby={`logs-tab-${source}`}
      >
        {source === "server" ? (
          <ServerLogs
            data={serverData}
            loading={serverLoading}
            error={serverError}
            days={serverDays}
            level={serverLevel}
            query={serverQuery}
            expanded={serverExpanded}
            setExpanded={setServerExpanded}
            onDays={(value) => {
              setServerDays(value);
              setServerOffset(0);
              setServerExpanded(null);
            }}
            onLevel={(value) => {
              setServerLevel(value);
              setServerOffset(0);
              setServerExpanded(null);
            }}
            onQuery={(value) => {
              setServerQuery(value);
              setServerOffset(0);
              setServerExpanded(null);
            }}
            onRefresh={() => {
              setServerExpanded(null);
              setServerRevision((value) => value + 1);
            }}
            onPrev={(size) => {
              setServerOffset((value) => Math.max(0, value - size));
              setServerExpanded(null);
            }}
            onNext={(size) => {
              setServerOffset((value) => value + size);
              setServerExpanded(null);
            }}
          />
        ) : (
          <AuditLogs
            data={auditData}
            loading={auditLoading}
            error={auditError}
            days={auditDays}
            category={auditCategory}
            eventType={auditEventType}
            query={auditQuery}
            expanded={auditExpanded}
            setExpanded={setAuditExpanded}
            onDays={(value) => {
              setAuditDays(value);
              setAuditOffset(0);
              setAuditExpanded(null);
            }}
            onCategory={(value) => {
              handleAuditCategory(value);
              setAuditExpanded(null);
            }}
            onEventType={(value) => {
              setAuditEventType(value);
              setAuditOffset(0);
              setAuditExpanded(null);
            }}
            onQuery={(value) => {
              setAuditQuery(value);
              setAuditOffset(0);
              setAuditExpanded(null);
            }}
            onRefresh={() => {
              setAuditExpanded(null);
              setAuditRevision((value) => value + 1);
            }}
            onPrev={(size) => {
              setAuditOffset((value) => Math.max(0, value - size));
              setAuditExpanded(null);
            }}
            onNext={(size) => {
              setAuditOffset((value) => value + size);
              setAuditExpanded(null);
            }}
          />
        )}
      </div>
    </section>
  );
}
