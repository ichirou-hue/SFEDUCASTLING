import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { fetchAdminAppLogs, fetchAdminAuditLogs } from "../api.js";
import { adminErrorMessage, adminNumberFormat, formatAdminDateTime } from "../adminFormat.js";
import { Skeleton } from "./AdminUi.jsx";
import "./AdminLogsPanel.css";

const PERIODS = [
  { days: 1, label: "24 часа" },
  { days: 7, label: "7 дней" },
  { days: 30, label: "30 дней" },
];

const SERVER_LEVELS = [
  { value: "", label: "Все уровни" },
  { value: "INFO", label: "INFO и выше" },
  { value: "WARNING", label: "WARNING и выше" },
  { value: "ERROR", label: "ERROR и выше" },
  { value: "CRITICAL", label: "CRITICAL и выше" },
];

// Блоки сводки над журналом сервера; level=null - «Всего» (сброс фильтра).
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
    <div className="logs-segment" role="group" aria-label="Период">
      {PERIODS.map((option) => (
        <button
          key={option.days}
          type="button"
          className={`logs-segment__btn${days === option.days ? " logs-segment__btn--active" : ""}`}
          aria-pressed={days === option.days}
          disabled={disabled}
          onClick={() => onChange(option.days)}
        >
          {option.label}
        </button>
      ))}
    </div>
  );
}

function SelectField({ label, value, onChange, options, disabled }) {
  return (
    <label className="logs-field">
      <span>{label}</span>
      <select
        className="logs-select"
        value={value || ""}
        disabled={disabled}
        onChange={(event) => onChange(event.target.value || null)}
      >
        {options.map((option) => (
          <option key={option.value} value={option.value}>
            {option.label}
          </option>
        ))}
      </select>
    </label>
  );
}

function SearchField({ value, onChange, placeholder, label = "Поиск", disabled }) {
  return (
    <label className="logs-field logs-field--search">
      <span>{label}</span>
      <input
        type="search"
        className="logs-input"
        value={value}
        maxLength={200}
        disabled={disabled}
        placeholder={placeholder}
        onChange={(event) => onChange(event.target.value)}
      />
    </label>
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
    <div className="logs-pagination">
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
    </div>
  );
}

function LogsSkeleton() {
  return (
    <div className="logs-skeleton" aria-hidden="true">
      {Array.from({ length: 6 }, (_, index) => (
        <div key={index} className="logs-skeleton__row">
          <Skeleton h={14} w="16%" />
          <Skeleton h={20} w="10%" />
          <Skeleton h={14} w="44%" />
        </div>
      ))}
    </div>
  );
}

function MetaList({ children }) {
  return <dl className="logs-meta">{children}</dl>;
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
    <div className="logs-source" role="tablist" aria-label="Источник логов" onKeyDown={onKeyDown}>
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
            className={`logs-source__btn${selected ? " logs-source__btn--active" : ""}`}
            onClick={() => onChange(item.key)}
          >
            {item.label}
          </button>
        );
      })}
    </div>
  );
}

/* Блоки «сколько каких записей» за период + поиск (сводка с бэкенда).
 * Клик по уровню применяет фильтр «уровень и выше», повторный - сбрасывает. */
function LogsSummary({ summary, level, onLevel }) {
  if (!summary || !summary.by_level) return null;
  const byLevel = summary.by_level || {};
  return (
    <div className="logs-summary" role="group" aria-label="Количество записей по уровням">
      {SUMMARY_BLOCKS.map((item) => {
        const count = item.level === null ? summary.total : byLevel[item.level];
        const active = item.level === null ? !level : level === item.level;
        return (
          <button
            key={item.key}
            type="button"
            className={`logs-summary__card logs-summary__card--${item.tone}${active ? " logs-summary__card--active" : ""}`}
            aria-pressed={active}
            title={item.level === null ? "Показать все уровни" : `Фильтр: ${item.label} и выше`}
            onClick={() => onLevel(item.level !== null && level === item.level ? null : item.level)}
          >
            <span className="logs-summary__label">{item.label}</span>
            <strong className="logs-summary__value">{fmt.format(Number(count || 0))}</strong>
          </button>
        );
      })}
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
  const endpoints = http.endpoints || [];
  const pairs = Number(http.pairs ?? endpoints.length);
  return (
    <article className="logs-http" aria-label="HTTP-запросы и ошибки за период" aria-busy={loading}>
      <div className="logs-http__head">
        <div>
          <h2>HTTP-запросы и ошибки</h2>
          <p>Коды ответов из access-лога за период. Клик по строке ищет эндпоинт в журнале.</p>
        </div>
        <div className="logs-http__chips">
          <span className="logs-http__chip">запросов: {fmt.format(http.requests || 0)}</span>
          <span className="logs-http__chip logs-http__chip--4xx">4xx: {fmt.format(fourXx)}</span>
          <span className="logs-http__chip logs-http__chip--5xx">5xx: {fmt.format(fiveXx)}</span>
        </div>
      </div>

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
              И ещё {fmt.format(pairs - endpoints.length)} пар «код + эндпоинт».
            </p>
          )}
        </>
      )}
    </article>
  );
}

function ServerLogs({ data, loading, error, days, level, query, expanded, setExpanded, onDays, onLevel, onQuery, onRefresh, onPrev, onNext }) {
  const items = data?.items || [];
  const pagination = data?.pagination;
  return (
    <>
      <LogsSummary summary={data?.summary} level={level} onLevel={onLevel} />
      <LogsHttpSummary
        http={data?.summary?.http}
        query={query}
        onSearch={onQuery}
        loading={loading}
      />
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
          placeholder="Текст сообщения или имя логгера"
        />
        <button type="button" className="admin-btn" onClick={onRefresh} disabled={loading}>
          Обновить
        </button>
      </div>

      {error && <div role="alert" className="admin-warning">{error}</div>}

      <article className="logs-card" aria-busy={loading}>
        <div className="logs-card__heading">
          <div>
            <h2>Журнал сервера</h2>
            <p>
              Вывод приложения и uvicorn. Файл ротируется автоматически; показываются
              записи выбранного периода, новые сверху.
            </p>
          </div>
          {data && (
            <span className="logs-count">
              {fmt.format(pagination?.total || 0)} записей
            </span>
          )}
        </div>

        {loading && !data ? (
          <LogsSkeleton />
        ) : items.length === 0 ? (
          <p className="logs-empty">
            {data && data.available === false
              ? "Файл журнала ещё не создан: сервер пока не записал ни одной записи."
              : "За выбранный период записей нет."}
          </p>
        ) : (
          <ul className="logs-list">
            {items.map((item, index) => {
              const key = `${item.created_at}-${item.level}-${item.logger}-${index}`;
              const isExpanded = expanded === key;
              const levelClass = String(item.level || "INFO").toLowerCase();
              return (
                <li key={key} className={`logs-row logs-row--${levelClass}`}>
                  <button
                    type="button"
                    className="logs-row__summary"
                    aria-expanded={isExpanded}
                    onClick={() => setExpanded(isExpanded ? null : key)}
                  >
                    <time className="logs-row__time" dateTime={item.created_at}>
                      {formatDate(item.created_at)}
                    </time>
                    <span className={`logs-level logs-level--${levelClass}`}>{item.level}</span>
                    <span className="logs-row__source">{item.logger}</span>
                    <span className="logs-row__message">{item.message || "—"}</span>
                    <span className="logs-row__chevron" aria-hidden="true">
                      {isExpanded ? "▴" : "▾"}
                    </span>
                  </button>
                  {isExpanded && (
                    <div className="logs-row__details">
                      <pre className="logs-row__full">
                        {item.details ? `${item.message}\n${item.details}` : item.message}
                      </pre>
                      <MetaList>
                        <MetaItem label="Время">{formatDate(item.created_at)}</MetaItem>
                        <MetaItem label="Уровень">{item.level}</MetaItem>
                        <MetaItem label="Логгер">{item.logger}</MetaItem>
                      </MetaList>
                    </div>
                  )}
                </li>
              );
            })}
          </ul>
        )}

        <Pagination
          pagination={pagination}
          loading={loading}
          onPrev={() => onPrev(SERVER_PAGE_SIZE)}
          onNext={() => onNext(SERVER_PAGE_SIZE)}
        />
      </article>
      <span className="logs-sr-only" aria-live="polite">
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

  return (
    <>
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

      {error && <div role="alert" className="admin-warning">{error}</div>}

      <article className="logs-card" aria-busy={loading}>
        <div className="logs-card__heading">
          <div>
            <h2>Действия пользователей</h2>
            <p>
              Входы и регистрация, изменения профиля и админские действия. Старые
              записи удаляются по сроку хранения.
            </p>
          </div>
          {data && (
            <span className="logs-count">
              {fmt.format(pagination?.total || 0)} событий
            </span>
          )}
        </div>

        {loading && !data ? (
          <LogsSkeleton />
        ) : items.length === 0 ? (
          <p className="logs-empty">
            {category || eventType || query
              ? "По выбранным фильтрам событий нет."
              : "За выбранный период событий не зарегистрировано."}
          </p>
        ) : (
          <ul className="logs-list">
            {items.map((item) => {
              const isExpanded = expanded === item.id;
              const metaEntries = Object.entries(item.meta || {});
              return (
                <li key={item.id} className="logs-row logs-row--audit">
                  <button
                    type="button"
                    className="logs-row__summary"
                    aria-expanded={isExpanded}
                    onClick={() => setExpanded(isExpanded ? null : item.id)}
                  >
                    <time className="logs-row__time" dateTime={item.created_at}>
                      {formatDate(item.created_at)}
                    </time>
                    <span className="logs-badge logs-badge--category">{item.category_label}</span>
                    <span className="logs-badge logs-badge--event">{item.event_label}</span>
                    <span className="logs-row__message">{item.summary}</span>
                    <span className="logs-row__chevron" aria-hidden="true">
                      {isExpanded ? "▴" : "▾"}
                    </span>
                  </button>
                  {isExpanded && (
                    <div className="logs-row__details">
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
                  )}
                </li>
              );
            })}
          </ul>
        )}

        <Pagination
          pagination={pagination}
          loading={loading}
          onPrev={() => onPrev(AUDIT_PAGE_SIZE)}
          onNext={() => onNext(AUDIT_PAGE_SIZE)}
        />
      </article>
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
    return () => {
      active = false;
    };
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
    return () => {
      active = false;
    };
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
      <header className="logs-head">
        <div>
          <span className="admin-kicker">Диагностика</span>
          <h1>Логи</h1>
          <p>Журнал сервера и журнал действий пользователей.</p>
        </div>
        <LogsSourceTabs source={source} onChange={setSource} />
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
