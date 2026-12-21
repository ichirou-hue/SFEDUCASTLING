import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { fetchAdminAiOverview } from "../api.js";
import { adminErrorMessage, adminNumberFormat, formatAdminDateTime } from "../adminFormat.js";
import { Skeleton } from "./AdminUi.jsx";
import "./AdminAiPanel.css";

const PERIODS = [
  { days: 1, label: "24 часа" },
  { days: 7, label: "7 дней" },
  { days: 30, label: "30 дней" },
];
const PAGE_SIZE = 25;
// Тихое обновление при возврате фокуса на окно не чаще, чем раз в минуту.
const SILENT_REFRESH_MS = 60 * 1000;
const fmt = adminNumberFormat;
const formatDate = (value) => formatAdminDateTime(value, { seconds: true });

function BreakdownCard({ title, hint, field, items, active, onSelect }) {
  return (
    <article className="ai-card">
      <div className="ai-card__heading">
        <h2>{title}</h2>
        <p>{hint}</p>
      </div>
      {items.length === 0 ? (
        <p className="ai-empty ai-empty--compact">За выбранный период ошибок нет.</p>
      ) : (
        <div className="ai-breakdown">
          {items.map((item) => {
            const key = item[field];
            const selectable = key !== null && key !== undefined;
            const selected = selectable && active === key;
            return (
              <button
                key={`${field}-${key ?? "none"}`}
                type="button"
                className={`ai-breakdown__row${selected ? " ai-breakdown__row--active" : ""}`}
                aria-pressed={selected}
                disabled={!selectable}
                onClick={() => onSelect(selected ? null : key)}
                title={`${item.label}: ${fmt.format(item.count)}`}
              >
                <span className="ai-breakdown__name">{item.label}</span>
                <span className="ai-breakdown__meta">
                  <small>{item.last_error_at ? formatDate(item.last_error_at) : "—"}</small>
                  <strong>{fmt.format(item.count)}</strong>
                </span>
              </button>
            );
          })}
        </div>
      )}
    </article>
  );
}

function ModulesGrid({ modules }) {
  return (
    <div className="ai-modules">
      {modules.map((module) => {
        const status = module.loaded ? "loaded" : module.configured ? "idle" : "off";
        const statusLabel = module.loaded
          ? "Активен"
          : module.configured
            ? "Настроен"
            : "Не настроен";
        return (
          <article key={module.key} className={`ai-module ai-module--${status}`}>
            <div className="ai-module__head">
              <strong>{module.label}</strong>
              <span className={`ai-module__status ai-module__status--${status}`}>
                <i aria-hidden="true" />
                {statusLabel}
              </span>
            </div>
            {module.model && <code className="ai-module__model">{module.model}</code>}
            <p>{module.note}</p>
          </article>
        );
      })}
    </div>
  );
}

function AiSkeleton() {
  return (
    <>
      <div className="ai-stats" aria-hidden="true">
        {Array.from({ length: 4 }, (_, index) => (
          <div key={index} className="admin-stat admin-stat--lg">
            <Skeleton h={11} w="54%" />
            <Skeleton h={30} w="38%" />
            <Skeleton h={12} w="68%" />
          </div>
        ))}
      </div>
      <div className="ai-panels" aria-hidden="true">
        {Array.from({ length: 3 }, (_, index) => (
          <article key={index} className="ai-card">
            <Skeleton h={16} w="42%" mb={12} />
            <Skeleton h={12} w="70%" mb={16} />
            <Skeleton h={110} w="100%" />
          </article>
        ))}
      </div>
      <article className="ai-card" aria-hidden="true">
        <Skeleton h={16} w="28%" mb={16} />
        {Array.from({ length: 4 }, (_, index) => (
          <Skeleton key={index} h={46} w="100%" mb={8} />
        ))}
      </article>
    </>
  );
}

export default function AdminAiPanel() {
  const [days, setDays] = useState(7);
  const [component, setComponent] = useState(null);
  const [provider, setProvider] = useState(null);
  const [category, setCategory] = useState(null);
  const [httpStatus, setHttpStatus] = useState(null);
  const [offset, setOffset] = useState(0);
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [revision, setRevision] = useState(0);
  const [expandedId, setExpandedId] = useState(null);
  // Время последней успешной загрузки - для тихого обновления при возврате на вкладку.
  const lastLoadedAt = useRef(0);

  // Смена фильтра/периода начинает список с первой страницы и сворачивает
  // раскрытую ошибку: её id может совпасть с другой строкой на новой выборке.
  const resetPage = () => {
    setOffset(0);
    setExpandedId(null);
  };

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    fetchAdminAiOverview({
      days,
      component: component || undefined,
      provider: provider || undefined,
      category: category || undefined,
      httpStatus: httpStatus ?? undefined,
      limit: PAGE_SIZE,
      offset,
    })
      .then((result) => {
        if (!active) return;
        setData(result);
        lastLoadedAt.current = Date.now();
      })
      .catch((err) => {
        if (!active) return;
        // Предыдущую сводку не сбрасываем - при ошибке обновления остаётся последняя удачная.
        setError(adminErrorMessage(err, {
          forbidden: "Для просмотра ошибок ИИ необходимы права администратора.",
          fallback: "Не удалось загрузить ошибки ИИ.",
        }));
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => { active = false; };
  }, [days, component, provider, category, httpStatus, offset, revision]);

  // Вернулись на вкладку/окно спустя > минуты - тихо подтягиваем свежие ошибки.
  useEffect(() => {
    const onVisibility = () => {
      if (document.visibilityState !== "visible") return;
      if (Date.now() - lastLoadedAt.current < SILENT_REFRESH_MS) return;
      setRevision((value) => value + 1);
    };
    document.addEventListener("visibilitychange", onVisibility);
    return () => document.removeEventListener("visibilitychange", onVisibility);
  }, []);

  const summary = data?.summary || {};
  const pagination = data?.pagination || { total: 0, limit: PAGE_SIZE, offset: 0, has_more: false };
  const errors = data?.errors || [];
  const activeFilters = [
    component && { key: "component", label: "Компонент", value: component },
    provider && { key: "provider", label: "Провайдер", value: provider },
    category && { key: "category", label: "Тип", value: category },
    httpStatus != null && { key: "httpStatus", label: "HTTP", value: httpStatus },
  ].filter(Boolean);

  const filterLabels = useMemo(() => ({
    component: Object.fromEntries((summary.by_component || []).map((item) => [item.component, item.label])),
    provider: Object.fromEntries((summary.by_provider || []).map((item) => [item.provider, item.label])),
    category: Object.fromEntries((summary.by_category || []).map((item) => [item.category, item.label])),
    httpStatus: Object.fromEntries(
      (summary.by_http_status || [])
        .filter((item) => item.http_status != null)
        .map((item) => [item.http_status, item.label]),
    ),
  }), [summary]);

  const clearFilter = (key) => {
    if (key === "component") setComponent(null);
    if (key === "provider") setProvider(null);
    if (key === "category") setCategory(null);
    if (key === "httpStatus") setHttpStatus(null);
    resetPage();
  };

  const lastErrorAt = summary.last_error_at;

  return (
    <section className="ai" aria-label="Ошибки ИИ-модулей" aria-busy={loading}>
      <header className="ai-head">
        <div>
          <span className="admin-kicker">Диагностика</span>
          <h1>Ошибки ИИ</h1>
          <p>Сбои чата, объяснений ходов, Maia3, Stockfish и распознавания доски.</p>
        </div>
        <div className="ai-actions">
          <div className="ai-segment" role="group" aria-label="Период статистики">
            {PERIODS.map((option) => (
              <button
                key={option.days}
                type="button"
                className={`ai-segment__btn${days === option.days ? " ai-segment__btn--active" : ""}`}
                aria-pressed={days === option.days}
                onClick={() => { setDays(option.days); resetPage(); }}
              >
                {option.label}
              </button>
            ))}
          </div>
          <button
            type="button"
            className="admin-btn"
            onClick={() => setRevision((n) => n + 1)}
            disabled={loading}
          >
            Обновить
          </button>
        </div>
      </header>

      {error && <div role="alert" className="admin-warning">{error}</div>}
      {loading && !data && <AiSkeleton />}

      {data && (
        <>
          <div className="ai-stats" aria-label="Сводка ошибок">
            <article className="admin-stat admin-stat--lg admin-stat--accent">
              <span className="admin-stat__label">Ошибок за период</span>
              <strong className="admin-stat__value">{fmt.format(summary.total || 0)}</strong>
              <span className="admin-stat__hint">
                Компонентов с ошибками: {fmt.format(summary.components_with_errors || 0)}
              </span>
            </article>
            <article className="admin-stat admin-stat--lg">
              <span className="admin-stat__label">За последние 24 часа</span>
              <strong className="admin-stat__value">{fmt.format(summary.last_24h || 0)}</strong>
              <span className="admin-stat__hint">Независимо от выбранного периода</span>
            </article>
            <article className="admin-stat admin-stat--lg">
              <span className="admin-stat__label">Последняя ошибка</span>
              <strong className="admin-stat__value ai-stat__date">{formatDate(lastErrorAt)}</strong>
              <span className="admin-stat__hint">Всего типов ошибок: {fmt.format((summary.by_category || []).length)}</span>
            </article>
            <article className="admin-stat admin-stat--lg">
              <span className="admin-stat__label">Хранение журнала</span>
              <strong className="admin-stat__value">{fmt.format(data.retention_days || 0)} дн.</strong>
              <span className="admin-stat__hint">Старые записи удаляются автоматически</span>
            </article>
          </div>

          <div className="ai-panels">
            <BreakdownCard
              title="По компонентам"
              hint="Где произошёл сбой. Нажмите на строку, чтобы отфильтровать список."
              field="component"
              items={summary.by_component || []}
              active={component}
              onSelect={(value) => { setComponent(value); resetPage(); }}
            />
            <BreakdownCard
              title="По провайдерам"
              hint="Модель или внешний сервис, вернувший ошибку."
              field="provider"
              items={summary.by_provider || []}
              active={provider}
              onSelect={(value) => { setProvider(value); resetPage(); }}
            />
            <BreakdownCard
              title="По типам"
              hint="Нормализованная причина сбоя."
              field="category"
              items={summary.by_category || []}
              active={category}
              onSelect={(value) => { setCategory(value); resetPage(); }}
            />
            <BreakdownCard
              title="По HTTP-статусам"
              hint="Код ответа внешней LLM. HTTP 2xx — ответ формально успешен, но сломан внутри."
              field="http_status"
              items={summary.by_http_status || []}
              active={httpStatus}
              onSelect={(value) => { setHttpStatus(value); resetPage(); }}
            />
          </div>

          <article className="ai-card">
            <div className="ai-card__heading">
              <h2>Состояние ИИ-модулей</h2>
              <p>Настройки из окружения; статус «Активен» означает, что модель уже загружена в процесс, «Настроен» — задана в окружении.</p>
            </div>
            <ModulesGrid modules={data.modules || []} />
          </article>

          <article className="ai-card">
            <div className="ai-card__heading ai-card__heading--row">
              <div>
                <h2>Последние ошибки</h2>
                <p>
                  Показано {errors.length ? fmt.format(pagination.offset + 1) : 0}–
                  {fmt.format(pagination.offset + errors.length)} из {fmt.format(pagination.total || 0)}
                </p>
              </div>
              {activeFilters.length > 0 && (
                <div className="ai-filters" aria-label="Активные фильтры">
                  {activeFilters.map((filter) => (
                    <button
                      key={filter.key}
                      type="button"
                      className="ai-filter-chip"
                      onClick={() => clearFilter(filter.key)}
                      title="Сбросить фильтр"
                    >
                      {filter.label}: {filterLabels[filter.key]?.[filter.value] || filter.value}
                      <span aria-hidden="true">×</span>
                    </button>
                  ))}
                  <button
                    type="button"
                    className="ai-filter-clear"
                    onClick={() => {
                      setComponent(null);
                      setProvider(null);
                      setCategory(null);
                      setHttpStatus(null);
                      resetPage();
                    }}
                  >
                    Сбросить все
                  </button>
                </div>
              )}
            </div>

            {errors.length === 0 ? (
              <p className="ai-empty">
                {activeFilters.length > 0 || summary.total > 0
                  ? "По выбранным фильтрам ошибок нет."
                  : "За выбранный период ошибок ИИ не зарегистрировано."}
              </p>
            ) : (
              <ul className="ai-errors">
                {errors.map((item) => {
                  const expanded = expandedId === item.id;
                  const metaEntries = Object.entries(item.meta || {});
                  return (
                    <li key={item.id} className={`ai-error${expanded ? " ai-error--expanded" : ""}`}>
                      <button
                        type="button"
                        className="ai-error__summary"
                        aria-expanded={expanded}
                        onClick={() => setExpandedId(expanded ? null : item.id)}
                      >
                        <span className="ai-error__time">{formatDate(item.created_at)}</span>
                        <span className="ai-error__badges">
                          <span className={`ai-badge ai-badge--component ai-badge--${item.component}`}>
                            {item.component_label}
                          </span>
                          <span className="ai-badge ai-badge--provider">{item.provider_label}</span>
                          <span className="ai-badge ai-badge--category">{item.category_label}</span>
                          {item.http_status != null && (
                            <span
                              className={`ai-badge ai-badge--http ${
                                item.http_status < 400 ? "ai-badge--http-warning" : "ai-badge--http-error"
                              }`}
                            >
                              HTTP {item.http_status}
                            </span>
                          )}
                        </span>
                        <span className="ai-error__message">{item.message}</span>
                        <span className="ai-error__chevron" aria-hidden="true">{expanded ? "▴" : "▾"}</span>
                      </button>
                      {expanded && (
                        <div className="ai-error__details">
                          <pre className="ai-error__full">{item.message}</pre>
                          <dl className="ai-error__meta">
                            <div>
                              <dt>HTTP-статус</dt>
                              <dd>{item.http_status != null ? item.http_status_label : "—"}</dd>
                            </div>
                            <div><dt>Endpoint</dt><dd>{item.endpoint || "—"}</dd></div>
                            <div><dt>Тип исключения</dt><dd>{item.error_type || "—"}</dd></div>
                            <div>
                              <dt>Пользователь</dt>
                              <dd>
                                {item.user_id ? (
                                  <Link to={`/admin?user=${item.user_id}`} className="ai-error__user">
                                    {item.user_login || `#${item.user_id}`}
                                  </Link>
                                ) : "—"}
                              </dd>
                            </div>
                            <div><dt>Request ID</dt><dd>{item.request_id || "—"}</dd></div>
                            {metaEntries.map(([key, value]) => (
                              <div key={key}>
                                <dt>{key}</dt>
                                <dd>{typeof value === "object" ? JSON.stringify(value) : String(value)}</dd>
                              </div>
                            ))}
                          </dl>
                        </div>
                      )}
                    </li>
                  );
                })}
              </ul>
            )}

            {(pagination.total > PAGE_SIZE || offset > 0) && (
              <div className="ai-pagination">
                <button
                  type="button"
                  className="admin-btn"
                  disabled={offset === 0 || loading}
                  onClick={() => {
                    setExpandedId(null);
                    setOffset((value) => Math.max(0, value - PAGE_SIZE));
                  }}
                >
                  Назад
                </button>
                <span>
                  Страница {Math.floor(offset / PAGE_SIZE) + 1} из{" "}
                  {Math.max(1, Math.ceil((pagination.total || 0) / PAGE_SIZE))}
                </span>
                <button
                  type="button"
                  className="admin-btn"
                  disabled={!pagination.has_more || loading}
                  onClick={() => {
                    setExpandedId(null);
                    setOffset((value) => value + PAGE_SIZE);
                  }}
                >
                  Далее
                </button>
              </div>
            )}
          </article>

          <details className="ai-footnote">
            <summary>Что попадает в журнал</summary>
            <p>
              Записываются ошибки обращений к Gigachess и резервной LLM, загрузки и ходов Maia3,
              расчётов Stockfish, объяснения ходов и распознавания доски LLaVA. Для HTTP-ошибок
              сохраняется код ответа, включая 200 с некорректным или пустым телом. Секреты, ключи и
              токены вырезаются до сохранения; длинные сообщения обрезаются. Запись ошибок
              выполняется в фоне и не влияет на ответы пользователям.
            </p>
          </details>
        </>
      )}
    </section>
  );
}
