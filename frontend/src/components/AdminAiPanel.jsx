import VisionPanel from "./VisionPanel.jsx";
import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { fetchAdminAiOverview } from "../api.js";
import { adminErrorMessage, adminNumberFormat, formatAdminDateTime, pluralRu } from "../adminFormat.js";
import { AdminSegment, Skeleton } from "./AdminUi.jsx";
import "./AdminAiPanel.css";

const PERIODS = [
  { value: 1, label: "24 часа" },
  { value: 7, label: "7 дней" },
  { value: 30, label: "30 дней" },
];
const PAGE_SIZE = 25;
// Тихое обновление при возврате фокуса на окно не чаще, чем раз в минуту.
const SILENT_REFRESH_MS = 60 * 1000;
const fmt = adminNumberFormat;
const formatDate = (value) => formatAdminDateTime(value, { seconds: true });

function periodLabel(days) {
  if (days === 1) return "за 24 часа";
  if (days === 30) return "за 30 дней";
  return `за ${days} дней`;
}

function BreakdownColumn({ title, field, items, active, onSelect }) {
  const total = items.reduce((sum, item) => sum + Number(item.count || 0), 0);
  return (
    <div className="ai-brk-col">
      <h3>{title}</h3>
      {items.length === 0 ? (
        <p className="ai-empty-compact">За выбранный период ошибок нет.</p>
      ) : (
        <div className="ai-brk">
          {items.map((item) => {
            const key = item[field];
            const selectable = key !== null && key !== undefined;
            const selected = selectable && active === key;
            const percent = total > 0 ? Math.round((100 * Number(item.count || 0)) / total) : 0;
            return (
              <button
                key={`${field}-${key ?? "none"}`}
                type="button"
                className={`ai-brk__row${selected ? " is-active" : ""}`}
                aria-pressed={selected}
                disabled={!selectable}
                onClick={() => onSelect(selected ? null : key, item.label)}
                title={`${item.label}: ${fmt.format(item.count)}`}
              >
                <span className="ai-brk__top">
                  <span className="ai-brk__label" title={item.label}>{item.label}</span>
                  <span className="ai-brk__count">
                    {fmt.format(item.count)}
                    <small>{percent}%</small>
                  </span>
                </span>
                <span className="ai-brk__track" aria-hidden="true">
                  <span style={{ width: `${percent}%` }} />
                </span>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}

function ModulesGrid({ modules }) {
  return (
    <div className="ai-modules-grid">
      {modules.map((module) => {
        const status = module.loaded ? "loaded" : module.configured ? "idle" : "off";
        const tone = module.loaded ? "green" : module.configured ? "gold" : "muted";
        const statusLabel = module.loaded
          ? "Активен"
          : module.configured
            ? "Настроен"
            : "Не настроен";
        return (
          <article key={module.key} className={`ai-module ai-module--${status}`}>
            <div className="ai-module__head">
              <strong>{module.label}</strong>
              <span className={`ai-module__status ai-module__status--${tone}`}>
                <i aria-hidden="true" />
                {statusLabel}
              </span>
            </div>
            {module.model && <code className="ai-module__model">{module.model}</code>}
          </article>
        );
      })}
    </div>
  );
}

function AiSkeleton() {
  return (
    <div className="ai-stack" aria-hidden="true">
      <div className="adm-kpi adm-kpi--five">
        {Array.from({ length: 5 }, (_, index) => (
          <div key={index} className="adm-kpi__cell">
            <Skeleton h={9} w="55%" mb={7} />
            <Skeleton h={20} w="42%" mb={5} />
            <Skeleton h={9} w="68%" />
          </div>
        ))}
      </div>
      <div className="adm-panel">
        <Skeleton h={15} w="30%" mb={10} />
        <div className="ai-modules-grid">
          {Array.from({ length: 5 }, (_, index) => (
            <div key={index} className="ai-module">
              <Skeleton h={13} w="58%" mb={6} />
              <Skeleton h={10} w="42%" />
            </div>
          ))}
        </div>
      </div>
      <div className="adm-panel">
        <Skeleton h={15} w="30%" mb={12} />
        <Skeleton h={110} w="100%" />
      </div>
      <div className="adm-panel">
        <Skeleton h={15} w="24%" mb={12} />
        {Array.from({ length: 4 }, (_, index) => (
          <Skeleton key={index} h={34} w="100%" mb={6} />
        ))}
      </div>
    </div>
  );
}

function httpStatusTone(status) {
  if (status == null) return "";
  if (status >= 500) return " adm-tag--red";
  if (status >= 400) return " adm-tag--warn";
  return " adm-tag--gold";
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
  const [pickedLabels, setPickedLabels] = useState({});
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
  const modules = data?.modules || [];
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

  const clearAllFilters = () => {
    setComponent(null);
    setProvider(null);
    setCategory(null);
    setHttpStatus(null);
    setPickedLabels({});
    resetPage();
  };

  const selectFilter = (key, value, label) => {
    const setters = {
      component: setComponent,
      provider: setProvider,
      category: setCategory,
      httpStatus: setHttpStatus,
    };
    if (value != null && label) {
      setPickedLabels((prev) => ({ ...prev, [key]: label }));
    }
    setters[key](value);
    resetPage();
  };

  const lastErrorAt = summary.last_error_at;
  const periodText = periodLabel(days);

  return (
    <section className="ai" aria-label="Ошибки ИИ-модулей" aria-busy={loading}>
      <header className="adm-head ai-head">
        <div>
          <h1>Ошибки ИИ</h1>
          {data && (
            <p className="adm-lead">
              {fmt.format(summary.total || 0)} {pluralRu(summary.total || 0, ["ошибка", "ошибки", "ошибок"])}{" "}
              {periodText} · {fmt.format(summary.components_with_errors || 0)}{" "}
              {pluralRu(summary.components_with_errors || 0, ["компонент", "компонента", "компонентов"])} ·
              журнал {fmt.format(data.retention_days || 0)} дн.
            </p>
          )}
        </div>
        <div className="adm-head__actions">
          <AdminSegment
            ariaLabel="Период статистики"
            value={days}
            onChange={(value) => { setDays(value); resetPage(); }}
            options={PERIODS}
          />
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
        <div className="ai-stack" aria-busy={loading}>
          <div className="adm-kpi adm-kpi--five" role="group" aria-label="Сводка ошибок ИИ">
            <div className="adm-kpi__cell">
              <span className="adm-kpi__label">Ошибок за период</span>
              <strong className="adm-kpi__value">{fmt.format(summary.total || 0)}</strong>
            </div>
            <div className="adm-kpi__cell">
              <span className="adm-kpi__label">За последние 24 часа</span>
              <strong className="adm-kpi__value">{fmt.format(summary.last_24h || 0)}</strong>
            </div>
            <div className="adm-kpi__cell">
              <span className="adm-kpi__label">Последняя ошибка</span>
              <strong className="adm-kpi__value ai-kpi__date">
                {lastErrorAt ? formatAdminDateTime(lastErrorAt) : "—"}
              </strong>
            </div>
            <div className="adm-kpi__cell">
              <span className="adm-kpi__label">Компонентов с ошибками</span>
              <strong className="adm-kpi__value">{fmt.format(summary.components_with_errors || 0)}</strong>
            </div>
            <div className="adm-kpi__cell">
              <span className="adm-kpi__label">Хранение журнала</span>
              <strong className="adm-kpi__value">{fmt.format(data.retention_days || 0)} дн.</strong>
            </div>
          </div>

          <section className="adm-panel ai-modules-panel" aria-labelledby="ai-modules-title">
            <div className="adm-panel__head">
              <h2 id="ai-modules-title">Состояние ИИ-модулей</h2>
              <span className="adm-meta">
                {modules.length} {pluralRu(modules.length, ["модуль", "модуля", "модулей"])}
              </span>
            </div>
            <ModulesGrid modules={modules} />
          </section>

          <VisionPanel />

          <section className="adm-panel ai-brk-panel" aria-labelledby="ai-brk-title">
            <div className="adm-panel__head">
              <h2 id="ai-brk-title">Разбивки ошибок</h2>
              <span className="adm-meta">{periodText}</span>
            </div>
            <div className="ai-brk-cols">
              <BreakdownColumn
                title="По компонентам"
                field="component"
                items={summary.by_component || []}
                active={component}
                onSelect={(value, label) => selectFilter("component", value, label)}
              />
              <BreakdownColumn
                title="По провайдерам"
                field="provider"
                items={summary.by_provider || []}
                active={provider}
                onSelect={(value, label) => selectFilter("provider", value, label)}
              />
              <BreakdownColumn
                title="По типам"
                field="category"
                items={summary.by_category || []}
                active={category}
                onSelect={(value, label) => selectFilter("category", value, label)}
              />
              <BreakdownColumn
                title="По HTTP-статусам"
                field="http_status"
                items={summary.by_http_status || []}
                active={httpStatus}
                onSelect={(value, label) => selectFilter("httpStatus", value, label)}
              />
            </div>
          </section>

          <section className="adm-panel ai-errors-panel" aria-labelledby="ai-errors-title">
            <div className="adm-panel__head">
              <h2 id="ai-errors-title">Последние ошибки</h2>
              <span className="adm-meta">{fmt.format(pagination.total || 0)} по фильтру</span>
            </div>

            {activeFilters.length === 0 ? (
              <div className="adm-chips" role="group" aria-label="Активные фильтры">
                <span className="adm-chips__label">Активные фильтры</span>
                <span className="adm-chips__none">
                  не выбраны — показаны все ошибки периода
                </span>
              </div>
            ) : (
              <div className="adm-chips" role="group" aria-label="Активные фильтры">
                <span className="adm-chips__label">Активные фильтры</span>
                {activeFilters.map((filter) => (
                  <button
                    key={filter.key}
                    type="button"
                    className="adm-chip"
                    onClick={() => clearFilter(filter.key)}
                    title="Снять фильтр"
                  >
                    <span>
                      {filter.label}:{" "}
                      {filterLabels[filter.key]?.[filter.value] ||
                        pickedLabels[filter.key] ||
                        filter.value}
                    </span>
                    <span className="adm-chip__x" aria-hidden="true">×</span>
                  </button>
                ))}
                <button type="button" className="adm-link-btn" onClick={clearAllFilters}>
                  Сбросить все
                </button>
              </div>
            )}

            {errors.length === 0 ? (
              <div className="adm-empty-state" role="status">
                <strong>
                  {activeFilters.length > 0 || summary.total > 0
                    ? "По выбранным фильтрам ошибок нет"
                    : "За выбранный период ошибок ИИ не зарегистрировано"}
                </strong>
                <span>
                  {activeFilters.length > 0
                    ? "Снимите часть фильтров или сбросьте их все."
                    : "Попробуйте увеличить период или обновите данные."}
                </span>
                {activeFilters.length > 0 && (
                  <button type="button" className="adm-link-btn" onClick={clearAllFilters}>
                    Сбросить фильтры
                  </button>
                )}
              </div>
            ) : (
              <div className="adm-tbl-scroll">
                <table className="adm-table ai-table">
                  <thead>
                    <tr>
                      <th scope="col">Время</th>
                      <th scope="col">Компонент</th>
                      <th scope="col">Провайдер</th>
                      <th scope="col">Тип</th>
                      <th scope="col">HTTP</th>
                      <th scope="col">Сообщение</th>
                      <th scope="col"><span className="admin-sr-only">Раскрыть</span></th>
                    </tr>
                  </thead>
                  <tbody>
                    {errors.map((item) => {
                      const expanded = expandedId === item.id;
                      const metaEntries = Object.entries(item.meta || {});
                      return (
                        <Fragment key={item.id}>
                          <tr className={`ai-row${expanded ? " is-open" : ""}`}>
                            <td className="adm-cell-time">
                              <time dateTime={item.created_at || undefined}>{formatDate(item.created_at)}</time>
                            </td>
                            <td>
                              <span className="adm-tag adm-tag--gold">{item.component_label}</span>
                            </td>
                            <td>
                              <span className="adm-tag">{item.provider_label}</span>
                            </td>
                            <td>
                              <span className="adm-tag adm-tag--blue">{item.category_label}</span>
                            </td>
                            <td>
                              {item.http_status != null ? (
                                <span className={`adm-tag adm-tag--mono${httpStatusTone(item.http_status)}`}>
                                  HTTP {item.http_status}
                                </span>
                              ) : (
                                <span className="adm-nodetails">—</span>
                              )}
                            </td>
                            <td className="ai-c-msg">
                              <span className="adm-cell-msg" title={item.message}>{item.message}</span>
                            </td>
                            <td className="ai-c-chev">
                              <button
                                type="button"
                                className="adm-row-toggle"
                                aria-expanded={expanded}
                                aria-controls={expanded ? `ai-error-detail-${item.id}` : undefined}
                                aria-label={`${expanded ? "Свернуть" : "Раскрыть"} ошибку: ${item.component_label} — ${item.message}`}
                                onClick={() => setExpandedId(expanded ? null : item.id)}
                              >
                                <svg width="12" height="8" viewBox="0 0 12 8" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M1 1.5 6 6.5l5-5" /></svg>
                              </button>
                            </td>
                          </tr>
                          {expanded && (
                            <tr id={`ai-error-detail-${item.id}`} className="detail-row">
                              <td colSpan={7}>
                                <div className="ai-detail">
                                  <div className="ai-detail__main">
                                    <div className="ai-detail__bar">
                                      <span className="adm-kicker">Полный текст и traceback</span>
                                      <code>#{item.id} · {item.request_id || "—"}</code>
                                    </div>
                                    <pre className="adm-detail-code" tabIndex={0}>{item.message}</pre>
                                  </div>
                                  <dl className="adm-meta-grid">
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

            {(pagination.total > PAGE_SIZE || offset > 0) && (
              <div className="adm-pagination ai-pagination">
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
          </section>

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
        </div>
      )}
    </section>
  );
}
