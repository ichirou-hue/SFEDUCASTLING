import { useEffect, useState } from "react";
import { fetchAdminDatabase } from "../api.js";
import {
  adminErrorMessage,
  adminNumberFormat,
  formatAdminBytes as formatBytes,
  formatAdminDateTime,
  pluralRu,
} from "../adminFormat.js";
import AdminCatalogsSection from "./AdminCatalogsSection.jsx";
import { AdminSegment, Skeleton } from "./AdminUi.jsx";
import "./AdminDatabasePanel.css";

const fmt = adminNumberFormat;
const SHORT_DATE = new Intl.DateTimeFormat("ru-RU", { day: "2-digit", month: "2-digit" });
const PERIODS = [
  { days: 7, label: "7 дней" },
  { days: 30, label: "30 дней" },
  { days: 90, label: "90 дней" },
];

function formatShortDate(value) {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(String(value))) return String(value || "");
  const date = new Date(`${value}T00:00:00Z`);
  return Number.isNaN(date.getTime()) ? String(value) : SHORT_DATE.format(date);
}

function rowWord(count) {
  const mod10 = count % 10;
  const mod100 = count % 100;
  if (mod10 === 1 && mod100 !== 11) return "запись";
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) return "записи";
  return "записей";
}

function tableWord(count) {
  const mod10 = count % 10;
  const mod100 = count % 100;
  if (mod10 === 1 && mod100 !== 11) return "таблица";
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) return "таблицы";
  return "таблиц";
}

function BreakdownList({ items, emptyText = "Нет данных" }) {
  if (!items || items.length === 0) return <p className="db-empty">{emptyText}</p>;
  const total = items.reduce((sum, item) => sum + Number(item.count || 0), 0);
  return (
    <ul className="db-breakdown">
      {items.map((item) => {
        const percent = total > 0 ? (100 * Number(item.count || 0)) / total : 0;
        return (
          <li key={item.key || item.label} className="db-breakdown__row">
            <div className="db-breakdown__head">
              <span className="db-breakdown__label" title={item.label}>{item.label}</span>
              <span className="db-breakdown__count">
                {fmt.format(item.count || 0)}
                <small>{Math.round(percent)}%</small>
              </span>
            </div>
            <div className="db-breakdown__track" aria-hidden="true">
              <span style={{ width: `${percent}%` }} />
            </div>
          </li>
        );
      })}
    </ul>
  );
}

function BreakdownColumn({ title, items, emptyText }) {
  return (
    <div className="db-brk-col">
      <h3>{title}</h3>
      <BreakdownList items={items} emptyText={emptyText} />
    </div>
  );
}

function DayBars({ values, dates, label }) {
  const max = Math.max(1, ...values);
  const firstDate = dates.length ? formatShortDate(dates[0]) : "";
  const lastDate = dates.length ? formatShortDate(dates[dates.length - 1]) : "";
  return (
    <div className="db-bars-wrap">
      <div
        className={`db-bars${values.length > 45 ? " db-bars--dense" : ""}`}
        role="img"
        aria-label={`${label}: максимум за день ${fmt.format(Math.max(0, ...values))}`}
      >
        {values.map((value, index) => (
          <span
            key={dates[index]}
            className={`db-bars__bar${value > 0 ? "" : " db-bars__bar--zero"}`}
            style={{ height: value > 0 ? `${Math.max(7, Math.round((value / max) * 100))}%` : "5%" }}
            title={`${formatShortDate(dates[index])}: ${fmt.format(value)}`}
          />
        ))}
      </div>
      {dates.length > 1 && (
        <div className="db-bars__axis" aria-hidden="true">
          <span>{firstDate}</span>
          <span>{lastDate}</span>
        </div>
      )}
    </div>
  );
}

function DatabaseSkeleton() {
  return (
    <div className="db-stack" aria-hidden="true">
      <div className="adm-kpi">
        {Array.from({ length: 7 }, (_, index) => (
          <div key={index} className="adm-kpi__cell">
            <Skeleton h={9} w="55%" mb={7} />
            <Skeleton h={20} w="44%" mb={5} />
            <Skeleton h={9} w="68%" />
          </div>
        ))}
      </div>
      <div className="db-cols db-cols--top">
        <div className="adm-panel">
          <Skeleton h={15} w="30%" mb={10} />
          <div className="db-pg-grid">
            {Array.from({ length: 6 }, (_, index) => (
              <div key={index} className="db-pg-fact">
                <Skeleton h={8} w="52%" mb={5} />
                <Skeleton h={13} w="42%" mb={4} />
                <Skeleton h={8} w="64%" />
              </div>
            ))}
          </div>
        </div>
        <div className="adm-panel">
          <Skeleton h={15} w="48%" mb={8} />
          {Array.from({ length: 4 }, (_, index) => (
            <Skeleton key={index} h={14} w="100%" />
          ))}
        </div>
      </div>
      <div className="adm-panel">
        <Skeleton h={15} w="26%" mb={10} />
        <Skeleton h={140} w="100%" />
      </div>
    </div>
  );
}

export default function AdminDatabasePanel() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [revision, setRevision] = useState(0);
  const [days, setDays] = useState(30);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    fetchAdminDatabase(days)
      .then((result) => { if (active) setData(result); })
      .catch((err) => {
        if (!active) return;
        // Снимок не сбрасываем: при ошибке обновления остаётся последний удачный.
        setError(adminErrorMessage(err, {
          forbidden: "Для просмотра базы данных необходимы права администратора.",
          fallback: "Не удалось загрузить обзор базы данных.",
        }));
      })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [revision, days]);

  const totals = data?.totals || {};
  const storage = data?.storage || {};
  const breakdowns = data?.breakdowns || {};
  const dynamics = data?.dynamics || {};
  const checks = data?.checks || [];
  const groups = data?.groups || [];
  const postgres = data?.postgres || null;
  const engineLabel = storage.engine === "postgresql" ? "PostgreSQL" : storage.engine === "sqlite" ? "SQLite" : (storage.engine || "—");
  const totalRows = totals.table_rows || 0;
  const totalTables = totals.tables || 0;

  return (
    <section className="db" aria-label="База данных проекта" aria-busy={loading}>
      <header className="adm-head db-head">
        <div>
          <h1>База данных</h1>
          {data && (
            <p className="adm-lead">
              Данные на {formatAdminDateTime(data.generated_at)} · {engineLabel}
            </p>
          )}
        </div>
        <div className="adm-head__actions">
          <AdminSegment
            ariaLabel="Период динамики"
            value={days}
            onChange={setDays}
            disabled={loading}
            options={PERIODS.map((option) => ({ value: option.days, label: option.label }))}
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

      {loading && !data && <DatabaseSkeleton />}

      {data && (
        <div className="db-stack" aria-busy={loading}>
          <div className="adm-kpi" role="group" aria-label="Сводка по хранилищу">
            <div className="adm-kpi__cell">
              <span className="adm-kpi__label">Всего записей</span>
              <strong className="adm-kpi__value">{fmt.format(totalRows)}</strong>
            </div>
            <div className="adm-kpi__cell">
              <span className="adm-kpi__label">Таблиц</span>
              <strong className="adm-kpi__value">{fmt.format(totalTables)}</strong>
            </div>
            <div className="adm-kpi__cell">
              <span className="adm-kpi__label">Пользователи</span>
              <strong className="adm-kpi__value">{fmt.format(totals.users || 0)}</strong>
            </div>
            <div className="adm-kpi__cell">
              <span className="adm-kpi__label">Партии</span>
              <strong className="adm-kpi__value">{fmt.format(totals.games || 0)}</strong>
            </div>
            <div className="adm-kpi__cell">
              <span className="adm-kpi__label">Паззлы</span>
              <strong className="adm-kpi__value">{fmt.format(totals.puzzles || 0)}</strong>
            </div>
            <div className="adm-kpi__cell">
              <span className="adm-kpi__label">Учебные задачи</span>
              <strong className="adm-kpi__value">{fmt.format(totals.training_tasks || 0)}</strong>
            </div>
            <div className="adm-kpi__cell">
              <span className="adm-kpi__label">Размер БД</span>
              <strong className="adm-kpi__value">{formatBytes(storage.size_bytes)}</strong>
            </div>
          </div>

          <div className="db-cols db-cols--top">
            {postgres ? (
              <section className="adm-panel db-postgres" aria-labelledby="db-pg-title">
                <div className="adm-panel__head">
                  <div>
                    <h2 id="db-pg-title">PostgreSQL</h2>
                    <p className="adm-panel__sub">
                      {postgres.database || "—"} · версия {postgres.version || "—"}
                    </p>
                  </div>
                  <span className="adm-tag adm-tag--green">
                    <i className="adm-dot adm-dot--green" aria-hidden="true" />
                    Подключено
                  </span>
                </div>
                <div className="db-pg-grid">
                  <div className="db-pg-fact">
                    <span className="db-pg-fact__label">Данные</span>
                    <strong className="db-pg-fact__value">{formatBytes(postgres.table_bytes)}</strong>
                    <span className="db-pg-fact__hint">таблицы и TOAST</span>
                  </div>
                  <div className="db-pg-fact">
                    <span className="db-pg-fact__label">Индексы</span>
                    <strong className="db-pg-fact__value">{formatBytes(postgres.index_bytes)}</strong>
                    <span className="db-pg-fact__hint">суммарный размер</span>
                  </div>
                  <div className="db-pg-fact">
                    <span className="db-pg-fact__label">Соединения</span>
                    <strong className="db-pg-fact__value">
                      {postgres.max_connections != null
                        ? `${fmt.format(postgres.connections || 0)} из ${fmt.format(postgres.max_connections)}`
                        : fmt.format(postgres.connections || 0)}
                    </strong>
                    <span className="db-pg-fact__hint">pg_stat_activity</span>
                  </div>
                  <div className="db-pg-fact">
                    <span className="db-pg-fact__label">Мёртвые строки</span>
                    <strong className={`db-pg-fact__value${(postgres.dead_tuples || 0) > 0 ? " db-pg-fact__value--warn" : ""}`}>
                      {fmt.format(postgres.dead_tuples || 0)}
                    </strong>
                    <span className="db-pg-fact__hint">VACUUM ANALYZE рекомендован</span>
                  </div>
                  <div className="db-pg-fact">
                    <span className="db-pg-fact__label">Запущена</span>
                    <strong className="db-pg-fact__value">
                      {postgres.started_at ? formatAdminDateTime(postgres.started_at) : "—"}
                    </strong>
                    <span className="db-pg-fact__hint">сервер PostgreSQL</span>
                  </div>
                  <div className="db-pg-fact">
                    <span className="db-pg-fact__label">База</span>
                    <strong className="db-pg-fact__value">{postgres.database || "—"}</strong>
                    <span className="db-pg-fact__hint">версия {postgres.version || "—"}</span>
                  </div>
                </div>
              </section>
            ) : (
              <section className="adm-panel db-engine-panel" aria-labelledby="db-engine-title">
                <div className="adm-panel__head">
                  <h2 id="db-engine-title">{engineLabel}</h2>
                  <span className="adm-meta">JSON-справочники и SQLite</span>
                </div>
                <p className="db-engine-note">
                  PostgreSQL-статистика (версия, соединения, размеры таблиц) появится при
                  переходе на <code>postgresql+asyncpg://</code>.
                </p>
              </section>
            )}

            <section className="adm-panel db-checks-panel" aria-labelledby="db-checks-title">
              <div className="adm-panel__head">
                <h2 id="db-checks-title">Проверки целостности</h2>
                <span className="adm-meta">
                  {checks.length} {pluralRu(checks.length, ["проверка", "проверки", "проверок"])}
                </span>
              </div>
              {checks.length === 0 ? (
                <p className="db-empty">Проверок нет.</p>
              ) : (
                <ul className="db-checks">
                  {checks.map((check) => (
                    <li
                      key={check.key}
                      className={`db-check db-check--${check.severity || "info"}`}
                      title={check.hint || undefined}
                    >
                      <span className="db-check__dot" aria-hidden="true" />
                      <span className="db-check__body">
                        <strong>{check.label}</strong>
                      </span>
                      <span className="db-check__value">
                        {fmt.format(check.value || 0)}
                        {check.key === "dataset_moves"
                          ? ` ${pluralRu(check.value || 0, ["запись", "записи", "записей"])}`
                          : ""}
                      </span>
                    </li>
                  ))}
                </ul>
              )}
            </section>
          </div>

          <div className="db-cols db-cols--analytics">
            <section className="adm-panel db-breakdowns-panel" aria-labelledby="db-brk-title">
              <div className="adm-panel__head">
                <h2 id="db-brk-title">Разбивки</h2>
              </div>
              <div className="db-brk-cols">
                <BreakdownColumn title="Пользователи по ролям" items={breakdowns.users_by_role} />
                <BreakdownColumn
                  title="Партии по движкам"
                  items={breakdowns.games_by_engine}
                  emptyText="Партий пока нет"
                />
                <BreakdownColumn
                  title="Учебные задачи по типам"
                  items={breakdowns.tasks_by_type}
                  emptyText="Задач пока нет"
                />
              </div>
            </section>

            <section className="adm-panel db-dynamics-panel" aria-labelledby="db-dyn-title">
              <div className="adm-panel__head">
                <h2 id="db-dyn-title">Динамика за {dynamics.days || days} дней</h2>
                <span className="adm-meta">{dynamics.days || days} точек</span>
              </div>
              <div className="db-dynamics">
                {(dynamics.metrics || []).length === 0 ? (
                  <p className="db-empty">Нет данных за период.</p>
                ) : (
                  (dynamics.metrics || []).map((metric) => (
                    <div key={metric.key} className="db-dyn-row">
                      <div className="db-dyn-row__head">
                        <span className="db-dyn-row__label">{metric.label}</span>
                        <strong className="db-dyn-row__total">+{fmt.format(metric.total || 0)}</strong>
                      </div>
                      <DayBars
                        label={metric.label}
                        values={metric.values || []}
                        dates={dynamics.dates || []}
                      />
                    </div>
                  ))
                )}
              </div>
            </section>
          </div>

          <AdminCatalogsSection />

          <section className="adm-panel db-tables-panel" aria-labelledby="db-tables-title">
            <div className="adm-panel__head">
              <h2 id="db-tables-title">Таблицы БД</h2>
              <span className="adm-meta">{engineLabel}</span>
            </div>
            <div className="db-groups">
              {groups.length === 0 ? (
                <p className="db-empty">Таблиц нет.</p>
              ) : (
                groups.map((group) => {
                  const groupRows = (group.tables || []).reduce(
                    (sum, table) => sum + Number(table.count || 0),
                    0,
                  );
                  const groupTables = (group.tables || []).length;
                  return (
                    <div key={group.key} className="db-group">
                      <div className="db-group__head">
                        <h3>{group.title}</h3>
                        <span className="adm-meta">
                          {groupTables} {tableWord(groupTables)} · {fmt.format(groupRows)} {rowWord(groupRows)}
                        </span>
                      </div>
                      <div className="adm-tbl-scroll">
                        <table className="adm-table db-table">
                          <thead>
                            <tr>
                              <th scope="col">Показатель</th>
                              <th scope="col" className="num">Записей</th>
                              {postgres && <th scope="col" className="num">Размер</th>}
                              <th scope="col">Последняя запись</th>
                            </tr>
                          </thead>
                          <tbody>
                            {(group.tables || []).map((table) => (
                              <tr key={table.key} className={table.count === 0 ? "db-table__row--empty" : ""}>
                                <td>
                                  <span className="db-table__label">{table.label}</span>{" "}
                                  <code className="db-table__code">{table.table}</code>
                                </td>
                                <td className="num">
                                  <strong>{fmt.format(table.count)}</strong>
                                </td>
                                {postgres && (
                                  <td
                                    className="num db-table__size"
                                    title={
                                      table.index_size_bytes != null
                                        ? `Индексы: ${formatBytes(table.index_size_bytes)}`
                                        : undefined
                                    }
                                  >
                                    {formatBytes(table.size_bytes)}
                                  </td>
                                )}
                                <td className="db-table__date">
                                  {formatAdminDateTime(table.last_record_at)}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  );
                })
              )}
            </div>
          </section>
        </div>
      )}
    </section>
  );
}
