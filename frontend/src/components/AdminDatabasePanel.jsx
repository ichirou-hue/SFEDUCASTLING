import { useEffect, useState } from "react";
import { fetchAdminDatabase } from "../api.js";
import {
  adminErrorMessage,
  adminNumberFormat,
  formatAdminBytes as formatBytes,
  formatAdminDateTime,
} from "../adminFormat.js";
import AdminCatalogsSection from "./AdminCatalogsSection.jsx";
import { Skeleton, StatCard } from "./AdminUi.jsx";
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
              <span className="db-breakdown__label">{item.label}</span>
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

function DayBars({ values, dates, label }) {
  const max = Math.max(1, ...values);
  return (
    <div
      className="db-bars"
      role="img"
      aria-label={`${label}: максимум за день ${fmt.format(Math.max(0, ...values))}`}
    >
      {values.map((value, index) => (
        <span
          key={dates[index]}
          className={`db-bars__bar${value > 0 ? "" : " db-bars__bar--zero"}`}
          style={{ height: `${value > 0 ? Math.max(3, Math.round((value / max) * 38)) : 2}px` }}
          title={`${formatShortDate(dates[index])}: ${fmt.format(value)}`}
        />
      ))}
    </div>
  );
}

function DatabaseSkeleton() {
  return (
    <div className="db-grid" aria-hidden="true">
      {Array.from({ length: 6 }, (_, index) => (
        <div key={index} className="db-stat-skeleton">
          <Skeleton h={11} w="55%" mb={10} />
          <Skeleton h={28} w="42%" mb={8} />
          <Skeleton h={10} w="68%" />
        </div>
      ))}
      <article className="db-card db-card--wide">
        <Skeleton h={17} w="28%" mb={14} />
        <Skeleton h={150} w="100%" />
      </article>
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

  return (
    <section className="db" aria-label="База данных проекта" aria-busy={loading}>
      <header className="db-head">
        <div>
          <span className="admin-kicker">Администрирование</span>
          <h1>База данных</h1>
          <p>
            Структура и наполнение хранилища проекта: таблицы, JSON-справочники и
            динамика за последние {days} дней. Сводка по БД только для чтения.
          </p>
        </div>
        <div className="db-actions">
          <div className="db-segment" role="group" aria-label="Период динамики">
            {PERIODS.map((option) => (
              <button
                key={option.days}
                type="button"
                className={`db-segment__btn${days === option.days ? " db-segment__btn--active" : ""}`}
                aria-pressed={days === option.days}
                disabled={loading}
                onClick={() => setDays(option.days)}
              >
                {option.label}
              </button>
            ))}
          </div>
          {data && <span className="db-stamp">Снимок: {formatAdminDateTime(data.generated_at)}</span>}
          <button
            type="button"
            className="admin-btn admin-btn--primary"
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
        <div className="db-grid" aria-busy={loading}>
          <div className="db-stats" aria-label="Сводка по хранилищу">
            <StatCard
              lg
              accent
              label="Всего записей в БД"
              value={fmt.format(totals.table_rows || 0)}
              hint={`${fmt.format(totals.tables || 0)} таблиц`}
            />
            <StatCard
              lg
              label="Пользователи"
              value={fmt.format(totals.users || 0)}
              hint="Учётные записи в users"
            />
            <StatCard
              lg
              label="Партии"
              value={fmt.format(totals.games || 0)}
              hint="Сохранённые партии в games"
            />
            <StatCard
              lg
              label="Паззлы"
              value={fmt.format(totals.puzzles || 0)}
              hint="JSON-справочник, не таблица БД"
            />
            <StatCard
              lg
              label="Учебные задачи"
              value={fmt.format(totals.training_tasks || 0)}
              hint="Задания курса в training_tasks"
            />
            <StatCard
              lg
              label="Размер БД"
              value={formatBytes(storage.size_bytes)}
              hint={storage.note ? `${engineLabel} · ${storage.note}` : engineLabel}
            />
          </div>

          {postgres ? (
            <article className="db-card db-card--wide db-postgres">
              <div className="db-card__heading">
                <div>
                  <h2>PostgreSQL</h2>
                  <p>
                    Версия {postgres.version || "—"} · база {postgres.database || "—"}
                    {postgres.started_at
                      ? ` · сервер с ${formatAdminDateTime(postgres.started_at)}`
                      : ""}
                  </p>
                </div>
              </div>
              <div className="db-postgres__stats">
                <StatCard
                  label="Таблицы"
                  value={formatBytes(postgres.table_bytes)}
                  hint="Суммарный размер данных"
                />
                <StatCard
                  label="Индексы"
                  value={formatBytes(postgres.index_bytes)}
                  hint="Суммарный размер индексов"
                />
                <StatCard
                  label="Соединения"
                  value={
                    postgres.max_connections != null
                      ? `${fmt.format(postgres.connections || 0)} из ${fmt.format(postgres.max_connections)}`
                      : fmt.format(postgres.connections || 0)
                  }
                  hint="Активные к этой БД (pg_stat_activity)"
                />
              </div>
            </article>
          ) : (
            <p className="db-engine-note">
              Движок: {engineLabel}. PostgreSQL-статистика (версия, соединения, размеры
              таблиц) появится при переходе на <code>postgresql+asyncpg://</code>.
            </p>
          )}

          <article className="db-card db-card--wide">
            <div className="db-card__heading">
              <div>
                <h2>Справочники вне БД</h2>
                <p>
                  Паззлы и дебюты загружаются из JSON-файлов при старте сервера.
                  Новую версию можно проверить и загрузить прямо здесь.
                </p>
              </div>
            </div>
            <AdminCatalogsSection />
          </article>

          <div className="db-breakdowns">
            <article className="db-card">
              <div className="db-card__heading">
                <div>
                  <h2>Пользователи по ролям</h2>
                  <p>Распределение учётных записей.</p>
                </div>
              </div>
              <BreakdownList items={breakdowns.users_by_role} />
            </article>
            <article className="db-card">
              <div className="db-card__heading">
                <div>
                  <h2>Партии по движкам</h2>
                  <p>Сохранённые партии из таблицы games.</p>
                </div>
              </div>
              <BreakdownList items={breakdowns.games_by_engine} emptyText="Партий пока нет" />
            </article>
            <article className="db-card">
              <div className="db-card__heading">
                <div>
                  <h2>Учебные задачи по типам</h2>
                  <p>Задания курса из таблицы training_tasks.</p>
                </div>
              </div>
              <BreakdownList items={breakdowns.tasks_by_type} emptyText="Задач пока нет" />
            </article>
          </div>

          <article className="db-card db-card--wide">
            <div className="db-card__heading">
              <div>
                <h2>Динамика за {dynamics.days || days} дней</h2>
                <p>
                  Новые записи по дням
                  {dynamics.from && dynamics.to
                    ? ` · ${formatShortDate(dynamics.from)} — ${formatShortDate(dynamics.to)}`
                    : ""}
                </p>
              </div>
            </div>
            <div className="db-dynamics">
              {(dynamics.metrics || []).map((metric) => (
                <div key={metric.key} className="db-dyn-row">
                  <span className="db-dyn-row__label">{metric.label}</span>
                  <strong className="db-dyn-row__total">+{fmt.format(metric.total || 0)}</strong>
                  <DayBars
                    label={metric.label}
                    values={metric.values || []}
                    dates={dynamics.dates || []}
                  />
                </div>
              ))}
            </div>
          </article>

          <article className="db-card db-card--wide">
            <div className="db-card__heading">
              <div>
                <h2>Проверки целостности</h2>
                <p>Подсказки о пустых или неполных данных; на работу сервиса не влияют.</p>
              </div>
            </div>
            <ul className="db-checks">
              {checks.map((check) => (
                <li key={check.key} className={`db-check db-check--${check.severity || "info"}`}>
                  <span className="db-check__dot" aria-hidden="true" />
                  <div className="db-check__body">
                    <strong>{check.label}</strong>
                    <p>{check.hint}</p>
                  </div>
                  <span className="db-check__value">
                    {fmt.format(check.value || 0)}
                    {check.key === "dataset_moves" ? " записей" : ""}
                  </span>
                </li>
              ))}
            </ul>
          </article>

          {groups.map((group) => (
            <article key={group.key} className="db-card db-card--wide">
              <div className="db-card__heading">
                <div>
                  <h2>{group.title}</h2>
                  <p>{group.description}</p>
                </div>
              </div>
              <div className="db-table-wrap">
                <table className="db-table">
                  <thead>
                    <tr>
                      <th scope="col">Показатель</th>
                      <th scope="col" className="db-table__num">Записей</th>
                      {postgres && <th scope="col" className="db-table__num">Размер</th>}
                      <th scope="col">Последняя запись</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(group.tables || []).map((table) => (
                      <tr key={table.key} className={table.count === 0 ? "db-table__row--empty" : ""}>
                        <td>
                          <span className="db-table__label">{table.label}</span>
                          <code className="db-table__code">{table.table}</code>
                        </td>
                        <td className="db-table__num">
                          <strong>{fmt.format(table.count)}</strong>
                        </td>
                        {postgres && (
                          <td
                            className="db-table__num db-table__size"
                            title={
                              table.index_size_bytes != null
                                ? `Индексы: ${formatBytes(table.index_size_bytes)}`
                                : undefined
                            }
                          >
                            {formatBytes(table.size_bytes)}
                          </td>
                        )}
                        <td className="db-table__date">{formatAdminDateTime(table.last_record_at)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </article>
          ))}
        </div>
      )}
    </section>
  );
}
