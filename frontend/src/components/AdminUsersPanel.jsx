import { useCallback, useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import {
  fetchAdminUser,
  fetchAdminUserStats,
  fetchAdminUsers,
  updateUserRole,
} from "../api.js";
import {
  AdminToastStack,
  DetailSkeleton,
  StatCard,
  UsersSkeleton,
  useAdminToasts,
} from "./AdminUi.jsx";

/*
 * Раздел «Пользователи и статистика» админки (роут /admin, index).
 * Выбранный пользователь живёт в query (?user=<id>): deep-link, F5 и
 * кнопки «назад/вперёд» браузера работают без дополнительного стейта.
 */

function formatDate(value) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "—";
  return new Intl.DateTimeFormat("ru-RU", {
    day: "2-digit",
    month: "long",
    year: "numeric",
  }).format(date);
}

function roleLabel(role) {
  return role === "admin" ? "Администратор" : "Ученик";
}

const SKILL_LEVEL_LABELS = {
  1: "Начальный",
  2: "Любительский",
  3: "Клубный",
  4: "Продвинутый",
};

function platformLabel(platform) {
  return platform === "chesscom" ? "Chess.com" : "Lichess";
}

function compactRatings(accounts = []) {
  return accounts
    .filter((account) => account.rating != null)
    .map((account) => `${account.platform === "chesscom" ? "C" : "L"} ${account.rating}`)
    .join(" · ");
}

function isRecent(value, days) {
  if (!value) return false;
  const ts = new Date(value).getTime();
  if (Number.isNaN(ts)) return false;
  return Date.now() - ts <= days * 24 * 60 * 60 * 1000;
}

export default function AdminUsersPanel({ user, onUserChange }) {
  const [users, setUsers] = useState([]);
  const [loading, setLoading] = useState(true);
  const [search, setSearch] = useState("");
  const [roleFilter, setRoleFilter] = useState("all");
  const [sortBy, setSortBy] = useState("id");
  const [detail, setDetail] = useState(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState("");
  const [roleSaving, setRoleSaving] = useState(false);
  const [confirmRoleId, setConfirmRoleId] = useState(null);

  const { toasts, push: pushToast, dismiss: dismissToast } = useAdminToasts();

  const [searchParams, setSearchParams] = useSearchParams();
  // ?user=<id> - выбранный пользователь. NaN/мусор в query игнорируем.
  const selectedId = searchParams.has("user") ? Number(searchParams.get("user")) : null;
  const hasSelection = selectedId != null && Number.isFinite(selectedId);

  const currentUserId = user?.id;

  const loadUsers = useCallback(async () => {
    setLoading(true);
    try {
      const data = await fetchAdminUsers();
      setUsers(data.users || []);
    } catch (err) {
      const status = err?.response?.status;
      pushToast(
        "error",
        status === 401 || status === 403
          ? "Недостаточно прав для просмотра пользователей."
          : err?.response?.data?.detail ||
              err?.message ||
              "Не удалось загрузить список пользователей.",
      );
    } finally {
      setLoading(false);
    }
  }, [pushToast]);

  useEffect(() => {
    loadUsers();
  }, [loadUsers]);

  // Дашборд считается на клиенте из списка пользователей - отдельный эндпоинт не нужен.
  const dashboard = useMemo(() => {
    const total = users.length;
    const admins = users.filter((u) => u.role === "admin").length;
    const learners = total - admins;
    const new7 = users.filter((u) => isRecent(u.created_at, 7)).length;
    const new30 = users.filter((u) => isRecent(u.created_at, 30)).length;
    const withElo = users.filter((u) => u.elo != null);
    const avgElo = withElo.length
      ? Math.round(withElo.reduce((sum, u) => sum + Number(u.elo), 0) / withElo.length)
      : null;
    return { total, admins, learners, new7, new30, avgElo };
  }, [users]);

  const visibleUsers = useMemo(() => {
    const query = search.trim().toLowerCase();
    let list = users;
    if (query) {
      list = list.filter((u) => u.login.toLowerCase().includes(query));
    }
    if (roleFilter !== "all") {
      list = list.filter((u) => u.role === roleFilter);
    }
    const sorted = [...list];
    sorted.sort((a, b) => {
      switch (sortBy) {
        case "login":
          return a.login.localeCompare(b.login, "ru");
        case "created_desc":
          return String(b.created_at || "").localeCompare(String(a.created_at || ""));
        case "elo_desc":
          return (b.elo ?? -1) - (a.elo ?? -1);
        default:
          return a.id - b.id;
      }
    });
    return sorted;
  }, [users, search, roleFilter, sortBy]);

  const loadDetail = useCallback(async (userId) => {
    setDetail(null);
    setDetailError("");
    setDetailLoading(true);
    try {
      const [profileData, statsData] = await Promise.all([
        fetchAdminUser(userId),
        fetchAdminUserStats(userId),
      ]);
      setDetail({
        ...statsData,
        user: statsData?.user ?? profileData?.user ?? null,
      });
    } catch (err) {
      setDetailError(
        err?.response?.data?.detail ||
          err?.message ||
          "Не удалось загрузить статистику пользователя.",
      );
    } finally {
      setDetailLoading(false);
    }
  }, []);

  // Выбор пользователя синхронизирован с адресной строкой: открытие
  // /admin?user=42 с нуля грузит детали параллельно со списком, а
  // кнопки «назад/вперёд» переключают выбранного как обычную навигацию.
  useEffect(() => {
    if (hasSelection) {
      loadDetail(selectedId);
    } else {
      setDetail(null);
      setDetailError("");
      setDetailLoading(false);
    }
  }, [hasSelection, selectedId, loadDetail]);

  const selectUser = (userId) => {
    setConfirmRoleId(null);
    const next = new URLSearchParams(searchParams);
    next.set("user", String(userId));
    setSearchParams(next);
  };

  const changeRole = async (target, role) => {
    setRoleSaving(true);
    try {
      const data = await updateUserRole(target.id, role);
      const updated = data?.user;
      if (updated) {
        setUsers((prev) =>
          prev.map((u) => (u.id === updated.id ? { ...u, ...updated } : u)),
        );
        setDetail((prev) =>
          prev?.user?.id === updated.id
            ? { ...prev, user: { ...prev.user, ...updated } }
            : prev,
        );
        // Сменили роль сами себе - обновляем глобальный user в app.jsx.
        if (updated.id === currentUserId) {
          onUserChange?.(updated);
        }
      }
      pushToast("success", `Роль пользователя «${target.login}» обновлена: ${roleLabel(role)}.`);
    } catch (err) {
      pushToast(
        "error",
        err?.response?.data?.detail ||
          err?.message ||
          "Не удалось изменить роль пользователя.",
      );
    } finally {
      setRoleSaving(false);
      setConfirmRoleId(null);
    }
  };

  const training = detail?.training;
  const learning = detail?.learning;
  const weaknesses = detail?.weaknesses;
  const detailUser = detail?.user;
  const detailIsSelf = detailUser && detailUser.id === currentUserId;

  return (
    <>
      <section className="admin-heading">
        <div>
          <div className="admin-kicker">Администрирование</div>
          <h1>Пользователи и прогресс обучения</h1>
          <p>Аккаунты, роли, учебный курс и тактика каждого ученика платформы.</p>
        </div>
      </section>

      <AdminToastStack toasts={toasts} dismiss={dismissToast} />

      {loading ? (
        <UsersSkeleton />
      ) : (
        <>
          <section className="admin-summary" aria-label="Сводка по пользователям">
            <StatCard lg accent label="Всего пользователей" value={dashboard.total} />
            <StatCard lg accent label="Администраторы" value={dashboard.admins} />
            <StatCard lg accent label="Ученики" value={dashboard.learners} />
            <StatCard lg accent label="Новых за 7 дней" value={dashboard.new7} />
            <StatCard lg accent label="Новых за 30 дней" value={dashboard.new30} />
            <StatCard
              lg
              accent
              label="Средний Elo"
              value={dashboard.avgElo != null ? dashboard.avgElo : 0}
            />
          </section>

          {users.length === 0 ? (
            <section className="admin-empty">Пользователей пока нет.</section>
          ) : (
            <div className="admin-layout">
              <aside className="admin-users-panel">
                <div className="admin-toolbar">
                  <input
                    className="admin-search"
                    type="search"
                    placeholder="Поиск по логину…"
                    value={search}
                    onChange={(e) => setSearch(e.target.value)}
                    aria-label="Поиск по логину"
                  />
                  <select
                    className="admin-select"
                    value={roleFilter}
                    onChange={(e) => setRoleFilter(e.target.value)}
                    aria-label="Фильтр по роли"
                  >
                    <option value="all">Все роли</option>
                    <option value="admin">Администраторы</option>
                    <option value="learner">Ученики</option>
                  </select>
                  <select
                    className="admin-select"
                    value={sortBy}
                    onChange={(e) => setSortBy(e.target.value)}
                    aria-label="Сортировка"
                  >
                    <option value="id">По ID</option>
                    <option value="login">По логину</option>
                    <option value="created_desc">Сначала новые</option>
                    <option value="elo_desc">По рейтингу теста</option>
                  </select>
                  <button
                    type="button"
                    className="admin-btn"
                    onClick={loadUsers}
                    disabled={loading}
                  >
                    Обновить
                  </button>
                </div>

                <div className="admin-count">
                  Показано {visibleUsers.length} из {users.length}
                </div>

                {visibleUsers.length === 0 ? (
                  <p className="admin-muted admin-panel-hint">
                    Ничего не найдено - измените поиск или фильтр.
                  </p>
                ) : (
                  visibleUsers.map((u) => (
                    <button
                      key={u.id}
                      type="button"
                      className={`admin-user ${
                        hasSelection && selectedId === u.id ? "admin-user--active" : ""
                      }`}
                      onClick={() => selectUser(u.id)}
                    >
                      <span className="admin-user__avatar" aria-hidden="true">
                        {u.is_admin || u.role === "admin" ? "♛" : "♟"}
                      </span>
                      <span className="admin-user__main">
                        <strong>{u.login}</strong>
                        <span className="admin-user__sub">{roleLabel(u.role)}</span>
                      </span>
                      <span className="admin-user__meta">
                        <span title={compactRatings(u.chess_accounts) || "Нет привязанных рейтингов"}>
                          {compactRatings(u.chess_accounts) || "нет рейтинга"}
                        </span>
                        <span title="Elo на платформе"> · {u.elo ?? 0}</span>
                      </span>
                    </button>
                  ))
                )}
              </aside>

              <div className="admin-detail">
                {detailLoading && <DetailSkeleton />}
                {detailError && <div className="admin-warning">{detailError}</div>}

                {!detailLoading && !detail && !detailError && (
                  <section className="admin-empty">
                    Выберите пользователя слева, чтобы увидеть профиль и статистику.
                  </section>
                )}

                {!detailLoading && detailUser && !detailError && (
                  <>
                    <section className="admin-card">
                      <div className="admin-user-profile-head">
                        <div className="admin-user-profile-avatar" aria-hidden="true">
                          {detailUser.role === "admin" ? "♛" : "♟"}
                        </div>
                        <div className="admin-user-profile-main">
                          <div className="admin-user-profile-heading">
                            <div>
                              <div className="admin-kicker">Профиль пользователя</div>
                              <h2>{detailUser.login}</h2>
                            </div>
                            {detailUser.role === "admin" && (
                              <span className="admin-badge">Администратор</span>
                            )}
                          </div>
                          <div className="admin-stats">
                            <StatCard label="Роль" value={roleLabel(detailUser.role)} />
                            <StatCard
                              label="Текущий уровень навыка"
                              value={SKILL_LEVEL_LABELS[detailUser.skill_band] || "Не определён"}
                            />
                            <StatCard label="Email" value={detailUser.email} />
                            <StatCard label="В системе с" value={formatDate(detailUser.created_at)} />
                            {(detailUser.chess_accounts || []).map((account) => (
                              <StatCard
                                key={account.platform}
                                label={`${platformLabel(account.platform)}${account.rating_type ? ` · ${account.rating_type}` : ""}`}
                                value={account.rating ?? "Нет данных"}
                              />
                            ))}
                          </div>
                        </div>
                      </div>
                    </section>

                    <section className="admin-card">
                      <h3>Управление ролью</h3>
                      {detailIsSelf ? (
                        <p className="admin-muted">
                          Это ваш аккаунт: снять роль администратора у самого себя нельзя.
                        </p>
                      ) : (
                        <div className="admin-role-row">
                          <p className="admin-muted">
                            Текущая роль: <strong>{roleLabel(detailUser.role)}</strong>
                          </p>
                          <div className="admin-role-actions">
                            {detailUser.role === "admin" ? (
                              confirmRoleId === detailUser.id ? (
                                <>
                                  <span className="admin-muted">
                                    Снять роль администратора?
                                  </span>
                                  <button
                                    type="button"
                                    className="admin-btn admin-btn--danger"
                                    disabled={roleSaving}
                                    onClick={() => changeRole(detailUser, "learner")}
                                  >
                                    {roleSaving ? "Сохраняем…" : "Да, снять"}
                                  </button>
                                  <button
                                    type="button"
                                    className="admin-btn"
                                    disabled={roleSaving}
                                    onClick={() => setConfirmRoleId(null)}
                                  >
                                    Отмена
                                  </button>
                                </>
                              ) : (
                                <button
                                  type="button"
                                  className="admin-btn admin-btn--danger"
                                  onClick={() => setConfirmRoleId(detailUser.id)}
                                >
                                  Снять администратора
                                </button>
                              )
                            ) : (
                              <button
                                type="button"
                                className="admin-btn admin-btn--primary"
                                disabled={roleSaving}
                                onClick={() => changeRole(detailUser, "admin")}
                              >
                                {roleSaving ? "Сохраняем…" : "Сделать администратором"}
                              </button>
                            )}
                          </div>
                        </div>
                      )}
                    </section>

                    <div className="admin-tracks">
                      <section className="admin-card">
                        <h3>Учебный курс</h3>
                        <div className="admin-stats">
                          <StatCard
                            label="Завершено модулей"
                            value={`${training?.modules?.completed ?? 0} / ${training?.modules?.total ?? 0}`}
                          />
                          <StatCard label="Прогресс" value={`${training?.modules?.percent ?? 0}%`} />
                          <StatCard
                            label="Точность"
                            value={
                              training?.attempts?.accuracy != null
                                ? `${training.attempts.accuracy}%`
                                : "0%"
                            }
                          />
                          <StatCard label="Попыток" value={training?.attempts?.total ?? 0} />
                          <StatCard label="Верных" value={training?.attempts?.correct ?? 0} />
                          <StatCard label="Серия дней" value={training?.streak ?? 0} />
                        </div>
                      </section>

                      <section className="admin-card">
                        <h3>Тактические паззлы</h3>
                        <div className="admin-stats">
                          <StatCard label="Паззлов взято" value={learning?.attempted ?? 0} />
                          <StatCard label="Паззлов решено" value={learning?.solved ?? 0} />
                          <StatCard
                            label="Точность"
                            value={
                              learning?.accuracy != null ? `${learning.accuracy}%` : "0%"
                            }
                          />
                          <StatCard label="Попыток" value={learning?.attempts ?? 0} />
                          <StatCard label="Верных" value={learning?.correct_attempts ?? 0} />
                        </div>
                      </section>
                    </div>

                    {weaknesses && (
                      <section className="admin-card">
                        <h3>Сильные и слабые темы</h3>
                        {(() => {
                          // Показываем только настоящие темы - подтверждённые
                          // попытками. Без истории бэкенд присылает фабрикат
                          // (см. rank_topic_profile), его прячем.
                          const observed = (t) => t.observed || (t.attempts || 0) > 0;
                          const weak = (weaknesses.weak_topics || []).filter(observed);
                          const strong = (weaknesses.strong_topics || []).filter(observed);
                          if (!weak.length && !strong.length) {
                            return (
                              <p className="admin-muted">
                                Пока недостаточно попыток для оценки тем.
                              </p>
                            );
                          }
                          return (
                            <div className="admin-topics">
                              {weak.length > 0 && (
                                <div className="admin-topics-group">
                                  <span className="admin-topics-title admin-topics-title--weak">
                                    Слабые
                                  </span>
                                  <div className="admin-topic-chips">
                                    {weak.map((t) => (
                                      <span
                                        key={t.slug}
                                        className="admin-topic-chip admin-topic-chip--weak"
                                      >
                                        {t.title}
                                      </span>
                                    ))}
                                  </div>
                                </div>
                              )}
                              {strong.length > 0 && (
                                <div className="admin-topics-group">
                                  <span className="admin-topics-title">Сильные</span>
                                  <div className="admin-topic-chips">
                                    {strong.map((t) => (
                                      <span key={t.slug} className="admin-topic-chip">
                                        {t.title}
                                      </span>
                                    ))}
                                  </div>
                                </div>
                              )}
                            </div>
                          );
                        })()}
                      </section>
                    )}
                  </>
                )}
              </div>
            </div>
          )}
        </>
      )}
    </>
  );
}
