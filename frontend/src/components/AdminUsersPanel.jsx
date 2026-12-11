import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import {
  fetchAdminUser,
  fetchAdminUserStats,
  fetchAdminUsers,
  updateUserRole,
} from "../api.js";
import copyText from "../clipboard.js";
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
 *
 * Структура: сводка (2 hero-карточки + компактная строка) -> сортируемая
 * таблица пользователей на всю ширину -> детали выбранного под таблицей.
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

const RU_DATE_SHORT = new Intl.DateTimeFormat("ru-RU", {
  day: "2-digit",
  month: "short",
  year: "numeric",
});

function formatDateShort(value) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "—";
  return RU_DATE_SHORT.format(date);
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

function chessProfileUrl(account) {
  if (!account?.username) return null;
  return account.platform === "chesscom"
    ? `https://www.chess.com/member/${encodeURIComponent(account.username)}`
    : `https://lichess.org/@/${encodeURIComponent(account.username)}`;
}

function usersPlural(count) {
  const mod10 = count % 10;
  const mod100 = count % 100;
  if (mod10 === 1 && mod100 !== 11) return "пользователь";
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) return "пользователя";
  return "пользователей";
}

/* Мелкая иконка-кнопка в углу StatCard: копирование или внешняя ссылка. */
function StatIconAction({ href, label, onClick, children }) {
  if (href) {
    return (
      <a className="admin-stat__icon-btn" href={href} target="_blank" rel="noreferrer" aria-label={label} title={label}>
        {children}
      </a>
    );
  }
  return (
    <button type="button" className="admin-stat__icon-btn" onClick={onClick} aria-label={label} title={label}>
      {children}
    </button>
  );
}

const CopyIcon = (
  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <rect x="9" y="9" width="11" height="11" rx="2.5" />
    <path d="M5 15H4.5A1.5 1.5 0 0 1 3 13.5v-9A1.5 1.5 0 0 1 4.5 3h9A1.5 1.5 0 0 1 15 4.5V5" />
  </svg>
);

const ExternalIcon = (
  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d="M14 4h6v6M20 4l-8.5 8.5" />
    <path d="M18 14v4.5A1.5 1.5 0 0 1 16.5 20h-11A1.5 1.5 0 0 1 4 18.5v-11A1.5 1.5 0 0 1 5.5 6H10" />
  </svg>
);

// Тихое обновление при возврате фокуса на окно не чаще, чем раз в минуту.
const SILENT_REFRESH_MS = 60 * 1000;

// Колонки таблицы; asc - направление сортировки по первому клику на шапку.
const TABLE_COLUMNS = [
  { field: "login", label: "Логин", asc: true },
  { field: "role", label: "Роль", asc: true },
  { field: "elo", label: "Рейтинг", asc: false },
  { field: "skill", label: "Уровень", asc: false },
  { field: "created", label: "Регистрация", asc: false },
];

function compareUsers(a, b, field) {
  switch (field) {
    case "login":
      return a.login.localeCompare(b.login, "ru");
    case "role":
      return String(a.role).localeCompare(String(b.role), "ru");
    case "elo":
      return (a.elo ?? -1) - (b.elo ?? -1);
    case "skill":
      // Уровень навыка, при равенстве - выше рейтинг теста.
      return (a.skill_band ?? 0) - (b.skill_band ?? 0) || (a.elo ?? -1) - (b.elo ?? -1);
    case "created":
      return String(a.created_at || "").localeCompare(String(b.created_at || ""));
    default:
      return a.id - b.id;
  }
}

export default function AdminUsersPanel({ user, onUserChange }) {
  const [users, setUsers] = useState([]);
  const [loading, setLoading] = useState(true);
  const [search, setSearch] = useState("");
  const [roleFilter, setRoleFilter] = useState("all");
  // Сортировка кликом по шапке: { field, dir }, третий клик - сброс на ID.
  const [sort, setSort] = useState({ field: "id", dir: "asc" });
  const [detail, setDetail] = useState(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState("");
  const [roleSaving, setRoleSaving] = useState(false);
  const [confirmRoleId, setConfirmRoleId] = useState(null);
  // Время последней успешной загрузки списка - для тихого обновления.
  const lastLoadedAt = useRef(0);
  // Скролл к выбранной строке нужен только при первом входе (deep-link).
  const didInitialScroll = useRef(false);

  const { toasts, push: pushToast, dismiss: dismissToast } = useAdminToasts();

  const [searchParams, setSearchParams] = useSearchParams();
  // ?user=<id> - выбранный пользователь. NaN/мусор в query игнорируем.
  const selectedId = searchParams.has("user") ? Number(searchParams.get("user")) : null;
  const hasSelection = selectedId != null && Number.isFinite(selectedId);

  const currentUserId = user?.id;

  // silent=true обновляет список без лоадера: возврат фокуса на окно
  // не должен смахивать открытый интерфейс скелетоном.
  const loadUsers = useCallback(
    async ({ silent = false } = {}) => {
      if (!silent) setLoading(true);
      try {
        const data = await fetchAdminUsers();
        setUsers(data.users || []);
        lastLoadedAt.current = Date.now();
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
        if (!silent) setLoading(false);
      }
    },
    [pushToast],
  );

  useEffect(() => {
    loadUsers();
  }, [loadUsers]);

  // Вернулись на вкладку/окно спустя > минуты - тихо подтягиваем свежий
  // список, не сбивая выбранные фильтры и открытые детали.
  useEffect(() => {
    const onVisibilityChange = () => {
      if (document.visibilityState !== "visible") return;
      if (Date.now() - lastLoadedAt.current < SILENT_REFRESH_MS) return;
      loadUsers({ silent: true });
    };
    document.addEventListener("visibilitychange", onVisibilityChange);
    return () => document.removeEventListener("visibilitychange", onVisibilityChange);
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
      const result = compareUsers(a, b, sort.field);
      return sort.dir === "desc" ? -result : result;
    });
    return sorted;
  }, [users, search, roleFilter, sort]);

  const toggleSort = (column) => {
    setSort((prev) => {
      const defaultDir = column.asc ? "asc" : "desc";
      // Первый клик - столбец с его направлением, второй - обратное,
      // третий - возврат к сортировке по ID.
      if (prev.field !== column.field) return { field: column.field, dir: defaultDir };
      if (prev.dir === defaultDir) {
        return { field: column.field, dir: defaultDir === "asc" ? "desc" : "asc" };
      }
      return { field: "id", dir: "asc" };
    });
  };

  // Номер последнего запроса деталей: быстрая навигация стрелками
  // запускает запросы подряд, устаревшие ответы не должны затирать свежие.
  const detailRequestSeq = useRef(0);

  const loadDetail = useCallback(async (userId) => {
    const requestId = ++detailRequestSeq.current;
    setDetail(null);
    setDetailError("");
    setDetailLoading(true);
    try {
      const [profileData, statsData] = await Promise.all([
        fetchAdminUser(userId),
        fetchAdminUserStats(userId),
      ]);
      if (requestId !== detailRequestSeq.current) return;
      setDetail({
        ...statsData,
        user: statsData?.user ?? profileData?.user ?? null,
      });
    } catch (err) {
      if (requestId !== detailRequestSeq.current) return;
      setDetailError(
        err?.response?.data?.detail ||
          err?.message ||
          "Не удалось загрузить статистику пользователя.",
      );
    } finally {
      if (requestId === detailRequestSeq.current) {
        setDetailLoading(false);
      }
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

  // Deep-link: после первой загрузки списка показываем выбранную строку
  // в центре вьюпорта (обычный клик по строке в скролле не нуждается).
  useEffect(() => {
    if (loading || didInitialScroll.current) return;
    didInitialScroll.current = true;
    if (!hasSelection) return;
    document
      .querySelector(`tr[data-admin-user="${selectedId}"]`)
      ?.scrollIntoView({ block: "center" });
  }, [loading, hasSelection, selectedId]);

  const selectUser = (userId) => {
    setConfirmRoleId(null);
    const next = new URLSearchParams(searchParams);
    next.set("user", String(userId));
    setSearchParams(next);
  };

  // Клавиатура по таблице: Enter/Space выбирают строку, стрелки и
  // Home/End перемещаются (roving tabindex). В поле поиска стрелки
  // работают как обычно - оно вне таблицы.
  const onTableKeyDown = (event) => {
    const target = event.target;
    if (!(target instanceof Element)) return;
    const row = target.closest(".admin-table__row");
    if (!row) return;

    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      const rowUserId = Number(row.dataset.adminUser);
      if (Number.isFinite(rowUserId)) selectUser(rowUserId);
      return;
    }
    if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(event.key)) return;
    event.preventDefault();

    const count = visibleUsers.length;
    if (count === 0) return;
    const currentIndex = hasSelection
      ? visibleUsers.findIndex((u) => u.id === selectedId)
      : -1;
    let nextIndex;
    if (event.key === "Home") nextIndex = 0;
    else if (event.key === "End") nextIndex = count - 1;
    else if (event.key === "ArrowDown")
      nextIndex = currentIndex < 0 ? 0 : Math.min(currentIndex + 1, count - 1);
    else nextIndex = currentIndex < 0 ? count - 1 : Math.max(currentIndex - 1, 0);
    const nextUser = visibleUsers[nextIndex];
    if (!nextUser) return;
    selectUser(nextUser.id);
    window.requestAnimationFrame(() => {
      document.querySelector(`tr[data-admin-user="${nextUser.id}"]`)?.focus();
    });
  };

  // Экспорт того, что сейчас на экране (поиск/фильтр/сортировка учитываются).
  // Разделитель «;» и BOM - чтобы Excel с русской локалью открывал файл сразу.
  const exportCsv = () => {
    if (visibleUsers.length === 0) return;
    const header = ["ID", "Логин", "Роль", "Elo", "Уровень навыка", "Регистрация", "Шахматные аккаунты"];
    const rows = visibleUsers.map((u) => [
      u.id,
      u.login,
      roleLabel(u.role),
      u.elo ?? "",
      SKILL_LEVEL_LABELS[u.skill_band] ?? "",
      u.created_at ?? "",
      (u.chess_accounts || [])
        .map((account) => {
          const rating = account.rating != null ? ` (${account.rating})` : "";
          return `${platformLabel(account.platform)}: ${account.username || "—"}${rating}`;
        })
        .join("; "),
    ]);
    const escapeCell = (value) => {
      const text = String(value ?? "");
      return /[";\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
    };
    const csv = [header, ...rows].map((row) => row.map(escapeCell).join(";")).join("\r\n");
    const blob = new Blob([`\uFEFF${csv}`], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `gigachess-users-${new Date().toISOString().slice(0, 10)}.csv`;
    document.body.append(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    pushToast(
      "success",
      `Экспортировано ${visibleUsers.length} ${usersPlural(visibleUsers.length)} в CSV.`,
    );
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
        <h1>Пользователи и прогресс обучения</h1>
        {!loading && users.length > 0 && (
          <span className="admin-heading-count">
            {users.length} {usersPlural(users.length)}
          </span>
        )}
      </section>

      <AdminToastStack toasts={toasts} dismiss={dismissToast} />

      {loading ? (
        <UsersSkeleton />
      ) : (
        <>
          <section className="admin-summary" aria-label="Сводка по пользователям">
            <div className="admin-summary-heroes">
              <StatCard hero accent label="Всего пользователей" value={dashboard.total} />
              <StatCard hero accent label="Новых за 30 дней" value={dashboard.new30} />
            </div>
            <div className="admin-summary-secondary">
              <StatCard label="Администраторы" value={dashboard.admins} />
              <StatCard label="Ученики" value={dashboard.learners} />
              <StatCard label="Новых за 7 дней" value={dashboard.new7} />
              <StatCard
                label="Средний Elo"
                value={dashboard.avgElo != null ? dashboard.avgElo : 0}
              />
            </div>
          </section>

          {users.length === 0 ? (
            <section className="admin-empty">Пользователей пока нет.</section>
          ) : (
            <>
              <section className="admin-table-panel" aria-label="Список пользователей">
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
                  <div className="admin-toolbar-actions">
                    <button
                      type="button"
                      className="admin-btn"
                      onClick={() => loadUsers()}
                      disabled={loading}
                    >
                      Обновить
                    </button>
                    <button
                      type="button"
                      className="admin-btn"
                      onClick={exportCsv}
                      disabled={visibleUsers.length === 0}
                      title="Сохранить отображаемых пользователей в CSV"
                    >
                      Экспорт CSV
                    </button>
                  </div>
                </div>

                <div className="admin-table-wrap">
                  <table className="admin-table">
                    <thead>
                      <tr>
                        {TABLE_COLUMNS.map((column) => {
                          const active = sort.field === column.field;
                          const direction = active
                            ? sort.dir === "asc"
                              ? "admin-table__sort--asc"
                              : "admin-table__sort--desc"
                            : "";
                          return (
                            <th
                              key={column.field}
                              data-col={column.field}
                              aria-sort={active ? (sort.dir === "asc" ? "ascending" : "descending") : "none"}
                            >
                              <button
                                type="button"
                                className={`admin-table__sort ${direction}`}
                                onClick={() => toggleSort(column)}
                              >
                                {column.label}
                              </button>
                            </th>
                          );
                        })}
                      </tr>
                    </thead>
                    <tbody onKeyDown={onTableKeyDown}>
                      {visibleUsers.length === 0 ? (
                        <tr className="admin-table__row admin-table__row-empty">
                          <td colSpan={TABLE_COLUMNS.length}>
                            Ничего не найдено - измените поиск или фильтр.
                          </td>
                        </tr>
                      ) : (
                        visibleUsers.map((u, index) => {
                          const isSelected = hasSelection && selectedId === u.id;
                          return (
                            <tr
                              key={u.id}
                              data-admin-user={u.id}
                              // Roving tabindex: Tab заходит в таблицу один раз -
                              // на выбранную (или первую) строку, дальше стрелки.
                              tabIndex={
                                isSelected ? 0 : !hasSelection && index === 0 ? 0 : -1
                              }
                              className={`admin-table__row ${isSelected ? "admin-table__row--active" : ""}`}
                              aria-current={isSelected ? "true" : undefined}
                              onClick={() => selectUser(u.id)}
                            >
                              <td className="admin-table__cell-login">
                                <span className="admin-user__avatar" aria-hidden="true">
                                  {u.is_admin || u.role === "admin" ? "♛" : "♟"}
                                </span>
                                <strong>{u.login}</strong>
                              </td>
                              <td>
                                <span
                                  className={`admin-role-badge ${u.role === "admin" ? "admin-role-badge--admin" : ""}`}
                                >
                                  {roleLabel(u.role)}
                                </span>
                              </td>
                              <td
                                className="admin-table__cell-muted"
                                title={compactRatings(u.chess_accounts) || "Нет привязанных рейтингов"}
                              >
                                {compactRatings(u.chess_accounts) || "—"}
                                {u.elo != null ? ` · ${u.elo}` : ""}
                              </td>
                              <td className="admin-table__cell-skill">
                                {SKILL_LEVEL_LABELS[u.skill_band] || "Не определён"}
                              </td>
                              <td className="admin-table__cell-date">
                                {formatDateShort(u.created_at)}
                              </td>
                            </tr>
                          );
                        })
                      )}
                    </tbody>
                  </table>
                </div>
              </section>

              <div className="admin-count">
                Показано {visibleUsers.length} из {users.length}
              </div>

              <div className="admin-detail-zone">
                {detailLoading && <DetailSkeleton />}
                {detailError && <div className="admin-warning">{detailError}</div>}

                {!detailLoading && !detail && !detailError && (
                  <section className="admin-empty">
                    Выберите пользователя в таблице, чтобы увидеть профиль и статистику.
                  </section>
                )}

                {!detailLoading && detailUser && !detailError && (
                  <div className="admin-detail-grid">
                    <div className="admin-detail-col">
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
                              <StatCard
                                label="Email"
                                value={detailUser.email}
                                action={
                                  detailUser.email ? (
                                    <StatIconAction
                                      label="Скопировать email"
                                      onClick={async () => {
                                        const ok = await copyText(detailUser.email);
                                        pushToast(
                                          ok ? "success" : "error",
                                          ok
                                            ? "Email скопирован в буфер обмена."
                                            : "Не удалось скопировать email.",
                                        );
                                      }}
                                    >
                                      {CopyIcon}
                                    </StatIconAction>
                                  ) : null
                                }
                              />
                              <StatCard
                                label="В системе с"
                                value={formatDate(detailUser.created_at)}
                              />
                              {(detailUser.chess_accounts || []).map((account) => {
                                const profileUrl = chessProfileUrl(account);
                                return (
                                  <StatCard
                                    key={account.platform}
                                    label={`${platformLabel(account.platform)}${account.rating_type ? ` · ${account.rating_type}` : ""}`}
                                    value={account.username || account.rating || "Нет данных"}
                                    action={
                                      profileUrl ? (
                                        <StatIconAction
                                          href={profileUrl}
                                          label={`Открыть профиль на ${platformLabel(account.platform)}`}
                                        >
                                          {ExternalIcon}
                                        </StatIconAction>
                                      ) : null
                                    }
                                  />
                                );
                              })}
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
                    </div>

                    <div className="admin-detail-col">
                      <div className="admin-tracks">
                        <section className="admin-card">
                          <h3>Учебный курс</h3>
                          <div className="admin-stats">
                            <StatCard
                              label="Завершено модулей"
                              value={`${training?.modules?.completed ?? 0} / ${training?.modules?.total ?? 0}`}
                            />
                            <StatCard
                              label="Прогресс"
                              value={`${training?.modules?.percent ?? 0}%`}
                            />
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
                              value={learning?.accuracy != null ? `${learning.accuracy}%` : "0%"}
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
                    </div>
                  </div>
                )}
              </div>
            </>
          )}
        </>
      )}
    </>
  );
}
