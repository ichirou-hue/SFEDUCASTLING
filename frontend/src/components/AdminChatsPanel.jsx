import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import {
  downloadAdminAnonymousChat,
  downloadAdminUserChat,
  fetchAdminAnonymousChat,
  fetchAdminChatUsers,
  fetchAdminUserChat,
} from "../api.js";
import { adminErrorMessage, adminNumberFormat, formatAdminDateTime } from "../adminFormat.js";
import { AdminToastStack, Skeleton, StatCard, useAdminToasts } from "./AdminUi.jsx";
import "./AdminChatsPanel.css";

/*
 * Раздел «Чаты» админки (роут /admin/chats): история общения пользователей
 * с ИИ-ассистентом из таблицы chat_messages.
 *
 * Слева - пользователи с сохранённой историей (поиск по логину на клиенте)
 * и отдельный пункт «Анонимные» (гости и удалённые аккаунты, user_id NULL).
 * Справа - переписка выбранного: сообщения идут хронологически, первая
 * выдача показывает конец истории, «Показать ещё» догружает старые вверх.
 * Выбор хранится в query (?user=<id> | ?user=guest): deep-link, F5 и
 * кнопки «назад/вперёд» работают без отдельного стейта.
 */

const PAGE_SIZE = 50;
const SILENT_REFRESH_MS = 60 * 1000;
const EMPTY_ANONYMOUS = { messages: 0, last_message_at: null };
const fmt = adminNumberFormat;

function chatErrorMessage(error) {
  return adminErrorMessage(error, {
    forbidden: "Для просмотра истории чатов нужны права администратора.",
    fallback: "Не удалось загрузить историю чата.",
  });
}

function useDebouncedValue(value, delay = 350) {
  const [debounced, setDebounced] = useState(value.trim());
  useEffect(() => {
    const timer = setTimeout(() => setDebounced(value.trim()), delay);
    return () => clearTimeout(timer);
  }, [value, delay]);
  return debounced;
}

function UsersSkeleton() {
  return (
    <div className="chats-skeleton" aria-hidden="true">
      {Array.from({ length: 6 }, (_, index) => (
        <div key={index} className="chats-skeleton__row">
          <Skeleton h={30} w={30} />
          <div className="chats-skeleton__lines">
            <Skeleton h={12} w="62%" mb={5} />
            <Skeleton h={10} w="44%" />
          </div>
        </div>
      ))}
    </div>
  );
}

function ThreadSkeleton() {
  return (
    <div className="chats-messages chats-messages--skeleton" aria-hidden="true">
      {[0, 1, 2, 3].map((index) => (
        <div
          key={index}
          className={`chats-bubble-skeleton chats-bubble-skeleton--${index % 2 === 0 ? "left" : "right"}`}
        >
          <Skeleton h={10} w="32%" mb={8} />
          <Skeleton h={12} w="94%" mb={5} />
          <Skeleton h={12} w="68%" />
        </div>
      ))}
    </div>
  );
}

export default function AdminChatsPanel() {
  const { toasts, push: pushToast, dismiss: dismissToast } = useAdminToasts();
  const [searchParams, setSearchParams] = useSearchParams();

  const rawTarget = searchParams.get("user");
  const targetIsGuest = rawTarget === "guest";
  const parsedUserId = rawTarget != null && !targetIsGuest ? Number(rawTarget) : null;
  const selectedUserId =
    parsedUserId != null && Number.isFinite(parsedUserId) ? parsedUserId : null;
  const hasSelection = targetIsGuest || selectedUserId != null;
  const targetKey = targetIsGuest ? "guest" : selectedUserId != null ? String(selectedUserId) : "";

  const [usersData, setUsersData] = useState(null);
  const [usersLoading, setUsersLoading] = useState(true);
  const [usersError, setUsersError] = useState("");
  const [loginFilter, setLoginFilter] = useState("");
  const usersLoadedAt = useRef(0);

  const loadUsers = useCallback(
    async ({ silent = false } = {}) => {
      if (!silent) setUsersLoading(true);
      try {
        const data = await fetchAdminChatUsers();
        setUsersData(data);
        setUsersError("");
        usersLoadedAt.current = Date.now();
      } catch (err) {
        const message = chatErrorMessage(err);
        setUsersError(message);
        if (!silent) pushToast("error", message);
      } finally {
        if (!silent) setUsersLoading(false);
      }
    },
    [pushToast],
  );

  useEffect(() => {
    loadUsers();
  }, [loadUsers]);

  // Возврат на вкладку/окно спустя > минуты - тихо обновляем список.
  useEffect(() => {
    const onVisibilityChange = () => {
      if (document.visibilityState !== "visible") return;
      if (Date.now() - usersLoadedAt.current < SILENT_REFRESH_MS) return;
      loadUsers({ silent: true });
    };
    document.addEventListener("visibilitychange", onVisibilityChange);
    return () => document.removeEventListener("visibilitychange", onVisibilityChange);
  }, [loadUsers]);

  const chatUsers = usersData?.users || [];
  const anonymous = usersData?.anonymous || EMPTY_ANONYMOUS;

  const visibleUsers = useMemo(() => {
    const query = loginFilter.trim().toLowerCase();
    if (!query) return chatUsers;
    return chatUsers.filter(
      (item) =>
        (item.login || "").toLowerCase().includes(query) ||
        (item.nickname || "").toLowerCase().includes(query),
    );
  }, [chatUsers, loginFilter]);

  const summaryPills = useMemo(() => {
    if (!usersData) return null;
    const userMessages = (usersData.users || []).reduce(
      (sum, item) => sum + (Number(item.messages) || 0),
      0,
    );
    const anonymousMessages = Number(usersData.anonymous?.messages) || 0;
    return {
      users: (usersData.users || []).length,
      messages: userMessages + anonymousMessages,
      anonymous: anonymousMessages,
    };
  }, [usersData]);

  const [chat, setChat] = useState(null);
  const [chatLoading, setChatLoading] = useState(false);
  const [chatError, setChatError] = useState("");
  const [loadingOlder, setLoadingOlder] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [chatSearch, setChatSearch] = useState("");
  const [refreshTick, setRefreshTick] = useState(0);
  const debouncedSearch = useDebouncedValue(chatSearch);
  // Пустое поле поиска применяется сразу: очистка не ждёт дебаунс.
  const trimmedSearch = chatSearch.trim();
  const effectiveSearch = trimmedSearch === "" ? "" : debouncedSearch;

  const requestKey = hasSelection ? `${targetKey}|${effectiveSearch}` : "";
  const lastRequestKeyRef = useRef("");
  const chatSeq = useRef(0);

  useEffect(() => {
    if (!hasSelection) {
      lastRequestKeyRef.current = "";
      chatSeq.current += 1;
      setChat(null);
      setChatError("");
      setChatLoading(false);
      return undefined;
    }

    const seq = ++chatSeq.current;
    const requestChanged = lastRequestKeyRef.current !== requestKey;
    lastRequestKeyRef.current = requestKey;
    if (requestChanged) {
      setChat(null);
    }
    setChatError("");
    setChatLoading(true);

    let active = true;
    const params = { limit: PAGE_SIZE, offset: 0, search: effectiveSearch || undefined };
    const request = targetIsGuest
      ? fetchAdminAnonymousChat(params)
      : fetchAdminUserChat(selectedUserId, params);
    request
      .then((result) => {
        if (!active || seq !== chatSeq.current) return;
        setChat(result);
      })
      .catch((err) => {
        if (!active || seq !== chatSeq.current) return;
        setChatError(chatErrorMessage(err));
      })
      .finally(() => {
        if (active && seq === chatSeq.current) setChatLoading(false);
      });

    return () => {
      active = false;
    };
  }, [hasSelection, requestKey, targetIsGuest, selectedUserId, effectiveSearch, refreshTick]);

  const selectTarget = (value) => {
    setChatSearch("");
    const next = new URLSearchParams(searchParams);
    next.set("user", String(value));
    setSearchParams(next);
  };

  const loadOlder = async () => {
    if (!hasSelection || !chat || loadingOlder || chatLoading) return;
    if (!chat.pagination?.has_more) return;
    const seq = chatSeq.current;
    const offset = chat.messages.length;
    setLoadingOlder(true);
    try {
      const params = { limit: PAGE_SIZE, offset, search: effectiveSearch || undefined };
      const data = targetIsGuest
        ? await fetchAdminAnonymousChat(params)
        : await fetchAdminUserChat(selectedUserId, params);
      if (seq !== chatSeq.current) return;
      setChat((prev) =>
        prev
          ? {
              ...prev,
              messages: [...data.messages, ...prev.messages],
              summary: data.summary,
              pagination: data.pagination,
            }
          : data,
      );
    } catch (err) {
      if (seq === chatSeq.current) {
        pushToast("error", chatErrorMessage(err));
      }
    } finally {
      setLoadingOlder(false);
    }
  };

  const selectedFromList =
    selectedUserId != null ? chatUsers.find((item) => item.id === selectedUserId) : null;
  const activeUser = chat?.user || selectedFromList || null;
  const messages = chat?.messages || [];
  const summary = chat?.summary;
  const pagination = chat?.pagination;

  const exportCsv = async () => {
    if (!hasSelection || exporting) return;
    setExporting(true);
    try {
      const params = { search: effectiveSearch || undefined };
      const blob = targetIsGuest
        ? await downloadAdminAnonymousChat(params)
        : await downloadAdminUserChat(selectedUserId, params);
      const safeLogin = String(
        targetIsGuest
          ? "anonymous"
          : chat?.user?.login || selectedFromList?.login || `user-${selectedUserId}`,
      ).replace(/[^0-9A-Za-z_.-]+/g, "_");
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `chat-${safeLogin}-${new Date().toISOString().slice(0, 10)}.csv`;
      document.body.append(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      pushToast("success", "История чата экспортирована в CSV.");
    } catch (err) {
      pushToast(
        "error",
        adminErrorMessage(err, {
          forbidden: "Для экспорта истории чата нужны права администратора.",
          fallback: "Не удалось экспортировать историю чата.",
        }),
      );
    } finally {
      setExporting(false);
    }
  };

  const title = targetIsGuest
    ? "Анонимные чаты"
    : activeUser?.login || (selectedUserId != null ? `Пользователь #${selectedUserId}` : "");

  return (
    <>
      <section className="admin-heading">
        <h1>Чаты с ИИ</h1>
        {!usersLoading && summaryPills && (
          <div className="admin-heading-pills">
            <span className="admin-heading-pill">
              Пользователей с историей: {fmt.format(summaryPills.users)}
            </span>
            <span className="admin-heading-pill">
              Сообщений: {fmt.format(summaryPills.messages)}
            </span>
            <span className="admin-heading-pill">
              Анонимных: {fmt.format(summaryPills.anonymous)}
            </span>
          </div>
        )}
      </section>

      <AdminToastStack toasts={toasts} dismiss={dismissToast} />

      <div className="chats-layout">
        <aside className="admin-card chats-users" aria-label="Пользователи с историей чата">
          <div className="chats-users__head">
            <div>
              <h2>Кому писали</h2>
              <span className="chats-users__hint">Логин и время последнего сообщения</span>
            </div>
            <button
              type="button"
              className="chats-link-btn"
              onClick={() => loadUsers()}
              disabled={usersLoading}
              title="Обновить список пользователей"
            >
              {usersLoading ? "…" : "Обновить"}
            </button>
          </div>
          <input
            className="admin-search chats-users__search"
            type="search"
            placeholder="Поиск по логину…"
            value={loginFilter}
            onChange={(event) => setLoginFilter(event.target.value)}
            aria-label="Поиск пользователя по логину"
          />

          {usersLoading && !usersData ? (
            <UsersSkeleton />
          ) : usersError && !usersData ? (
            <p className="chats-error" role="alert">
              {usersError}
            </p>
          ) : (
            <>
              {visibleUsers.length === 0 ? (
                <p className="chats-empty-note">
                  {chatUsers.length === 0
                    ? "Пока ни у одного пользователя нет истории чата."
                    : "Пользователи с таким логином не найдены."}
                </p>
              ) : (
                <ul className="chats-users__list">
                  {visibleUsers.map((item) => {
                    const active = !targetIsGuest && selectedUserId === item.id;
                    return (
                      <li key={item.id}>
                        <button
                          type="button"
                          className={`chats-user${active ? " chats-user--active" : ""}`}
                          aria-pressed={active}
                          onClick={() => selectTarget(item.id)}
                        >
                          <span className="chats-user__avatar" aria-hidden="true">
                            {item.is_admin ? "♛" : "♟"}
                          </span>
                          <span className="chats-user__main">
                            <strong className="chats-user__login">{item.login}</strong>
                            <span className="chats-user__meta">
                              {formatAdminDateTime(item.last_message_at)}
                            </span>
                          </span>
                          <span
                            className="chats-user__count"
                            title={`Сообщений: ${item.messages}`}
                          >
                            {fmt.format(item.messages)}
                          </span>
                        </button>
                      </li>
                    );
                  })}
                </ul>
              )}

              <div className="chats-users__anon">
                <button
                  type="button"
                  className={`chats-user chats-user--anon${targetIsGuest ? " chats-user--active" : ""}`}
                  aria-pressed={targetIsGuest}
                  onClick={() => selectTarget("guest")}
                >
                  <span className="chats-user__avatar" aria-hidden="true">
                    ?
                  </span>
                  <span className="chats-user__main">
                    <strong className="chats-user__login">Анонимные</strong>
                    <span className="chats-user__meta">
                      Гости и удалённые
                      {anonymous.last_message_at
                        ? ` · ${formatAdminDateTime(anonymous.last_message_at)}`
                        : ""}
                    </span>
                  </span>
                  <span className="chats-user__count" title="Сообщений без аккаунта">
                    {fmt.format(anonymous.messages || 0)}
                  </span>
                </button>
              </div>
            </>
          )}
        </aside>

        <div className="chats-thread-col">
          {!hasSelection ? (
            <section className="admin-empty">
              Выберите пользователя слева или откройте анонимные чаты, чтобы посмотреть
              переписку с ИИ-ассистентом.
            </section>
          ) : (
            <>
              <section className="admin-card chats-head">
                <div className="chats-head__title">
                  <span className="chats-user__avatar chats-head__avatar" aria-hidden="true">
                    {targetIsGuest ? "?" : activeUser?.is_admin ? "♛" : "♟"}
                  </span>
                  <div>
                    <h2>{title}</h2>
                    <p className="admin-muted">
                      {targetIsGuest
                        ? "Гости и удалённые аккаунты: сообщения без привязки к пользователю."
                        : `${activeUser?.is_admin || activeUser?.role === "admin" ? "Администратор" : "Ученик"} · история переписки с ИИ-ассистентом`}
                    </p>
                  </div>
                </div>

                <div className="chats-stats">
                  <StatCard
                    label="Сообщений"
                    value={summary ? fmt.format(summary.total) : "—"}
                  />
                  <StatCard
                    label="Первое"
                    value={summary?.first_at ? formatAdminDateTime(summary.first_at) : "—"}
                  />
                  <StatCard
                    label="Последнее"
                    value={summary?.last_at ? formatAdminDateTime(summary.last_at) : "—"}
                  />
                </div>

                <div className="chats-toolbar">
                  <input
                    className="admin-search chats-toolbar__search"
                    type="search"
                    placeholder="Поиск по тексту сообщений…"
                    value={chatSearch}
                    maxLength={200}
                    onChange={(event) => setChatSearch(event.target.value)}
                    aria-label="Поиск по тексту сообщений"
                  />
                  <button
                    type="button"
                    className="admin-btn"
                    onClick={() => setRefreshTick((value) => value + 1)}
                    disabled={chatLoading}
                  >
                    {chatLoading ? "Обновляем…" : "Обновить"}
                  </button>
                  <button
                    type="button"
                    className="admin-btn"
                    onClick={exportCsv}
                    disabled={exporting || chatLoading}
                    title="Сохранить историю в CSV (учитывает поиск)"
                  >
                    {exporting ? "Экспортируем…" : "Экспорт CSV"}
                  </button>
                </div>
              </section>

              {chatError && (
                <div className="chats-error" role="alert">
                  {chatError}
                </div>
              )}

              {(!chatError || chat) && (
                <section className="admin-card chats-thread" aria-busy={chatLoading}>
                  <div className="chats-thread__head">
                    <h3>Переписка</h3>
                    {effectiveSearch ? (
                      <span className="chats-found">
                        {pagination
                          ? `Найдено: ${fmt.format(pagination.total)} из ${fmt.format(summary?.total ?? 0)}`
                          : "Ищем…"}
                      </span>
                    ) : pagination && summary ? (
                      <span className="chats-found">
                        Показано: {fmt.format(messages.length)} из {fmt.format(summary.total)}
                      </span>
                    ) : null}
                  </div>

                  {chatLoading && !chat ? (
                    <ThreadSkeleton />
                  ) : !chat ? (
                    <p className="chats-empty-note">История не загружена.</p>
                  ) : messages.length === 0 ? (
                    <p className="chats-empty-note">
                      {effectiveSearch
                        ? "По этому запросу сообщений не найдено."
                        : targetIsGuest
                          ? "Анонимных сообщений пока нет."
                          : "У пользователя пока нет истории переписки."}
                    </p>
                  ) : (
                    <>
                      {pagination?.has_more && (
                        <div className="chats-more">
                          <button
                            type="button"
                            className="admin-btn"
                            onClick={loadOlder}
                            disabled={loadingOlder || chatLoading}
                          >
                            {loadingOlder ? "Загружаем…" : "Показать ещё"}
                          </button>
                          <span className="admin-muted">
                            Загружено {fmt.format(messages.length)} из{" "}
                            {fmt.format(pagination.total)}
                          </span>
                        </div>
                      )}

                      <ol className="chats-messages">
                        {messages.map((message) => {
                          const isUser = message.role === "user";
                          return (
                            <li
                              key={message.id}
                              className={`chats-message chats-message--${isUser ? "user" : "assistant"}`}
                            >
                              <div className="chats-message__head">
                                <span className="chats-message__author">
                                  {message.role_label || (isUser ? "Пользователь" : "Ассистент")}
                                </span>
                                <time
                                  className="chats-message__time"
                                  dateTime={message.created_at || undefined}
                                >
                                  {formatAdminDateTime(message.created_at, { seconds: true })}
                                </time>
                              </div>
                              <div className="chats-message__text">{message.text}</div>
                            </li>
                          );
                        })}
                      </ol>
                    </>
                  )}
                </section>
              )}
            </>
          )}
        </div>
      </div>
    </>
  );
}
