import { ProfileTrends } from "./Club.jsx";
import { useCallback, useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  changeNickname,
  deleteAvatar,
  fetchCurrentUser,
  fetchLinkedChessAccounts,
  getAccessToken,
  linkChessAccount,
  unlinkChessAccount,
  uploadAvatar,
} from "../api.js";
import ChessAccountsSection from "./ChessAccountsSection.jsx";
import ProgressWidget from "./ProgressWidget.jsx";
import RatingBandProgress from "./RatingBandProgress.jsx";
import ProfileStatistics from "./ProfileStatistics.jsx";
import UserRecordsWidget from "./UserRecordsWidget.jsx";
import PhaseAccuracyWidget from "./PhaseAccuracyWidget.jsx";
import OpeningStats from "./OpeningStats.jsx";
import AccountPrivacy from "./AccountPrivacy.jsx";
import SiteFooter from "./SiteFooter.jsx";
import "./UserProfilePage.css";

function formatDate(value) {
  if (!value) return "0";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "0";
  return new Intl.DateTimeFormat("ru-RU", {
    day: "2-digit",
    month: "long",
    year: "numeric",
  }).format(date);
}

function platformLabel(platform) {
  return platform === "chesscom" ? "Chess.com" : "Lichess";
}

/*
 * Привязка публичного шахматного аккаунта (soft link, без OAuth).
 * Бэкенд сам подтягивает рейтинг и/games/ профиля при привязке.
 */
function LinkedAccountsSection() {
  const [accounts, setAccounts] = useState([]);
  const [loading, setLoading] = useState(true);
  const [username, setUsername] = useState("");
  const [platform, setPlatform] = useState("lichess");
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState(null);

  const load = useCallback(async () => {
    // Без токена эндпоинт вернёт 401 - не дёргаем его для гостей.
    if (!getAccessToken()) {
      setAccounts([]);
      setLoading(false);
      return;
    }
    try {
      const data = await fetchLinkedChessAccounts();
      setAccounts(data.items || []);
    } catch {
      // Секция не должна ломать профиль при временном сбое API.
      setAccounts([]);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const handleLink = async (event) => {
    event.preventDefault();
    const name = username.trim();
    if (!name || busy) return;
    setBusy(true);
    setNotice(null);
    try {
      const data = await linkChessAccount(name, platform);
      setAccounts((prev) => {
        const next = prev.filter((item) => item.platform !== data.account.platform);
        return [...next, data.account];
      });
      setUsername("");
      setNotice({ type: "ok", text: `Аккаунт ${data.account.username} привязан.` });
    } catch (err) {
      setNotice({
        type: "error",
        text:
          (typeof err?.response?.data?.detail === "string" && err.response.data.detail) ||
          err?.message ||
          "Не удалось привязать аккаунт. Проверьте ник и попробуйте снова.",
      });
    } finally {
      setBusy(false);
    }
  };

  const handleUnlink = async (acc) => {
    if (busy) return;
    setBusy(true);
    setNotice(null);
    try {
      await unlinkChessAccount(acc.platform);
      setAccounts((prev) => prev.filter((item) => item.platform !== acc.platform));
      setNotice({ type: "ok", text: `Аккаунт ${acc.username} отвязан.` });
    } catch (err) {
      setNotice({
        type: "error",
        text: (typeof err?.response?.data?.detail === "string" && err.response.data.detail) || err?.message || "Не удалось отвязать аккаунт.",
      });
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="user-profile-section">
      <div className="user-profile-section-heading">
        <div>
          <h2>Привязанные аккаунты</h2>
        </div>
        <p>Привяжите публичный профиль Lichess или Chess.com.</p>
      </div>

      {notice && (
        <div
          className={`user-profile-warning ${
            notice.type === "ok" ? "user-profile-warning--ok" : ""
          }`}
          role={notice.type === "ok" ? "status" : "alert"}
        >
          {notice.text}
        </div>
      )}

      {loading ? (
        <p className="user-profile-muted">Загружаем список аккаунтов…</p>
      ) : accounts.length > 0 ? (
        <div className="user-profile-accounts">
          {accounts.map((acc) => (
            <div className="user-profile-account" key={`${acc.platform}-${acc.username}`}>
              <div className="user-profile-account-main">
                <strong>{acc.username}</strong>
                <span>
                  {platformLabel(acc.platform)}
                  {acc.rating != null ? ` · ${acc.rating_type || "рейтинг"} ${acc.rating}` : ""}
                  {!acc.rating_usable ? " · рейтинг уточняется" : ""}
                </span>
              </div>
              <button
                type="button"
                className="user-profile-account-remove"
                onClick={() => handleUnlink(acc)}
                disabled={busy}
              >
                Отвязать
              </button>
            </div>
          ))}
        </div>
      ) : (
        <p className="user-profile-muted">Аккаунты пока не привязаны.</p>
      )}

      <form className="user-profile-account-form" onSubmit={handleLink}>
        <select
          value={platform}
          onChange={(e) => setPlatform(e.target.value)}
          aria-label="Платформа"
        >
          <option value="lichess">Lichess</option>
          <option value="chesscom">Chess.com</option>
        </select>
        <input
          type="text"
          value={username}
          onChange={(e) => setUsername(e.target.value)}
          placeholder="Имя пользователя"
          aria-label="Имя пользователя на платформе"
        />
        <button type="submit" disabled={busy || !username.trim()}>
          {busy ? "Сохраняем…" : "Привязать"}
        </button>
      </form>
    </section>
  );
}

/*
 * Смена логина и отображаемого имени за GigaCoin. Старый логин освобождается.
 * Каждая следующая смена дороже: цену и счётчик смен считает сервер.
 */
/*
 * Дата последней смены логина. Сервер хранит время в UTC, но SQLite может
 * отдать ISO-строку без зоны - тогда дописываем Z, иначе браузер примет
 * её за локальное время и у даты появится сдвиг на часовой пояс.
 */
function formatNicknameChangedAt(value) {
  if (!value) return null;
  const normalized = /(?:Z|[+-]\d{2}:?\d{2})$/i.test(value) ? value : `${value}Z`;
  const date = new Date(normalized);
  if (Number.isNaN(date.getTime())) return null;
  return date.toLocaleDateString("ru-RU", {
    day: "numeric",
    month: "long",
    year: "numeric",
  });
}

function NicknameSection({ profile, onChanged }) {
  const currentNickname = profile?.login || profile?.nickname || "";
  const price = Number(profile?.nickname_change_price ?? 10);
  const balance = Number(profile?.gigacoins || 0);
  const changes = Number(profile?.nickname_changes || 0);
  const changedAt = formatNicknameChangedAt(profile?.nickname_changed_at);
  const [nickname, setNickname] = useState(currentNickname);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState(null);

  useEffect(() => {
    setNickname(currentNickname);
  }, [currentNickname]);

  const trimmed = nickname.trim();
  const canSubmit =
    !busy &&
    trimmed.length >= 3 &&
    trimmed.length <= 32 &&
    trimmed.toLocaleLowerCase("ru") !== currentNickname.toLocaleLowerCase("ru");

  const handleSubmit = async (event) => {
    event.preventDefault();
    if (!canSubmit) return;
    setBusy(true);
    setNotice(null);
    try {
      const result = await changeNickname(trimmed);
      onChanged?.(result.user);
      setNickname(result.user?.login || result.user?.nickname || trimmed);
      setNotice({
        type: "ok",
        text: `Логин изменён. Вход теперь выполняется по новому логину. Списано ${result.price_paid} GigaCoin, следующая смена будет стоить ${result.next_price}.`,
      });
    } catch (err) {
      setNotice({
        type: "error",
        text:
          (typeof err?.response?.data?.detail === "string" && err.response.data.detail) ||
          err?.message ||
          "Не удалось изменить никнейм. Попробуйте ещё раз.",
      });
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="user-profile-section">
      <div className="user-profile-section-heading">
        <div>
          <div className="user-profile-kicker">Вход в аккаунт</div>
          <h2>Логин</h2>
        </div>
        <p>
          Смена логина стоит GigaCoin. После смены вход выполняется по новому
          логину, а старый логин освобождается. Цена каждой следующей смены удваивается.
        </p>
      </div>

      <form className="user-profile-account-form" onSubmit={handleSubmit}>
        <input
          type="text"
          value={nickname}
          onChange={(e) => setNickname(e.target.value)}
          placeholder="Новый логин"
          aria-label="Новый логин"
          maxLength={32}
          disabled={busy}
        />
        <button type="submit" disabled={!canSubmit}>
          {busy ? "Меняем…" : `Сменить за ✦ ${price}`}
        </button>
      </form>

      <p className="user-profile-muted">
        Баланс: ✦ {balance.toLocaleString("ru-RU")}. Смен никнейма: {changes}.
        {changedAt ? ` Последняя смена: ${changedAt}.` : ""}
      </p>

      {notice && (
        <div
          className={`user-profile-warning ${
            notice.type === "ok" ? "user-profile-warning--ok" : ""
          }`}
          role={notice.type === "ok" ? "status" : "alert"}
        >
          {notice.text}
        </div>
      )}
    </section>
  );
}

function AccountManagement({ email, loading, onPrivacy }) {
  return (
    <section className="user-profile-section profile-management" aria-labelledby="management-title">
      <div className="user-profile-section-heading">
        <h2 id="management-title">Управление аккаунтом</h2>
      </div>
      <p>Управляйте персональными данными и доступом к своей учётной записи.</p>
      <div className="profile-management-row">
        <div>
          <h3>Электронная почта</h3>
          <p>{loading ? "Загрузка…" : email || "Привяжите почту, чтобы подтверждать запросы и восстанавливать доступ."}</p>
        </div>
        {email ? <span className="profile-email-status">Почта привязана</span> :
          <button type="button" className="profile-management-btn" aria-haspopup="dialog"
                  disabled={loading} onClick={() => onPrivacy("link-email")}>
            Привязать почту
          </button>}
      </div>
      <div className="profile-management-row">
        <div>
          <h3>Согласие на обработку персональных данных</h3>
          <p>После подтверждения отзыва данные удалятся сразу. Восстановить аккаунт будет нельзя.</p>
        </div>
        <button type="button" className="profile-management-btn" aria-haspopup="dialog"
                disabled={loading || !email} onClick={() => onPrivacy("withdraw-consent")}>
          Отозвать согласие
        </button>
      </div>
      <div className="profile-management-row">
        <div>
          <h3>Удаление аккаунта</h3>
          <p>После подтверждения доступ закроется. На восстановление будет 30 календарных дней.</p>
        </div>
        <button type="button" className="profile-privacy-trigger" aria-haspopup="dialog"
                disabled={loading || !email} onClick={() => onPrivacy("delete-account")}>
          <svg aria-hidden="true" width="17" height="17" viewBox="0 0 24 24" fill="none"
               stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
            <path d="M3 6h18M9 6V3h6v3m4 0-1 14a1 1 0 0 1-1 1H7a1 1 0 0 1-1-1L5 6m5 4v7m4-7v7" />
          </svg>
          Удалить мои данные
        </button>
      </div>
    </section>
  );
}

export default function UserProfilePage(props) {
  const [privacyAction, setPrivacyAction] = useState(null);
  const navigate = useNavigate();
  // Квитанция остаётся открытой после завершения сессии и скрытия профиля.
  return <>
    <ProfileContent {...props} onPrivacy={setPrivacyAction} />
    {privacyAction && <AccountPrivacy profileAction={privacyAction} user={props.user} onUserChange={props.onUserChange}
      onDismiss={() => {
        setPrivacyAction(null);
        if (!getAccessToken()) navigate("/", { replace: true });
      }} />}
  </>;
}

function ProfileContent({ user, onUserChange, onOpenOnboarding, onPrivacy }) {
  const navigate = useNavigate();
  const [profile, setProfile] = useState(user || null);
  const [loading, setLoading] = useState(Boolean(user));
  const [error, setError] = useState("");
  // Ошибку снимаем только при смене пользователя, а не при каждом обновлении
  // user (серия, GigaCoin): иначе настоящая ошибка загрузки исчезает молча.
  const lastUserIdRef = useRef(user?.id ?? null);

  const [avatarBusy, setAvatarBusy] = useState(false);
  const [avatarNotice, setAvatarNotice] = useState(null);
  const avatarInputRef = useRef(null);

  useEffect(() => {
    if (user) {
      const sameUser = lastUserIdRef.current === user.id;
      lastUserIdRef.current = user.id;
      setProfile(user);
      if (!sameUser) setError("");
    } else if (!getAccessToken()) {
      // Токена нет - пользователь вышел. Кэшированный профиль больше не
      // показываем, иначе он выглядит как активная сессия.
      lastUserIdRef.current = null;
      setProfile(null);
    }
  }, [user]);

  const handleNicknameChanged = useCallback(
    (updatedUser) => {
      if (!updatedUser) return;
      setProfile(updatedUser);
      onUserChange?.(updatedUser);
    },
    [onUserChange],
  );

  useEffect(() => {
    let cancelled = false;

    async function loadProfile() {
      // Без токена /me гарантированно вернёт 401. Не превращаем это
      // в ошибку профиля: страница покажет приглашение войти.
      if (!getAccessToken()) {
        setLoading(false);
        return;
      }
      try {
        setLoading(true);
        setError("");
        const freshUser = await fetchCurrentUser();
        if (cancelled) return;
        setProfile(freshUser);
        onUserChange?.(freshUser);
      } catch (err) {
        if (cancelled) return;
        // 401 - истёкшая сессия: интерсептор уже очистил токены и открыл
        // форму входа, а профиль ниже покажет приглашение войти. Не выдаём
        // это за непройденную анкету: она хранится на сервере.
        const status = err?.response?.status;
        if (status !== 401) {
          setError(
            (typeof err?.response?.data?.detail === "string" && err.response.data.detail) ||
              err?.message ||
              "Не удалось обновить данные профиля.",
          );
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    loadProfile();
    return () => {
      cancelled = true;
    };
  }, [onUserChange]);

  const handleAvatarFile = async (event) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file || avatarBusy) return;

    const allowedTypes = new Set(["image/jpeg", "image/png", "image/webp"]);
    if (!allowedTypes.has(file.type)) {
      setAvatarNotice({ type: "error", text: "Выберите JPEG, PNG или WebP." });
      return;
    }
    if (file.size > 5 * 1024 * 1024) {
      setAvatarNotice({ type: "error", text: "Файл больше 5 МБ." });
      return;
    }

    try {
      setAvatarBusy(true);
      setAvatarNotice(null);
      const updated = await uploadAvatar(file);
      setProfile(updated);
      onUserChange?.(updated);
      setAvatarNotice({ type: "ok", text: "Аватар обновлён." });
    } catch (err) {
      setAvatarNotice({
        type: "error",
        text:
          (typeof err?.response?.data?.detail === "string" && err.response.data.detail) ||
          err?.message ||
          "Не удалось загрузить аватар.",
      });
    } finally {
      setAvatarBusy(false);
    }
  };

  const handleAvatarDelete = async () => {
    if (avatarBusy || !profile?.avatar_url) return;
    try {
      setAvatarBusy(true);
      setAvatarNotice(null);
      const updated = await deleteAvatar();
      setProfile(updated);
      onUserChange?.(updated);
      setAvatarNotice({ type: "ok", text: "Аватар удалён." });
    } catch (err) {
      setAvatarNotice({
        type: "error",
        text:
          (typeof err?.response?.data?.detail === "string" && err.response.data.detail) ||
          err?.message ||
          "Не удалось удалить аватар.",
      });
    } finally {
      setAvatarBusy(false);
    }
  };

  if (!profile && !loading) {
    return (
      <main className="user-profile-page">
        <section className="user-profile-empty">
          Войдите в аккаунт, чтобы открыть профиль и прогресс обучения.
        </section>
      </main>
    );
  }

  // Звание считает backend (RATING_GROUPS): для 500 - «Начальный».
  const ratingBand = profile?.rating_band;
  const levelTitle = ratingBand
    ? ratingBand.rating_available
      ? ratingBand.current_band?.title || "Не определён"
      : "Не определён"
    : loading
      ? "…"
      : "Не определён";

  return (
    <main className="user-profile-page">
      <section className={`user-profile-card user-profile-card--accent-${profile?.equipped_profile_accent || "default"}`}>
        <div className="user-profile-avatar-editor">
          <div className={`user-profile-avatar user-profile-avatar--${profile?.equipped_avatar_frame || "default"}`}>
            {profile?.avatar_url ? (
              <img
                src={profile.avatar_url}
                alt={`Аватар ${profile?.login || "пользователя"}`}
              />
            ) : (
              <span aria-hidden="true">{profile?.is_admin ? "♛" : "♟"}</span>
            )}
          </div>

          <input
            ref={avatarInputRef}
            className="user-profile-avatar-input"
            aria-label="Файл аватара"
            type="file"
            accept="image/jpeg,image/png,image/webp"
            onChange={handleAvatarFile}
            disabled={avatarBusy}
          />
          <button
            type="button"
            className="user-profile-avatar-btn"
            aria-label={profile?.avatar_url ? "Изменить аватар" : "Загрузить аватар"}
            onClick={() => avatarInputRef.current?.click()}
            disabled={avatarBusy}
          >
            {avatarBusy ? "Обработка…" : profile?.avatar_url ? "Изменить" : "Загрузить"}
          </button>
          {profile?.avatar_url && (
            <button
              type="button"
              className="user-profile-avatar-btn user-profile-avatar-btn--remove"
              aria-label="Удалить аватар"
              onClick={handleAvatarDelete}
              disabled={avatarBusy}
            >
              Удалить
            </button>
          )}
          <small className="user-profile-avatar-hint">JPEG, PNG, WebP · до 5 МБ</small>
          {avatarNotice && (
            <small
              role="status"
              className={`user-profile-avatar-notice ${
                avatarNotice.type === "ok" ? "user-profile-avatar-notice--ok" : ""
              }`}
            >
              {avatarNotice.text}
            </small>
          )}
        </div>

        <div className="user-profile-main">
          <div className="user-profile-heading">
            <div>
              <div className="user-profile-kicker">Профиль пользователя</div>
              <h1>{profile?.nickname || profile?.login || "Пользователь"}</h1>
            </div>
            {profile?.is_admin && (
              <span className="user-profile-badge">Администратор</span>
            )}
          </div>

          <div className="user-profile-stats">
            <div className="user-profile-stat">
              <span>Шахматный уровень</span>
              <strong
                title={
                  ratingBand?.rating_available
                    ? `Рейтинг: ${ratingBand.rating.toLocaleString("ru-RU")}`
                    : undefined
                }
              >
                {levelTitle}
              </strong>
            </div>
            <div className="user-profile-stat">
              <span>Email</span>
              <strong>{profile?.email || "Не указан"}</strong>
            </div>
            <div className="user-profile-stat">
              <span>В системе с</span>
              <strong>{formatDate(profile?.created_at)}</strong>
            </div>
            <button
              type="button"
              className="user-profile-stat user-profile-stat--coins user-profile-stat--link"
              onClick={() => navigate("/gigacoins")}
              aria-label="Открыть магазин GigaCoin"
            >
              <span>Баланс GigaCoin</span>
              <strong>{Number(profile?.gigacoins || 0).toLocaleString("ru-RU")}</strong>
            </button>
          </div>

          <div className="user-profile-actions">
            <button type="button" className="user-profile-level-test-btn" onClick={() => navigate("/mistakes?tab=history")}>
              Мои партии против бота
            </button>
            <button type="button" className="user-profile-level-test-btn" onClick={() => navigate("/play?mode=tournament")}>
              Турнир за повышение
            </button>
            {/* Кнопка нужна только ученикам, которые ещё не проходили
                проверку уровня: после submit бэкенд ставит
                assessment_completed_at, и public() отдаёт
                assessment_completed: true - кнопка прячется. Администраторам
                стартовая оценка не требуется (бэкенд отвечает 403), поэтому
                им кнопку не показываем вообще. Во время загрузки свежих
                данных кнопку тоже не показываем, чтобы она не мигала тем,
                кто тест уже прошёл (начальный profile из кэша).

                Без анкеты тест не стартует (бэкенд отвечает 409), поэтому
                сначала ведём на анкету, а не на /level-test: раньше кнопка
                отправляла в тупик - страница теста показывала отказ. */}
            {!loading &&
              !profile?.assessment_completed &&
              profile?.role !== "admin" && (
              <button
                type="button"
                className="user-profile-level-test-btn"
                onClick={() =>
                  profile?.onboarding_completed
                    ? navigate("/level-test")
                    : onOpenOnboarding?.()
                }
              >
                {profile?.onboarding_completed
                  ? "Проверить тактику"
                  : "Заполнить анкету"}
              </button>
            )}
          </div>

          {error && <div className="user-profile-warning" role="alert">{error}</div>}

          <ChessAccountsSection user={profile} embedded />
        </div>
      </section>

      <NicknameSection profile={profile} onChanged={handleNicknameChanged} />

      {profile?.id && <ProfileStatistics key={profile.id} userId={profile.id} />}
      <UserRecordsWidget />
      <PhaseAccuracyWidget />
      <ProfileTrends />
      <OpeningStats />

      <section className="user-profile-progress-section">
        <div className="user-profile-section-heading">
          <div>
            <h2>Прогресс</h2>
          </div>
        </div>

        <RatingBandProgress compact userId={profile?.id ?? user?.id} />
        <ProgressWidget />
      </section>
      <AccountManagement email={profile?.email} loading={loading || !profile?.id} onPrivacy={onPrivacy} />
      <SiteFooter />
    </main>
  );
}
