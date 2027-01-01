import { useEffect, useState } from "react";
import {
  fetchPlayerProfile,
  login as apiLogin,
  register as apiRegister,
  registrationVersion,
} from "../api.js";
import { formatApiError } from "../apiErrors.js";
import "./Registration.css";
import { LEGAL_DOCS } from "../legalDocs.js";

const PLATFORM_LABELS = {
  lichess: "Lichess",
  "chess.com": "Chess.com",
  chesscom: "Chess.com",
};

const PERF_LABELS = {
  bullet: "Пуля",
  blitz: "Блиц",
  rapid: "Рапид",
  classical: "Классика",
  daily: "Днев.",
};

function normalizePlatform(value) {
  return value === "chess.com" || value === "chesscom" ? "chesscom" : "lichess";
}

export default function AuthModal({ isOpen, onClose, onSuccess, initialMode = "register", notice = "" }) {
  const [mode, setMode] = useState("register"); // "register" | "login"
  const [login, setLogin] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [cooldown, setCooldown] = useState(0);
  const [authError, setAuthError] = useState("");
  const [age, setAge] = useState("");
  const [guardian, setGuardian] = useState("");
  const [child, setChild] = useState(false);
  const [parent, setParent] = useState(false);
  const [version, setVersion] = useState("");
  const [pending, setPending] = useState(false);
  const years = /^\d{1,3}$/.test(age) && Number(age) <= 120 ? Number(age) : null;
  const minor = years !== null && years < 18;
  const under14 = minor && years < 14;
  function changeAge(value) {
    setAge(value);
    setConsentAccepted(false);
    setParent(false);
    setChild(false);
    setGuardian("");
    setAuthError("");
  }
  const [consentAccepted, setConsentAccepted] = useState(false);

  // Подтягивание профиля с Lichess / Chess.com (предпросмотр до регистрации)
  const [platform, setPlatform] = useState("lichess");
  const [username, setUsername] = useState("");
  const [profile, setProfile] = useState(null);
  const [profileLoading, setProfileLoading] = useState(false);
  const [profileError, setProfileError] = useState("");

  useEffect(() => {
    if (!isOpen) return;
    setMode(initialMode);
    setAuthError(notice || "");
    setPassword("");
    setEmail("");
    setUsername("");
    setProfile(null);
    setProfileError("");
    setAge("");
    setChild(false);
    setParent(false);
    setGuardian("");
    setPending(false);
    setConsentAccepted(false);
    setCooldown(0);
  }, [isOpen, initialMode, notice]);

  useEffect(() => {
    if (!isOpen || mode !== "register") return;
    let active = true;
    setVersion("");
    setConsentAccepted(false);
    setParent(false);
    registrationVersion().then(value => {
      if (active) setVersion(value);
    }).catch(() => {
      if (active) setAuthError("Не удалось загрузить версию согласия. Откройте регистрацию заново.");
    });
    return () => { active = false; };
  }, [isOpen, mode]);

  // Обратный отсчёт после 429: сервер вернул Retry-After, и повторять
  // запрос раньше срока бессмысленно — кнопка остаётся заблокированной.
  useEffect(() => {
    if (cooldown <= 0) return;
    const timer = setTimeout(() => setCooldown((value) => value - 1), 1000);
    return () => clearTimeout(timer);
  }, [cooldown]);

  if (!isOpen) return null;

  const isRegister = mode === "register";

  // Регистрация / вход через бэкенд (задача 64)
  const handleSubmit = async () => {
    if (submitting || cooldown > 0) return;
    const nick = login.trim();
    if (!nick || !password) {
      setAuthError("Введите логин и пароль");
      return;
    }
    if (isRegister && (years === null || !version)) {
      setAuthError(years === null ? "Укажите количество полных лет целым числом" : "Дождитесь загрузки согласия");
      return;
    }
    if (isRegister && !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email.trim())) {
      setAuthError("Проверьте адрес электронной почты");
      return;
    }
    if (isRegister && minor && (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(guardian.trim())
        || email.trim().toLowerCase() === guardian.trim().toLowerCase())) {
      setAuthError("Укажите отдельный адрес законного представителя");
      return;
    }
    if (isRegister && (!consentAccepted || (minor && !child))) {
      setAuthError("Подтвердите согласие с условиями использования и документами по персональным данным");
      return;
    }
    setSubmitting(true);
    setAuthError("");
    try {
      if (!isRegister) {
        const user = await apiLogin(nick, password);
        onSuccess?.(user);
        onClose();
        return;
      }

      await apiRegister({
        login: nick, password, email: email.trim(), age: years, document_version: version,
        personal: !under14 && consentAccepted,
        ...(minor && { guardian_email: guardian.trim(), child_mailbox: child,
                       representative: under14 ? consentAccepted : parent }),
        ...(!minor && username.trim() && {
          chess_profile: { platform: normalizePlatform(platform), username: username.trim() },
        }),
      });
      setPending({ email: email.trim(), minor });
      setPassword("");
    } catch (e) {
      // Ошибки валидации бэкенда переводим на русский (см. apiErrors.js).
      const status = e?.response?.status;
      const retryAfter = Number(
        e?.response?.headers?.["retry-after"] ??
          e?.response?.headers?.["Retry-After"],
      );
      if (status === 429 && Number.isFinite(retryAfter) && retryAfter > 0) {
        setCooldown(Math.ceil(retryAfter));
      }
      setAuthError(formatApiError(e?.response?.data?.detail));
    } finally {
      setSubmitting(false);
    }
  };

  const handleSwitchMode = () => {
    setPending(false);
    setPassword("");
    setMode(isRegister ? "login" : "register");
    setAuthError("");
    // Сервер проверяет лимиты для каждой операции.
    setCooldown(0);
  };

  const handleFetchProfile = async () => {
    const nick = username.trim();
    if (!nick) return;
    setProfileLoading(true);
    setProfileError("");
    setProfile(null);
    try {
      const data = await fetchPlayerProfile(nick, platform);
      if (data?.error) {
        setProfileError(data.error);
      } else {
        setProfile(data);
      }
    } catch (e) {
      setProfileError("Не удалось получить профиль. Проверьте ник.");
    } finally {
      setProfileLoading(false);
    }
  };

  if (pending) return (
    <div className="auth-overlay">
      <div className="auth-card auth-card--login" role="dialog" aria-modal="true" aria-label="Проверьте почту">
        <button className="auth-close" onClick={onClose} aria-label="Закрыть">✕</button>
        <div className="auth-side auth-side--form registration-sent">
          <h2>{pending.minor ? "Проверьте детскую почту" : "Проверьте почту"}</h2>
          <p>Письмо отправлено на <strong>{pending.email}</strong>. Откройте ссылку и подтвердите регистрацию в течение 24 часов.</p>
          <p>До подтверждения войти нельзя. Если письма нет, проверьте спам или повторите регистрацию через минуту.</p>
          <button type="button" className="auth-submit" onClick={handleSwitchMode}>Перейти ко входу</button>
        </div>
      </div>
    </div>
  );

  const ratings = profile?.perfs
    ? Object.entries(profile.perfs).filter(([, v]) => v && v.rating)
    : [];


  const submitLabel = submitting
    ? (isRegister ? "Отправляем письмо…" : "Входим…")
    : (isRegister ? "Зарегистрироваться" : "Войти");

  return (
    <div className="auth-overlay" onClick={onClose}>
      <div
        className={`auth-card ${isRegister ? "registration" : "auth-card--login"}`}
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-modal="true"
        aria-label={isRegister ? "Регистрация" : "Вход в аккаунт"}
      >
        <button className="auth-close" onClick={onClose} aria-label="Закрыть">
          ✕
        </button>

        {/* Левая панель - заголовок и импорт профиля. Нужна только при
            регистрации: у входа форма короткая и живёт одна по центру. */}
        {isRegister && (
          <div className="auth-side auth-side--brand">
            <h2 className="auth-title">Регистрация</h2>
            {minor ? <div className="registration-note">
              <p>Для регистрации до 18 лет нужны два разных адреса.</p>
              <p>Ссылка для активации придёт только на детскую почту. Представитель будет получать копии уведомлений без кодов и ссылок доступа.</p>
              <p>Копии перестанут приходить в расчётную дату 18-летия. Её определяют по возрасту на день регистрации.</p>
              <p>Привязать шахматный аккаунт можно в профиле после входа.</p>
            </div> : <>
            <p className="auth-subtitle">
              На вашу почту придёт ссылка для подтверждения регистрации.
              Если выберете шахматный профиль, он привяжется после активации.
            </p>

            <div className="auth-section">
              <div className="auth-section-head">
                <span className="auth-section-label">Шахматный аккаунт</span>
                <span className="auth-optional">необязательно</span>
              </div>

              <div className="auth-providers">
                <button
                  className={`auth-provider ${platform === "lichess" ? "active" : ""}`}
                  onClick={() => {
                    setPlatform("lichess");
                    setProfile(null);
                  }}
                >
                  <span className="auth-provider-glyph">♞</span>
                  Lichess
                </button>
                <button
                  className={`auth-provider ${platform === "chess.com" ? "active" : ""}`}
                  onClick={() => {
                    setPlatform("chess.com");
                    setProfile(null);
                  }}
                >
                  <span className="auth-provider-glyph">♕</span>
                  Chess.com
                </button>
              </div>

              <div className="auth-import-row">
                <input
                  type="text"
                  className="auth-input auth-import-input"
                  placeholder="Ваш ник на платформе" maxLength={64}
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && handleFetchProfile()}
                />
                <button
                  className="auth-import-btn"
                  onClick={handleFetchProfile}
                  disabled={profileLoading || !username.trim()}
                >
                  {profileLoading ? "Ищем…" : "Найти"}
                </button>
              </div>

              {profileError && <p className="auth-error">{profileError}</p>}

              {profile && (
                <div className="auth-profile-card">
                  <div className="auth-profile-top">
                    {profile.avatar ? (
                      <img className="auth-profile-img" src={profile.avatar} alt="" />
                    ) : (
                      <div className="auth-profile-img auth-profile-img--fallback">♟</div>
                    )}
                    <div className="auth-profile-meta">
                      <div className="auth-profile-name">
                        {profile.title && (
                          <span className="auth-profile-title">{profile.title}</span>
                        )}
                        {profile.username}
                      </div>
                      <div className="auth-profile-sub">
                        {profile.name ||
                          `${PLATFORM_LABELS[profile.platform] || profile.platform} · рейтинги`}
                      </div>
                    </div>
                  </div>
                  <div className="auth-perfs">
                    {ratings.map(([key, v]) => (
                      <div className="auth-perf" key={key}>
                        <span className="auth-perf-label">{PERF_LABELS[key] || key}</span>
                        <span className="auth-perf-value">{v.rating}</span>
                      </div>
                    ))}
                  </div>
                  <div className="auth-profile-stats">
                    Партий: <b>{profile.counts?.all ?? 0}</b>
                    <span className="auth-stat-sep" />
                    Побед: <b>{profile.counts?.wins ?? 0}</b>
                  </div>
                </div>
              )}
            </div>
            </>}
          </div>
        )}

        {/* Форма входа / регистрации. При входе - единственный блок
            карточки, поэтому она стоит по центру страницы. */}
        <div className="auth-side auth-side--form">
          <div className="auth-fields">
            <label className="auth-label">
              <span className="auth-label-text">{isRegister ? "Логин" : "Логин или e-mail"}</span>
              <div className="auth-input-wrapper">
                <input
                  type="text"
                  className="auth-input"
                  placeholder="Введите логин"
                  value={login}
                  onChange={(e) => setLogin(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && handleSubmit()}
                />
              </div>
            </label>

            {isRegister && <>
              <label className="auth-label">
                <span className="auth-label-text">Количество полных лет</span>
                <div className="auth-input-wrapper">
                  <input className="auth-input" type="text" inputMode="numeric" maxLength={3}
                  placeholder="Например, 15" value={age} required onChange={e => changeAge(e.target.value)} />
                </div>
              </label>
              <label className="auth-label">
                <span className="auth-label-text">{minor ? "Детская почта" : "Электронная почта"}</span>
                <div className="auth-input-wrapper">
                  <input className="auth-input" type="email" autoComplete="email" maxLength={255} required
                  placeholder="Ваш адрес" value={email} onChange={e => setEmail(e.target.value)} />
                </div>
              </label>
              {minor && <label className="auth-label">
                <span className="auth-label-text">Почта законного представителя</span>
                <div className="auth-input-wrapper">
                  <input className="auth-input" type="email" autoComplete="off" maxLength={255} required
                  placeholder="Отдельный адрес" value={guardian} onChange={e => setGuardian(e.target.value)} />
                </div>
              </label>}
            </>}
            <label className="auth-label">
              <span className="auth-label-text">Пароль</span>
              <div className="auth-input-wrapper">
                <input
                  type={showPassword ? "text" : "password"}
                  className="auth-input"
                  placeholder={isRegister ? "Минимум 8 символов" : "Введите пароль"}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && handleSubmit()}
                />
                <button
                  className="auth-eye"
                  onClick={() => setShowPassword((v) => !v)}
                  type="button"
                  aria-label={showPassword ? "Скрыть пароль" : "Показать пароль"}
                >
                  {showPassword ? (
                    <svg
                      width="18"
                      height="18"
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="2"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      aria-hidden="true"
                    >
                      <path d="M17.94 17.94A10.07 10.07 0 0 1 12 20c-7 0-11-8-11-8a18.45 18.45 0 0 1 5.06-5.94" />
                      <path d="M9.9 4.24A9.12 9.12 0 0 1 12 4c7 0 11 8 11 8a18.5 18.5 0 0 1-2.16 3.19" />
                      <path d="M14.12 14.12a3 3 0 1 1-4.24-4.24" />
                      <line x1="1" y1="1" x2="23" y2="23" />
                    </svg>
                  ) : (
                    <svg
                      width="18"
                      height="18"
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="2"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      aria-hidden="true"
                    >
                      <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z" />
                      <circle cx="12" cy="12" r="3" />
                    </svg>
                  )}
                </button>
              </div>
            </label>

            {authError && <p className="auth-error">{authError}</p>}
          </div>

          {isRegister && (
            <div className="auth-consent registration-consent">
              <div>
                <a href={LEGAL_DOCS.terms.href} target="_blank" rel="noopener noreferrer">Условия</a>
                {" · "}<a href={LEGAL_DOCS.privacy.href} target="_blank" rel="noopener noreferrer">Политика</a>
                {" · "}<a href={LEGAL_DOCS.consent.href} target="_blank" rel="noopener noreferrer">Согласие</a>
              </div>
              {minor && <label>
                <input type="checkbox" checked={child} onChange={e => setChild(e.target.checked)} />
                <span>Подтверждаю, что указан детский почтовый ящик. Подойдут Яндекс Kids, Mail.ru, Google и другие сервисы.</span>
              </label>}
              <label>
                <input type="checkbox" id="auth-consent" disabled={years === null || !version}
                  checked={consentAccepted} onChange={e => setConsentAccepted(e.target.checked)} />
                <span>{under14 ? "Как законный представитель принимаю условия и даю согласие на обработку данных ребёнка."
                  : "Принимаю условия и лично даю согласие на обработку моих персональных данных."}</span>
              </label>
              {minor && !under14 && <label>
                <input type="checkbox" checked={parent} disabled={!version} onChange={e => setParent(e.target.checked)} />
                <span>Как законный представитель также даю согласие на обработку данных ребёнка (необязательно).</span>
              </label>}
            </div>
          )}

          <button
            className="auth-submit"
            onClick={handleSubmit}
            disabled={
              submitting || cooldown > 0 || (isRegister && (!consentAccepted || !version || (minor && !child)))
            }
          >
            {cooldown > 0 ? `Подождите ${cooldown} с` : submitLabel}
          </button>

          {!isRegister && <p className="auth-footer auth-restore">
            <a href="/privacy?action=reset-password">Забыли пароль?</a><br />
            Удалили аккаунт?{" "}
            <a href="/privacy?action=restore-account">Восстановить аккаунт</a>
          </p>}
          <p className="auth-footer">
            {isRegister ? (
              <>
                Уже есть аккаунт?{" "}
                <a
                  href="#"
                  onClick={(e) => {
                    e.preventDefault();
                    handleSwitchMode();
                  }}
                >
                  Войти
                </a>
              </>
            ) : (
              <>
                Нет аккаунта?{" "}
                <a
                  href="#"
                  onClick={(e) => {
                    e.preventDefault();
                    handleSwitchMode();
                  }}
                >
                  Зарегистрироваться
                </a>
              </>
            )}
          </p>
        </div>
      </div>
    </div>
  );
}
