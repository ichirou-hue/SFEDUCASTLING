import { useEffect, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { clearAuth, fetchCurrentUser, getAccessToken, privacyRequest } from "../api.js";
import { LEGAL_DOCS } from "../legalDocs.js";
import "./AccountPrivacy.css";

const actions = {
  "reset-password": {
    status: "password_changed",
    title: "Восстановить пароль",
    text: "Укажите почту действующего аккаунта ученика. Код для смены пароля придёт только на этот адрес.",
    button: "Сохранить новый пароль",
  },
  "delete-account": {
    status: "scheduled",
    title: "Удалить аккаунт",
    text: "Доступ закроется сразу после подтверждения. У вас будет 30 календарных дней, чтобы восстановить аккаунт, GigaCoin и оформление. Затем данные будут удалены.",
    button: "Закрыть доступ и начать отсчёт 30 дней",
  },
  "restore-account": {
    status: "restored",
    title: "Восстановить аккаунт",
    text: "Отменить удаление можно в течение 30 календарных дней. Введите адрес, привязанный к аккаунту. После восстановления войдите с прежним паролем.",
    button: "Восстановить аккаунт",
  },
  "withdraw-consent": {
    status: "erased",
    title: "Отозвать согласие",
    text: "Аккаунт, персональные данные, баланс и оформление будут удалены сразу после подтверждения. Восстановить их нельзя.",
    button: "Отозвать согласие и удалить данные навсегда",
  },
  "link-email": {
    status: "linked",
    title: "Привязать почту",
    text: "Введите новый адрес и текущий пароль. На этот адрес придёт код подтверждения. Изменить почту после привязки здесь нельзя.",
    button: "Подтвердить привязку",
  },
};

export default function AccountPrivacy({ user, onUserChange, onDismiss, profileAction }) {
  const [params] = useSearchParams();
  const inProfile = Boolean(profileAction);
  // Из ссылки разрешено открывать только восстановление, без отправки запроса.
  const restoreOnly = !inProfile && params.get("action") === "restore-account";
  const reset = !inProfile && params.get("action") === "reset-password";
  const fixedAction = profileAction || (restoreOnly ? "restore-account" : reset ? "reset-password" : null);
  const dialog = useRef(null);
  useEffect(() => {
    const node = dialog.current;
    if (!node) return;
    node.showModal();
    return () => node.close();
  }, []);
  const needsEmail = Boolean(user && !user.email);
  const [action, setAction] = useState(fixedAction || (needsEmail ? "link-email" : ""));
  const [email, setEmail] = useState(restoreOnly || reset ? "" : user?.email || "");
  const [password, setPassword] = useState("");
  const [code, setCode] = useState("");
  const [sent, setSent] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const focus = useRef(null);
  useEffect(() => {
    if (sent || result) {
      focus.current?.focus({preventScroll: true});
      focus.current?.scrollIntoView({block: "center"});
    }
  }, [sent, result]);
  const link = action === "link-email";
  const irreversible = action === "withdraw-consent";
  const item = actions[action];
  const options = Object.entries(actions).filter(([key]) => key !== "reset-password" && (key !== "link-email" || needsEmail));
  const title = profileAction === "delete-account" ? "Удалить мои данные"
    : fixedAction ? item.title : "Аккаунт и данные";
  function choose(next) {
    setAction(next);
    setCode("");
    setSent(false);
    setPassword("");
    setError("");
  }
  async function submit(event) {
    event.preventDefault();
    if (!item || busy || (inProfile && (link ? !needsEmail : !user?.email))) return;
    setError("");
    setBusy(true);
    try {
      const data = await privacyRequest(action, {
        email: email.trim(), ...(sent && {code: code.trim()}), ...(link && {password}),
        ...(reset && sent && {new_password: password}),
      });
      if (data.status === "confirmation_required") {
        setSent(true);
        return;
      }
      if (!sent || data.status !== item.status) {
        setError("Сервер не подтвердил выполнение запроса. Проверьте состояние аккаунта.");
        return;
      }
      setResult(data);
      setCode("");
      setPassword("");
      if (data.status === "linked") {
        const fresh = await fetchCurrentUser().catch(() => null);
        if (getAccessToken()) onUserChange(fresh || {...user, email: email.trim()});
      } else if (user?.email === email.trim() && data.status !== "restored") {
        clearAuth();
        onUserChange(null);
      }
    } catch (e) {
      const detail = e.response?.data?.detail;
      setError(e.response?.status === 503 && !sent
        ? "Не удалось отправить код. Требование не принято, данные не изменены. Попробуйте позже или обратитесь к оператору."
        : e.response?.status === 429 ? "Слишком много попыток. Попробуйте позже." :
        typeof detail === "string" ? detail :
        e.response?.status === 422 ? "Проверьте адрес и код из письма." : "Не удалось выполнить запрос. Повторите попытку.");
    } finally {
      setBusy(false);
    }
  }

  const content = <section>
      {!inProfile && <Link to={user ? "/profile" : "/"}>← {user ? "Профиль" : "На главную"}</Link>}
      <h1 id="privacy-title">{title}</h1>
      {result ? <div role="status" tabIndex={-1} ref={focus}>
        {result.status === "scheduled" && <>
          <h2>Доступ закрыт</h2>
          <p>Аккаунт можно восстановить до <strong>{new Date(result.delete_at).toLocaleString("ru-RU")}</strong> по местному времени. Затем данные будут удалены.</p>
          <a href="/privacy?action=restore-account">Перейти к восстановлению</a>
        </>}
        {result.status === "erased" && <p>Согласие отозвано. Данные аккаунта удалены без возможности восстановления.</p>}
        {result.status === "restored" && <p>Аккаунт восстановлен. Войдите заново, чтобы продолжить.</p>}
        {result.status === "password_changed" && <p>Пароль изменён. Войдите заново с новым паролем.</p>}
        {result.status === "linked" && <><p>Адрес подтверждён.</p>{!inProfile && <a href="/privacy">Продолжить</a>}</>}
      </div> : <form onSubmit={submit}>
        <fieldset disabled={busy}>
          <legend>{sent ? "Подтвердите действие" : fixedAction ? item.text : "Выберите действие"}</legend>
          {action !== "restore-account" && !reset && !link && <div className="privacy-deadline">
            Срок обработки требования — <strong>не более 10 рабочих дней</strong> с момента подтверждения.
          </div>}
          {fixedAction && sent && <p>{item.text}</p>}
          {!fixedAction && options.map(([key, option]) => (!sent || key === action) &&
            <label key={key} className="privacy-choice">
              <input type="radio" name="privacy-action" disabled={sent} checked={key === action} onChange={() => choose(key)} />
              <span><strong>{option.title}</strong><small>{option.text}</small></span>
            </label>)}
          {item && <>
            <label className="privacy-field">{link ? "Электронная почта" : "Почта аккаунта"}
              <input type="email" autoComplete="email" required maxLength={255} readOnly={sent || (inProfile && !link)}
                     value={email} onChange={e => setEmail(e.target.value)} />
            </label>
            {link && <label className="privacy-field">Текущий пароль
              <input type="password" autoComplete="current-password" required
                     value={password} onChange={e => setPassword(e.target.value)} />
            </label>}
            {sent && <>
              <p role="status">Если адрес подходит для этого действия, вы получите письмо. Код действует 15 минут. Повторно запросить его можно через минуту.</p>
              <label className="privacy-field">Код из письма
                <input ref={focus} autoComplete="one-time-code" autoCapitalize="off" spellCheck={false} required
                       value={code} onChange={e => setCode(e.target.value)} />
              </label>
              {reset && <label className="privacy-field">Новый пароль
                <input type="password" autoComplete="new-password" minLength={8} maxLength={72} required
                       value={password} onChange={e => setPassword(e.target.value)} />
                <small>От 8 до 72 символов, включая латинскую букву и цифру. Без пробелов.</small>
              </label>}
              <button type="button" className="privacy-reset" onClick={() => choose(action)}>
                {fixedAction ? "Запросить код ещё раз" : "Изменить действие, адрес или запросить код ещё раз"}
              </button>
              {irreversible && <p className="privacy-danger">Это действие необратимо. Периода восстановления не будет.</p>}
            </>}
            {error && <p role="alert" className="privacy-danger">{error}</p>}
          </>}
          <div className="privacy-buttons">
            {inProfile && <button type="button" className="privacy-cancel" onClick={onDismiss}>Отмена</button>}
            {item && <button type="submit" className={sent && irreversible ? "privacy-final" : ""}>
              {busy ? "Подождите…" : sent ? item.button : "Получить код на почту"}
            </button>}
          </div>
        </fieldset>
      </form>}
      {inProfile && result && <button className="privacy-done" type="button" onClick={onDismiss}>{link ? "Готово" : "На главную"}</button>}
      <aside><a href={LEGAL_DOCS.privacy.href} target="_blank" rel="noopener noreferrer">Политика конфиденциальности</a>
        <a href={LEGAL_DOCS.terms.href} target="_blank" rel="noopener noreferrer">Условия использования</a></aside>
    </section>;

  if (!inProfile) return <main className="account-privacy">{content}</main>;
  return <dialog className="account-privacy privacy-dialog" ref={dialog} aria-labelledby="privacy-title"
                 onCancel={event => {
                   event.preventDefault();
                   if (!busy) onDismiss();
                 }}>
    {content}
  </dialog>;
}
