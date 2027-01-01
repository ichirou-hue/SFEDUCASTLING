import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { clearAuth, privacyRequest } from "../api.js";
import { LEGAL_DOCS } from "../legalDocs.js";
import "./AccountPrivacy.css";

const actions = {
  "delete-account": {
    title: "Удалить аккаунт",
    text: "Доступ закроется сразу после подтверждения. У вас будет 30 календарных дней, чтобы восстановить аккаунт, GigaCoin и оформление. Затем данные будут удалены.",
    button: "Закрыть доступ и начать отсчёт 30 дней",
  },
  "restore-account": {
    title: "Восстановить аккаунт",
    text: "До окончания 30 дней можно отменить удаление. Затем войдите заново с прежним паролем.",
    button: "Восстановить аккаунт",
  },
  "withdraw-consent": {
    title: "Отозвать согласие",
    text: "Аккаунт, персональные данные, баланс и оформление будут удалены сразу после подтверждения. Восстановить их нельзя.",
    button: "Отозвать согласие и удалить данные навсегда",
  },
  "link-email": {
    title: "Привязать почту",
    text: "При регистрации почта не была указана. Для первой привязки подтвердите пароль и адрес. Заменить существующий адрес здесь нельзя.",
    button: "Подтвердить привязку",
  },
};

export default function AccountPrivacy({ user, onUserChange, onDismiss }) {
  const inProfile = Boolean(onDismiss);
  const dialog = useRef(null);
  useEffect(() => {
    const node = dialog.current;
    if (!node) return;
    node.showModal();
    return () => node.close();
  }, []);
  const needsEmail = Boolean(user && !user.email);
  const [action, setAction] = useState(needsEmail && !inProfile ? "link-email" : "");
  const [email, setEmail] = useState(user?.email || "");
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
  const options = Object.entries(actions).filter(([key]) =>
    inProfile ? key === "delete-account" || key === "withdraw-consent" : key !== "link-email" || needsEmail
  );
  function choose(next) {
    setAction(next);
    setCode("");
    setSent(false);
    setPassword("");
    setError("");
  }
  async function submit(event) {
    event.preventDefault();
    if (!item || busy || (inProfile && !user?.email)) return;
    setError("");
    setBusy(true);
    try {
      const data = await privacyRequest(action, {
        email: email.trim(), ...(sent && {code: code.trim()}), ...(link && {password}),
      });
      if (data.status === "confirmation_required") {
        setSent(true);
        return;
      }
      if (!sent || !["linked", "erased", "scheduled", "restored"].includes(data.status)) {
        setError("Сервер не подтвердил выполнение запроса. Проверьте состояние аккаунта.");
        return;
      }
      setResult(data);
      setCode("");
      setPassword("");
      if (data.status === "linked") {
        onUserChange({...user, email: email.trim()});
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
      <h1 id="privacy-title">{inProfile ? "Удалить мои данные" : "Аккаунт и данные"}</h1>
      {result ? <div role="status" tabIndex={-1} ref={focus}>
        {result.status === "scheduled" && <>
          <h2>Доступ закрыт</h2>
          <p>Аккаунт можно восстановить до <strong>{new Date(result.delete_at).toLocaleString("ru-RU")}</strong> по местному времени. Затем данные будут удалены.</p>
          <a href="/privacy">Перейти к восстановлению</a>
        </>}
        {result.status === "erased" && <p>Согласие отозвано. Данные аккаунта удалены без возможности восстановления.</p>}
        {result.status === "restored" && <p>Аккаунт восстановлен. Войдите заново, чтобы продолжить.</p>}
        {result.status === "linked" && <><p>Адрес подтверждён.</p><a href="/privacy">Продолжить</a></>}
      </div> : <form onSubmit={submit}>
        <fieldset disabled={busy}>
          <legend>{sent ? "Подтвердите действие" : "Выберите действие"}</legend>
          <div className="privacy-deadline">
            Срок обработки требования — <strong>не более 10 рабочих дней</strong> с момента подтверждения.
          </div>
          {options.map(([key, option]) => (!sent || key === action) &&
            <label key={key} className="privacy-choice">
              <input type="radio" name="privacy-action" disabled={sent || (inProfile && needsEmail)} checked={key === action} onChange={() => choose(key)} />
              <span><strong>{option.title}</strong><small>{option.text}</small></span>
            </label>)}
          {inProfile && needsEmail && <div className="privacy-missing">
            <p>В профиле нет электронной почты. Для подтверждения запроса сначала привяжите адрес.</p>
            <Link to="/privacy">Привязать почту</Link>
          </div>}
          {item && <>
            <label className="privacy-field">{link ? "Электронная почта" : "Почта, указанная при регистрации"}
              <input type="email" autoComplete="email" required maxLength={255} readOnly={sent || inProfile}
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
              <button type="button" className="privacy-reset" onClick={() => choose(action)}>
                {inProfile ? "Вернуться к выбору действия" : "Изменить действие, адрес или запросить код ещё раз"}
              </button>
              {irreversible && <p className="privacy-danger">Это действие необратимо. Периода восстановления не будет.</p>}
            </>}
            {error && <p role="alert" className="privacy-danger">{error}</p>}
          </>}
          <div className="privacy-buttons">
            {inProfile && <button type="button" className="privacy-cancel" onClick={onDismiss}>Отмена</button>}
            {(inProfile ? !needsEmail : item) && <button type="submit" disabled={!item} className={sent && irreversible ? "privacy-final" : ""}>
              {busy ? "Подождите…" : sent ? item.button : "Получить код на почту"}
            </button>}
          </div>
        </fieldset>
      </form>}
      {inProfile && result && <button className="privacy-done" type="button" onClick={onDismiss}>На главную</button>}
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
