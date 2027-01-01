import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { confirmRegistration, consentLog, notifyIncident } from "../api.js";
import "./AccountPrivacy.css";
import "./Registration.css";

export function ConfirmRegistration({ onLogin }) {
  // Фрагмент не попадает в URL HTTP-запроса или журнал доступа сервера.
  const [token] = useState(() => window.location.hash.slice(1));
  const [phase, setPhase] = useState("ready");
  const [linkFailed, setLinkFailed] = useState(false);
  const [error, setError] = useState("");
  useEffect(() => {
    window.history.replaceState(window.history.state, "", window.location.pathname);
  }, []);

  async function activate() {
    if (phase !== "ready") return;
    setPhase("sending");
    setError("");
    try {
      const result = await confirmRegistration(token);
      setLinkFailed(result.profile_linked === false);
      setPhase("done");
    } catch (e) {
      setPhase("ready");
      const message = e.response?.data?.detail;
      setError(typeof message === "string" ? message : "Не удалось подтвердить регистрацию. Попробуйте позже.");
    }
  }

  return <main className="account-privacy">
    <section className="account-activation">
      <Link to="/">← На главную</Link>
      <h1>Подтверждение регистрации</h1>
      {phase === "done" ? <p role="status">Почта подтверждена. Теперь можно войти в GigaChess.</p>
        : /^[\w-]{43}$/.test(token) ? <>
          <p>Подтвердите адрес, только если вы сами создавали аккаунт в GigaChess.</p>
          <button type="button" disabled={phase === "sending"} onClick={activate}>
            {phase === "sending" ? "Проверяем…" : "Подтвердить регистрацию"}
          </button>
        </> : <p>Откройте полную ссылку из письма или войдите, если уже подтвердили почту.</p>}
      {linkFailed && <p>Шахматный профиль не удалось привязать. Повторите привязку в профиле после входа.</p>}
      {error && <p className="privacy-danger" role="alert">{error}</p>}
      <button type="button" className={phase === "done" ? "" : "privacy-reset"} onClick={onLogin}>Войти</button>
    </section>
  </main>;
}

const actor = { personal: "Лично", representative: "Законный представитель", both: "Лично и представитель" };

export function AdminConsents() {
  const [rows, setRows] = useState([]);
  const [next, setNext] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [target, setTarget] = useState(null);
  const [details, setDetails] = useState("");
  const [receipt, setReceipt] = useState("");

  async function load(cursor) {
    setError("");
    setBusy(true);
    try {
      const data = await consentLog(cursor);
      setRows(prev => cursor ? [...prev, ...data.items] : data.items);
      setNext(data.next);
    } catch { setError("Не удалось загрузить журнал."); }
    finally { setBusy(false); }
  }
  useEffect(() => { load(); }, []);

  async function send(event) {
    event.preventDefault();
    if (busy || !window.confirm("Отправить уведомление об инциденте пользователю №" + target + " и, если требуется, представителю?")) return;
    setBusy(true);
    setError("");
    try {
      const summary = await notifyIncident(target, details.trim());
      setReceipt("Уведомление для пользователя №" + target + ". Передано в SMTP писем — " + summary.sent + " из " + summary.expected + ".");
      setTarget(null);
      setDetails("");
    } catch { setError("Не удалось отправить уведомление. Проверьте почту и настройки SMTP."); }
    finally { setBusy(false); }
  }

  return <section className="admin-table-panel consent-log">
    <h2>Журнал согласий</h2>
    <p>Отметки при регистрации и версия согласия на обработку персональных данных (SHA-256 файла).</p>
    {error && <p role="alert">{error}</p>}
    {receipt && <p role="status">{receipt}</p>}
    {target && <form onSubmit={send}>
      <label>Уведомление об инциденте для пользователя №{target}
        <textarea autoFocus required minLength={10} maxLength={3000} rows={4} value={details}
          placeholder="Что произошло, какие данные затронуты и как защитить аккаунт"
          onChange={e => setDetails(e.target.value)} />
      </label>
      <button className="admin-btn" disabled={busy || details.trim().length < 10}>Отправить</button>
      <button className="admin-btn" type="button" disabled={busy} onClick={() => setTarget(null)}>Отмена</button>
    </form>}
    {!busy && !error && !rows.length && <p>Согласий пока нет.</p>}
    {rows.map(row => <article key={row.id}>
      <div>
        <strong>Пользователь №{row.user_id} · {actor[row.actor]}</strong>
        <p>{new Date(row.accepted_at).toLocaleString("ru-RU")} · Согласие принято
          {row.child_mailbox ? " · Отметка о детской почте" : ""}</p>
        <code>{row.document_version}</code>
      </div>
      <button type="button" className="admin-btn" disabled={busy || !!target}
        onClick={() => { setDetails(""); setReceipt(""); setTarget(row.user_id); }}>
        Сообщить об инциденте
      </button>
    </article>)}
    {next && <button className="admin-btn" disabled={busy} onClick={() => load(next)}>Показать ещё</button>}
  </section>;
}
