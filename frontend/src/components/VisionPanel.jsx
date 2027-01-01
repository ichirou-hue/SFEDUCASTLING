import { useEffect, useState } from "react";
import { getStoredUser, visionApi } from "../api.js";
import { adminErrorMessage } from "../adminFormat.js";

const labels = {
  restoring: "Проверяем статус…",
  queued: "В очереди",
  running: "Распознаём доску…",
  retrying: "Повторяем после ошибки",
  succeeded: "Доска распознана",
  failed: "Не удалось распознать доску",
  cancelled: "Задание отменено",
};

export default function VisionPanel() {
  const key = "vision_job_" + getStoredUser()?.id;
  const [job, setJob] = useState(() => {
    const id = sessionStorage.getItem(key);
    return /^[a-f0-9]{32}$/.test(id) ? { job_id: id, status: "restoring" } : null;
  });
  const [file, setFile] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const active = ["restoring", "queued", "running", "retrying"].includes(job?.status);
  const failed = job?.status === "failed";

  useEffect(() => {
    if (!active || busy) return;
    const controller = new AbortController();
    let timer;
    async function poll() {
      try {
        const data = await visionApi.status(job.job_id, controller.signal);
        if (controller.signal.aborted) return;
        setError("");
        setJob(data);
      } catch (err) {
        if (controller.signal.aborted) return;
        if ([401, 403, 404].includes(err.response?.status)) {
          sessionStorage.removeItem(key);
          setJob(null);
          setError(adminErrorMessage(err));
          return;
        }
        setError("Нет связи с сервером. Повторим проверку через 5 секунд.");
        timer = setTimeout(poll, 5000);
      }
    }
    timer = setTimeout(poll, job.status === "restoring" ? 0 : 2000);
    return () => { controller.abort(); clearTimeout(timer); };
  }, [job, key, busy, active]);

  async function send(action) {
    setBusy(true);
    setError("");
    try {
      const data = await action();
      setJob(data);
      sessionStorage.setItem(key, data.job_id);
      setFile(null);
    } catch (err) {
      setError(adminErrorMessage(err));
      if (err.response?.status === 404) {
        sessionStorage.removeItem(key);
        setJob(null);
      } else if (err.response?.status === 409 && job) {
        setJob({ ...job, status: "restoring" });
      }
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="adm-panel ai-vision" aria-labelledby="vision-title">
      <div className="adm-panel__head">
        <h2 id="vision-title">Распознавание доски</h2>
        <span className="adm-meta">PNG, JPEG, BMP или WebP · до 10 МиБ</span>
      </div>
      <p className="ai-vision-hint">
        Загрузите снимок с доской целиком, без наклона. Мы найдём поле 8×8 и обрежем всё вокруг.
        Максимальное разрешение снимка — 25 Мп.
      </p>
      {job && (
        <div className="ai-vision-result" role="status">
          <strong>{labels[job.status]}</strong>
          {job.attempts > 0 && <span>Попытка {job.attempts} из {job.max_attempts}</span>}
          {job.status === "retrying" && <span>Следующая попытка через {job.retry_in} с</span>}
          {failed && <span>{job.error}</span>}
          {job.fen && <label>Расстановка фигур в FEN
            <input readOnly value={job.fen} onFocus={e => e.target.select()} />
          </label>}
        </div>
      )}
      {error && <div role="alert" className="admin-warning">{error}</div>}
      <div className="ai-vision-actions">
        {active || failed ? (
          <>
            {failed && <button className="admin-btn admin-btn--primary" disabled={busy}
              onClick={() => send(() => visionApi.retry(job.job_id))}>Повторить</button>}
            <button className="admin-btn" disabled={busy}
              onClick={() => send(() => visionApi.cancel(job.job_id))}>
              {failed ? "Удалить исходник" : "Отменить распознавание"}
            </button>
          </>
        ) : (
          <>
            <input type="file" aria-label="Изображение доски" accept=".png,.jpg,.jpeg,.bmp,.webp"
              disabled={busy} onChange={e => {
                const selected = e.target.files[0];
                const large = selected?.size > 10 * 1024 * 1024;
                setError(large ? "Размер файла превышает 10 МиБ." : "");
                setFile(large ? null : selected);
                setJob(null);
                sessionStorage.removeItem(key);
              }} />
            <button className="admin-btn admin-btn--primary" disabled={!file || busy}
              onClick={() => send(() => visionApi.start(file))}>{busy ? "Загрузка…" : "Распознать"}</button>
          </>
        )}
      </div>
    </section>
  );
}
