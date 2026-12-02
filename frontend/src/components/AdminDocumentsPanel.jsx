import { useCallback, useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import {
  listAdminInternalDocuments,
  uploadAdminInternalDocument,
  downloadAdminInternalDocument,
  deleteAdminInternalDocument,
} from "../api.js";
import "./AdminDocumentsPanel.css";

const MAX_FILE_BYTES = 20 * 1024 * 1024;

function fileSize(bytes) {
  if (!Number.isFinite(Number(bytes))) return "—";
  if (bytes < 1024) return `${bytes} Б`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} КБ`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} МБ`;
}

function formatDate(value) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "—" : date.toLocaleString("ru-RU");
}

function readableError(error) {
  if (error?.response?.status === 403) return "Недостаточно прав для работы с документами.";
  if (error?.response?.status === 401) return "Сессия истекла. Войдите снова.";
  const detail = error?.response?.data?.detail;
  return typeof detail === "string" ? detail : (error?.message || "Не удалось выполнить операцию.");
}

function DocumentIcon({ size = 22 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M7 3.5h7l4 4V20a1 1 0 0 1-1 1H7a2 2 0 0 1-2-2V5.5a2 2 0 0 1 2-2Z" />
      <path d="M14 3.5V8h4M8.5 12h7M8.5 15.5h7" />
    </svg>
  );
}

export default function AdminDocumentsPanel() {
  const [documents, setDocuments] = useState([]);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [busyId, setBusyId] = useState(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [pendingDelete, setPendingDelete] = useState(null);
  const [deleteError, setDeleteError] = useState("");
  const fileInput = useRef(null);
  const dialogRef = useRef(null);
  const cancelRef = useRef(null);
  const deletingRef = useRef(false);
  deletingRef.current = pendingDelete != null && busyId === pendingDelete.id;

  const loadDocuments = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const result = await listAdminInternalDocuments();
      setDocuments(result.documents || []);
    } catch (err) {
      setError(readableError(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { loadDocuments(); }, [loadDocuments]);

  // Модальное окно: фокус, Escape, Tab и блокировка прокрутки подложки.
  useEffect(() => {
    if (!pendingDelete) return undefined;
    const previouslyFocused = document.activeElement;
    const oldOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    cancelRef.current?.focus();

    const onKeyDown = (event) => {
      if (event.key === "Escape") {
        if (deletingRef.current) return;
        event.preventDefault();
        setPendingDelete(null);
        setDeleteError("");
      }
      if (event.key !== "Tab") return;
      const focusable = [...(dialogRef.current?.querySelectorAll('button:not([disabled])') || [])];
      if (focusable.length === 0) {
        event.preventDefault();
        dialogRef.current?.focus();
        return;
      }
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && (document.activeElement === first || document.activeElement === dialogRef.current)) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    };
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("keydown", onKeyDown);
      document.body.style.overflow = oldOverflow;
      window.requestAnimationFrame(() => {
        if (previouslyFocused?.isConnected && typeof previouslyFocused.focus === "function") {
          previouslyFocused.focus();
        } else {
          fileInput.current?.focus();
        }
      });
    };
  }, [pendingDelete]);

  const upload = async (event) => {
    event.preventDefault();
    if (!selectedFile || busy || busyId !== null) return;
    if (selectedFile.size > MAX_FILE_BYTES) {
      setError("Файл превышает лимит 20 МБ.");
      return;
    }
    setBusy(true);
    setNotice("");
    setError("");
    try {
      await uploadAdminInternalDocument(selectedFile);
      setSelectedFile(null);
      if (fileInput.current) fileInput.current.value = "";
      setNotice("Документ успешно загружен.");
      await loadDocuments();
    } catch (err) {
      setError(readableError(err));
    } finally {
      setBusy(false);
    }
  };

  const download = async (doc) => {
    if (busy || busyId !== null) return;
    setBusyId(doc.id);
    setError("");
    try {
      const blob = await downloadAdminInternalDocument(doc.id);
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = doc.filename;
      document.body.append(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (err) {
      setError(readableError(err));
    } finally {
      setBusyId(null);
    }
  };

  const askDelete = (doc) => {
    if (busy || busyId !== null) return;
    setDeleteError("");
    setPendingDelete(doc);
  };

  const closeDelete = () => {
    if (deletingRef.current) return;
    setPendingDelete(null);
    setDeleteError("");
  };

  const confirmDelete = async () => {
    if (!pendingDelete || busy || busyId !== null) return;
    const doc = pendingDelete;
    setBusyId(doc.id);
    setDeleteError("");
    setError("");
    setNotice("");
    try {
      await deleteAdminInternalDocument(doc.id);
      setDocuments((current) => current.filter((entry) => entry.id !== doc.id));
      setPendingDelete(null);
      setNotice("Документ удалён.");
    } catch (err) {
      setDeleteError(readableError(err));
    } finally {
      setBusyId(null);
    }
  };

  return (
    <section className="admin-documents" aria-label="Внутренние документы">
      <div className="admin-documents__head">
        <div>
          <div className="admin-kicker">Только для администраторов</div>
          <h1>Внутренние документы</h1>
          <p>Закрытая библиотека файлов GigaChess. Доступ предоставляется только администраторам сайта.</p>
        </div>
        <button type="button" className="admin-documents__button admin-documents__button--outline" onClick={loadDocuments} disabled={loading || busy || busyId !== null}>
          <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M20 7v5h-5M4 17v-5h5" /><path d="M5.7 9a7 7 0 0 1 12.2-2L20 12M4 12l2.1 5a7 7 0 0 0 12.2-2" /></svg>
          Обновить список
        </button>
      </div>

      {error && <div className="admin-warning" role="alert">{error}</div>}
      {notice && <div className="admin-notice admin-notice--success" role="status">{notice}</div>}

      <form className="admin-documents__upload" onSubmit={upload}>
        <div className="admin-documents__upload-heading">
          <div className="admin-documents__upload-icon"><DocumentIcon size={27} /></div>
          <div>
            <h2>Загрузить документ</h2>
            <p>Добавьте файл в закрытую библиотеку.</p>
          </div>
        </div>
        <div className="admin-documents__file-row">
          <input
            id="admin-document-file"
            className="admin-documents__file-input"
            ref={fileInput}
            type="file"
            accept=".pdf,.docx,.xlsx,.pptx,.txt"
            disabled={busy || busyId !== null}
            aria-describedby="admin-document-formats admin-document-selected"
            onChange={(e) => { setSelectedFile(e.target.files?.[0] || null); setError(""); }}
          />
          <label className="admin-documents__pick" htmlFor="admin-document-file">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M12 16V4m0 0-4 4m4-4 4 4M4 17v2a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-2" /></svg>
            Выбрать файл
          </label>
          <div id="admin-document-selected" className="admin-documents__selected" aria-live="polite">
            {selectedFile ? (
              <>
                <strong title={selectedFile.name}>{selectedFile.name}</strong>
                <span>{fileSize(selectedFile.size)}</span>
              </>
            ) : (
              <span>Файл пока не выбран</span>
            )}
          </div>
        </div>
        <div className="admin-documents__upload-bottom">
          <small id="admin-document-formats">PDF, DOCX, XLSX, PPTX, TXT (UTF-8) · до 20 МБ</small>
          <button type="submit" className="admin-documents__button admin-documents__button--primary" disabled={!selectedFile || busy || busyId !== null || selectedFile.size > MAX_FILE_BYTES}>
            {busy ? "Загружаем…" : "Загрузить документ"}
          </button>
        </div>
        {selectedFile && selectedFile.size > MAX_FILE_BYTES && <p className="admin-documents__file-error" role="alert">Файл превышает лимит 20 МБ. Выберите другой.</p>}
      </form>

      <div className="admin-documents__list-heading">
        <div>
          <h2>Библиотека документов</h2>
          <p>Хранящиеся файлы доступны только администраторам.</p>
        </div>
        {!loading && <span className="admin-documents__count">{documents.length} {documents.length === 1 ? "файл" : (documents.length % 10 >= 2 && documents.length % 10 <= 4 && (documents.length % 100 < 12 || documents.length % 100 > 14) ? "файла" : "файлов")}</span>}
      </div>

      {loading ? (
        <div className="admin-documents__empty">Загружаем документы…</div>
      ) : documents.length === 0 ? (
        <div className="admin-documents__empty">
          <div className="admin-documents__empty-icon"><DocumentIcon size={28} /></div>
          <strong>Документов пока нет</strong>
          <p>Загрузите первый файл с помощью формы выше.</p>
        </div>
      ) : (
        <div className="admin-documents__list">
          {documents.map((doc) => (
            <article key={doc.id} className="admin-documents__item">
              <div className="admin-documents__item-icon"><DocumentIcon /></div>
              <div className="admin-documents__description">
                <strong title={doc.filename}>{doc.filename}</strong>
                <span>{fileSize(doc.size_bytes)} · {formatDate(doc.created_at)}</span>
              </div>
              <div className="admin-documents__actions">
                <button type="button" className="admin-documents__button admin-documents__button--outline" disabled={busy || busyId !== null} onClick={() => download(doc)}>
                  {busyId === doc.id && !pendingDelete ? "Скачиваем…" : "Скачать"}
                </button>
                <button type="button" className="admin-documents__button admin-documents__button--danger" disabled={busy || busyId !== null} onClick={() => askDelete(doc)}>
                  Удалить
                </button>
              </div>
            </article>
          ))}
        </div>
      )}

      {pendingDelete && createPortal(
        <div
          className="admin-documents__modal-backdrop"
          onMouseDown={(event) => { if (event.target === event.currentTarget) closeDelete(); }}
        >
          <div
            className="admin-documents__modal"
            role="alertdialog"
            aria-modal="true"
            aria-labelledby="admin-document-delete-title"
            aria-describedby="admin-document-delete-description"
            tabIndex={-1}
            ref={dialogRef}
          >
            <button type="button" className="admin-documents__modal-close" aria-label="Закрыть окно" disabled={busyId === pendingDelete.id} onClick={closeDelete}>×</button>
            <div className="admin-documents__modal-icon" aria-hidden="true">
              <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><path d="M12 3 2 20h20L12 3Z" /><path d="M12 9v4m0 4h.01" /></svg>
            </div>
            <div className="admin-documents__modal-eyebrow">ПОДТВЕРЖДЕНИЕ ДЕЙСТВИЯ</div>
            <h2 id="admin-document-delete-title">Удалить документ?</h2>
            <p id="admin-document-delete-description">Документ будет безвозвратно удалён из внутренней библиотеки GigaChess.</p>
            <div className="admin-documents__modal-file"><DocumentIcon size={19} /><strong>{pendingDelete.filename}</strong></div>
            {deleteError && <p className="admin-documents__modal-error" role="alert">{deleteError}</p>}
            <div className="admin-documents__modal-actions">
              <button type="button" className="admin-documents__button admin-documents__button--modal-cancel" ref={cancelRef} onClick={closeDelete} disabled={busyId === pendingDelete.id}>Отмена</button>
              <button type="button" className="admin-documents__button admin-documents__button--modal-delete" onClick={confirmDelete} disabled={busyId === pendingDelete.id}>
                {busyId === pendingDelete.id ? "Удаляем…" : "Удалить документ"}
              </button>
            </div>
          </div>
        </div>,
        document.body,
      )}
    </section>
  );
}
