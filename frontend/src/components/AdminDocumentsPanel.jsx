import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import {
  listAdminInternalDocuments,
  uploadAdminInternalDocument,
  downloadAdminInternalDocument,
  previewAdminInternalDocument,
  deleteAdminInternalDocument,
  listAdminSiteDocuments,
  uploadAdminSiteDocument,
  resetAdminSiteDocument,
} from "../api.js";
import { adminErrorMessage, formatAdminDateTime } from "../adminFormat.js";
import { AdminPageHeading, AdminToastStack, Skeleton, useAdminToasts } from "./AdminUi.jsx";
import "./AdminDocumentsPanel.css";

const MAX_FILE_MB = 20;
const MAX_FILE_BYTES = MAX_FILE_MB * 1024 * 1024;
const LIBRARY_PAGE_SIZE = 10;
const SITE_SLOT_LABELS = {
  terms: "Условия использования",
  privacy: "Политика конфиденциальности",
  consent: "Согласие на обработку персональных данных",
};

function fileSize(bytes) {
  if (!Number.isFinite(Number(bytes))) return "—";
  if (bytes < 1024) return `${bytes} Б`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} КБ`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} МБ`;
}

function documentsPlural(count) {
  const mod10 = count % 10;
  const mod100 = count % 100;
  if (mod10 === 1 && mod100 !== 11) return "файл";
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) return "файла";
  return "файлов";
}

function documentsErrorMessage(error) {
  return adminErrorMessage(error, {
    forbidden: "Недостаточно прав для работы с документами.",
    fallback: "Не удалось выполнить операцию.",
  });
}

/* Скелетоны раздела: карточки слотов сайта и строки библиотеки. */
function SiteCardsSkeleton() {
  return (
    <div className="admin-documents__site-grid" aria-hidden="true">
      {Array.from({ length: 3 }, (_, index) => (
        <div key={index} className="admin-documents__site-card admin-documents__site-card--skeleton">
          <div className="admin-documents__site-card-head">
            <Skeleton h={42} w={42} />
            <div className="admin-documents__skeleton-lines">
              <Skeleton h={14} w="62%" mb={7} />
              <Skeleton h={11} w="86%" mb={5} />
              <Skeleton h={11} w="48%" />
            </div>
          </div>
          <Skeleton h={20} w={132} />
          <div className="admin-documents__skeleton-actions">
            <Skeleton h={38} w="48%" />
            <Skeleton h={38} w="48%" />
          </div>
        </div>
      ))}
    </div>
  );
}

function LibrarySkeleton() {
  return (
    <div className="admin-documents__list" aria-hidden="true">
      {Array.from({ length: 4 }, (_, index) => (
        <div key={index} className="admin-documents__item admin-documents__item--skeleton">
          <Skeleton h={45} w={45} />
          <div className="admin-documents__skeleton-lines">
            <Skeleton h={14} w="46%" mb={7} />
            <Skeleton h={11} w="30%" />
          </div>
          <div className="admin-documents__skeleton-actions">
            <Skeleton h={38} w={92} />
            <Skeleton h={38} w={92} />
          </div>
        </div>
      ))}
    </div>
  );
}

function DocumentIcon({ size = 22 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M7 3.5h7l4 4V20a1 1 0 0 1-1 1H7a2 2 0 0 1-2-2V5.5a2 2 0 0 1 2-2Z" />
      <path d="M14 3.5V8h4M8.5 12h7M8.5 15.5h7" />
    </svg>
  );
}

function PreviewModal({ preview, onClose }) {
  const dialogRef = useRef(null);
  const closeRef = useRef(null);
  const open = preview != null;

  useEffect(() => {
    if (!open) return undefined;
    const previouslyFocused = document.activeElement;
    const oldOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    closeRef.current?.focus();

    const onKeyDown = (event) => {
      if (event.key === "Escape") {
        event.preventDefault();
        onClose();
        return;
      }
      if (event.key !== "Tab") return;
      const focusable = [...(dialogRef.current?.querySelectorAll('button:not([disabled]), a[href]') || [])];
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
        }
      });
    };
  }, [open, onClose]);

  if (!preview) return null;

  return createPortal(
    <div
      className="admin-documents__preview-backdrop"
      onMouseDown={(event) => { if (event.target === event.currentTarget) onClose(); }}
    >
      <div
        className="admin-documents__preview-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="admin-document-preview-title"
        tabIndex={-1}
        ref={dialogRef}
      >
        <div className="admin-documents__preview-head">
          <div className="admin-documents__preview-heading">
            <span className="admin-documents__preview-eyebrow">ПРОСМОТР ДОКУМЕНТА</span>
            <h2 id="admin-document-preview-title">{preview.title}</h2>
            {preview.subtitle && <p>{preview.subtitle}</p>}
          </div>
          <div className="admin-documents__preview-head-actions">
            {preview.externalUrl && preview.status === "ready" && (
              <a
                className="admin-documents__preview-link"
                href={preview.externalUrl}
                target="_blank"
                rel="noopener noreferrer"
              >
                Открыть в новой вкладке
              </a>
            )}
            <button
              type="button"
              className="admin-documents__preview-close"
              aria-label="Закрыть предпросмотр"
              onClick={onClose}
              ref={closeRef}
            >
              ×
            </button>
          </div>
        </div>
        <div className="admin-documents__preview-body">
          {preview.status === "loading" && (
            <div className="admin-documents__preview-state">Готовим предпросмотр…</div>
          )}
          {preview.status === "error" && (
            <div className="admin-documents__preview-state admin-documents__preview-state--error" role="alert">
              {preview.error}
            </div>
          )}
          {preview.status === "ready" && preview.kind === "pdf" && (
            <iframe
              className="admin-documents__preview-frame"
              src={preview.url}
              title={`Предпросмотр: ${preview.title}`}
            />
          )}
          {preview.status === "ready" && preview.kind === "text" && (
            <>
              <pre className="admin-documents__preview-text">
                {preview.content || "Документ пуст."}
              </pre>
              {preview.truncated && (
                <p className="admin-documents__preview-note">
                  Показано начало документа. Скачайте файл, чтобы увидеть его целиком.
                </p>
              )}
            </>
          )}
        </div>
      </div>
    </div>,
    document.body,
  );
}

export default function AdminDocumentsPanel() {
  const [documents, setDocuments] = useState([]);
  const [siteDocuments, setSiteDocuments] = useState([]);
  const [loading, setLoading] = useState(true);
  const [libraryError, setLibraryError] = useState("");
  const [siteError, setSiteError] = useState("");
  const [libraryLoaded, setLibraryLoaded] = useState(false);
  const [siteLoaded, setSiteLoaded] = useState(false);
  const [busy, setBusy] = useState(false);
  // busyId - удаление (модалка), downloadingId - скачивание (строка списка).
  const [busyId, setBusyId] = useState(null);
  const [downloadingId, setDownloadingId] = useState(null);
  const [siteBusy, setSiteBusy] = useState(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [libraryQuery, setLibraryQuery] = useState("");
  const [libraryLimit, setLibraryLimit] = useState(LIBRARY_PAGE_SIZE);
  const [pendingDelete, setPendingDelete] = useState(null);
  const [pendingReset, setPendingReset] = useState(null);
  const [pendingReplace, setPendingReplace] = useState(null);
  const [modalError, setModalError] = useState("");
  const [preview, setPreview] = useState(null);
  const fileInput = useRef(null);
  const dialogRef = useRef(null);
  const cancelRef = useRef(null);
  const previewUrlRef = useRef(null);
  const previewRequestRef = useRef(0);

  const { toasts, push: pushToast, dismiss: dismissToast } = useAdminToasts();
  const anyBusy = busy || busyId !== null || downloadingId !== null || siteBusy !== null;

  const clearPreviewUrl = useCallback(() => {
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current);
      previewUrlRef.current = null;
    }
  }, []);

  const closePreview = useCallback(() => {
    previewRequestRef.current += 1;
    clearPreviewUrl();
    setPreview(null);
  }, [clearPreviewUrl]);

  useEffect(() => () => {
    previewRequestRef.current += 1;
    clearPreviewUrl();
  }, [clearPreviewUrl]);

  const loadAll = useCallback(async () => {
    setLoading(true);
    setLibraryError("");
    setSiteError("");
    // Разделы грузим независимо: сбой одного не должен скрывать данные другого.
    try {
      const [libraryResult, siteResult] = await Promise.allSettled([
        listAdminInternalDocuments(),
        listAdminSiteDocuments(),
      ]);
      const failures = [];
      if (libraryResult.status === "fulfilled") {
        setDocuments(libraryResult.value.documents || []);
        setLibraryLoaded(true);
      } else {
        const message = documentsErrorMessage(libraryResult.reason);
        setLibraryError(message);
        failures.push(message);
      }
      if (siteResult.status === "fulfilled") {
        setSiteDocuments(siteResult.value.documents || []);
        setSiteLoaded(true);
      } else {
        const message = documentsErrorMessage(siteResult.reason);
        setSiteError(message);
        failures.push(message);
      }
      if (failures.length > 0) pushToast("error", failures[0]);
    } catch (err) {
      const message = documentsErrorMessage(err);
      setLibraryError(message);
      setSiteError(message);
      pushToast("error", message);
    } finally {
      setLoading(false);
    }
  }, [pushToast]);

  useEffect(() => { loadAll(); }, [loadAll]);

  const confirmOpen = pendingDelete != null || pendingReset != null || pendingReplace != null;
  const confirmIsBusy = pendingDelete
    ? busyId === pendingDelete.id
    : pendingReset
      ? siteBusy === pendingReset.slot
      : pendingReplace
        ? siteBusy === pendingReplace.item.slot
        : false;
  const modalBusyRef = useRef(false);
  modalBusyRef.current = confirmIsBusy;

  // Модальное окно подтверждения: фокус, Escape, Tab и блокировка прокрутки подложки.
  useEffect(() => {
    if (!confirmOpen) return undefined;
    const previouslyFocused = document.activeElement;
    const oldOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    cancelRef.current?.focus();

    const onKeyDown = (event) => {
      if (event.key === "Escape") {
        if (modalBusyRef.current) return;
        event.preventDefault();
        setPendingDelete(null);
        setPendingReset(null);
        setPendingReplace(null);
        setModalError("");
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
  }, [confirmOpen]);

  const upload = async (event) => {
    event.preventDefault();
    if (!selectedFile || anyBusy) return;
    if (selectedFile.size > MAX_FILE_BYTES) {
      pushToast("error", `Файл превышает лимит ${MAX_FILE_MB} МБ.`);
      return;
    }
    setBusy(true);
    try {
      await uploadAdminInternalDocument(selectedFile);
      setSelectedFile(null);
      if (fileInput.current) fileInput.current.value = "";
      pushToast("success", "Документ успешно загружен.");
      await loadAll();
    } catch (err) {
      pushToast("error", documentsErrorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  const download = async (doc) => {
    if (anyBusy) return;
    setDownloadingId(doc.id);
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
      pushToast("error", documentsErrorMessage(err));
    } finally {
      setDownloadingId(null);
    }
  };

  const openSitePreview = (item) => {
    if (anyBusy) return;
    previewRequestRef.current += 1;
    clearPreviewUrl();
    setPreview({
      title: item.label,
      subtitle: item.is_custom ? item.document.filename : item.default_filename,
      status: "ready",
      kind: "pdf",
      url: item.url,
      externalUrl: item.url,
    });
  };

  const openDocumentPreview = async (doc) => {
    if (anyBusy || preview?.status === "loading") return;
    const requestId = previewRequestRef.current + 1;
    previewRequestRef.current = requestId;
    clearPreviewUrl();
    setPreview({ title: doc.filename, status: "loading" });
    try {
      if (/\.pdf$/i.test(doc.filename)) {
        const blob = await previewAdminInternalDocument(doc.id, { binary: true });
        const url = URL.createObjectURL(blob);
        if (previewRequestRef.current !== requestId) {
          URL.revokeObjectURL(url);
          return;
        }
        previewUrlRef.current = url;
        setPreview({ title: doc.filename, status: "ready", kind: "pdf", url, externalUrl: url });
      } else {
        const data = await previewAdminInternalDocument(doc.id);
        if (previewRequestRef.current !== requestId) return;
        setPreview({
          title: doc.filename,
          status: "ready",
          kind: "text",
          content: data?.content || "",
          truncated: Boolean(data?.truncated),
        });
      }
    } catch (err) {
      if (previewRequestRef.current !== requestId) return;
      setPreview({ title: doc.filename, status: "error", error: documentsErrorMessage(err) });
    }
  };

  const validSiteFile = (file) => {
    if (!/\.pdf$/i.test(file.name)) {
      pushToast("error", "Для документа сайта разрешён только PDF.");
      return false;
    }
    if (file.size > MAX_FILE_BYTES) {
      pushToast("error", `Файл превышает лимит ${MAX_FILE_MB} МБ.`);
      return false;
    }
    return true;
  };

  const uploadSiteDocument = async (item, file) => {
    setSiteBusy(item.slot);
    try {
      await uploadAdminSiteDocument(item.slot, file);
      pushToast("success", `Документ «${item.label}» обновлён.`);
      await loadAll();
    } catch (err) {
      pushToast("error", documentsErrorMessage(err));
    } finally {
      setSiteBusy(null);
    }
  };

  // Первая замена слота (поверх встроенного PDF) публикуется сразу.
  // Перезапись уже загруженного файла - только после подтверждения.
  const replaceSiteDocument = (item, file) => {
    if (!file || anyBusy || !validSiteFile(file)) return;
    if (item.is_custom) {
      setModalError("");
      setPendingDelete(null);
      setPendingReset(null);
      setPendingReplace({ item, file });
      return;
    }
    uploadSiteDocument(item, file);
  };

  const askDelete = (doc) => {
    if (anyBusy) return;
    setModalError("");
    setPendingReset(null);
    setPendingReplace(null);
    setPendingDelete(doc);
  };

  const askReset = (item) => {
    if (anyBusy) return;
    setModalError("");
    setPendingDelete(null);
    setPendingReplace(null);
    setPendingReset(item);
  };

  const closeConfirm = () => {
    if (modalBusyRef.current) return;
    setPendingDelete(null);
    setPendingReset(null);
    setPendingReplace(null);
    setModalError("");
  };

  const confirmDelete = async () => {
    if (!pendingDelete || anyBusy) return;
    const doc = pendingDelete;
    setBusyId(doc.id);
    setModalError("");
    try {
      await deleteAdminInternalDocument(doc.id);
      setPendingDelete(null);
      setModalError("");
      await loadAll();
      pushToast("success", "Документ удалён.");
    } catch (err) {
      setModalError(documentsErrorMessage(err));
    } finally {
      setBusyId(null);
    }
  };

  const confirmReset = async () => {
    if (!pendingReset || anyBusy) return;
    const item = pendingReset;
    setSiteBusy(item.slot);
    setModalError("");
    try {
      await resetAdminSiteDocument(item.slot);
      setPendingReset(null);
      setModalError("");
      await loadAll();
      pushToast("success", `Документ «${item.label}» возвращён к исходному.`);
    } catch (err) {
      setModalError(documentsErrorMessage(err));
    } finally {
      setSiteBusy(null);
    }
  };

  const confirmReplace = async () => {
    if (!pendingReplace || anyBusy) return;
    const { item, file } = pendingReplace;
    setSiteBusy(item.slot);
    setModalError("");
    try {
      await uploadAdminSiteDocument(item.slot, file);
      setPendingReplace(null);
      setModalError("");
      await loadAll();
      pushToast("success", `Документ «${item.label}» обновлён.`);
    } catch (err) {
      setModalError(documentsErrorMessage(err));
    } finally {
      setSiteBusy(null);
    }
  };

  // Поиск и порционный показ библиотеки: длинный список не рендерится целиком.
  const filteredDocuments = useMemo(() => {
    const query = libraryQuery.trim().toLowerCase();
    if (!query) return documents;
    return documents.filter((doc) => doc.filename.toLowerCase().includes(query));
  }, [documents, libraryQuery]);
  const shownDocuments = filteredDocuments.slice(0, libraryLimit);
  const replacedSiteCount = siteDocuments.filter((item) => item.is_custom).length;
  const loadError = [...new Set([libraryError, siteError].filter(Boolean))].join(" ");
  const headingPills = [
    libraryLoaded
      ? `В библиотеке: ${documents.length} ${documentsPlural(documents.length)}`
      : null,
    siteLoaded ? `Слотов на сайте: ${siteDocuments.length}` : null,
    replacedSiteCount > 0 ? `Заменено на сайте: ${replacedSiteCount}` : null,
  ];

  return (
    <section className="admin-documents" aria-label="Внутренние документы">
      <AdminPageHeading
        title="Внутренние документы"
        pills={headingPills}
      />

      <AdminToastStack toasts={toasts} dismiss={dismissToast} />

      {loadError && (
        <div role="alert" className="admin-warning admin-documents__warning">
          <span>{loadError}</span>
          <button type="button" className="admin-btn" onClick={loadAll} disabled={loading}>
            {loading ? "Загружаем…" : "Повторить"}
          </button>
        </div>
      )}

      <section className="admin-documents__site" aria-label="Документы на сайте (футер)">
        <div className="admin-documents__list-heading">
          <button
            type="button"
            className="admin-btn"
            onClick={loadAll}
            disabled={loading || anyBusy || preview?.status === "loading"}
          >
            <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M20 7v5h-5M4 17v-5h5" /><path d="M5.7 9a7 7 0 0 1 12.2-2L20 12M4 12l2.1 5a7 7 0 0 0 12.2-2" /></svg>
            Обновить список
          </button>
        </div>
        {loading && siteDocuments.length === 0 ? (
          <SiteCardsSkeleton />
        ) : !siteLoaded && siteError ? (
          <div className="admin-documents__empty">
            <div className="admin-documents__empty-icon"><DocumentIcon size={28} /></div>
            <strong>Документы сайта не загружены</strong>
            <p>Не удалось получить список. Нажмите «Повторить» после восстановления соединения.</p>
          </div>
        ) : (
          <div className="admin-documents__site-grid">
            {siteDocuments.map((item) => {
              const slotBusy = siteBusy === item.slot;
              const disabled = anyBusy || preview?.status === "loading";
              const currentName = item.is_custom ? item.document.filename : item.default_filename;
              return (
                <article
                  key={item.slot}
                  className={`admin-documents__site-card${item.is_custom ? " admin-documents__site-card--custom" : ""}`}
                >
                  <div className="admin-documents__site-card-head">
                    <div className="admin-documents__site-icon"><DocumentIcon size={21} /></div>
                    <div className="admin-documents__site-title">
                      <strong>{item.label}</strong>
                      <span title={currentName}>{currentName}</span>
                      {item.is_custom && (
                        <span>{fileSize(item.document.size_bytes)} · {formatAdminDateTime(item.document.created_at)}</span>
                      )}
                    </div>
                  </div>
                  <div className="admin-documents__site-meta">
                    <span className={`admin-documents__site-badge${item.is_custom ? " admin-documents__site-badge--custom" : ""}`}>
                      {item.is_custom ? "Загруженная замена" : "Встроенный PDF"}
                    </span>
                  </div>
                  <div className="admin-documents__site-actions">
                    <button
                      type="button"
                      className="admin-btn"
                      onClick={() => openSitePreview(item)}
                      disabled={disabled}
                    >
                      Просмотр
                    </button>
                    <input
                      id={`admin-site-document-${item.slot}`}
                      className="admin-documents__file-input"
                      type="file"
                      accept=".pdf,application/pdf"
                      disabled={disabled}
                      onChange={(event) => {
                        const file = event.target.files?.[0];
                        event.target.value = "";
                        if (file) replaceSiteDocument(item, file);
                      }}
                    />
                    <label
                      className={`admin-documents__pick admin-documents__pick--compact${disabled ? " admin-documents__pick--disabled" : ""}`}
                      htmlFor={`admin-site-document-${item.slot}`}
                    >
                      {slotBusy ? "Загружаем…" : item.is_custom ? "Заменить PDF" : "Загрузить PDF"}
                    </label>
                    {item.is_custom && (
                      <button
                        type="button"
                        className="admin-btn admin-btn--danger"
                        onClick={() => askReset(item)}
                        disabled={disabled}
                      >
                        Вернуть исходный
                      </button>
                    )}
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </section>

      <form className="admin-documents__upload" onSubmit={upload}>
        <div className="admin-documents__upload-heading">
          <div className="admin-documents__upload-icon"><DocumentIcon size={27} /></div>
          <h2>Загрузить документ</h2>
        </div>
        <div className="admin-documents__file-row">
          <input
            id="admin-document-file"
            className="admin-documents__file-input"
            ref={fileInput}
            type="file"
            accept=".pdf,.docx,.xlsx,.pptx,.txt"
            disabled={anyBusy}
            aria-describedby="admin-document-formats admin-document-selected"
            onChange={(e) => { setSelectedFile(e.target.files?.[0] || null); }}
          />
          <label className="admin-documents__pick" htmlFor="admin-document-file">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M12 16V4m0 0-4 4m4-4 4 4M4 17v2a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-2" /></svg>
            Выбрать файл
          </label>
          <div
            id="admin-document-selected"
            className={`admin-documents__selected${selectedFile ? "" : " admin-documents__selected--empty"}`}
            aria-live="polite"
          >
            {selectedFile && (
              <>
                <strong title={selectedFile.name}>{selectedFile.name}</strong>
                <span>{fileSize(selectedFile.size)}</span>
              </>
            )}
          </div>
        </div>
        <div className="admin-documents__upload-bottom">
          <small id="admin-document-formats">PDF, DOCX, XLSX, PPTX, TXT (UTF-8) · до {MAX_FILE_MB} МБ</small>
          <button type="submit" className="admin-btn admin-btn--primary" disabled={!selectedFile || anyBusy || selectedFile.size > MAX_FILE_BYTES}>
            {busy ? "Загружаем…" : "Загрузить документ"}
          </button>
        </div>
        {selectedFile && selectedFile.size > MAX_FILE_BYTES && <p className="admin-documents__file-error" role="alert">Файл превышает лимит {MAX_FILE_MB} МБ. Выберите другой.</p>}
      </form>

      <div className="admin-documents__list-heading">
        <h2>Библиотека документов</h2>
        <div className="admin-documents__list-tools">
          <input
            type="search"
            className="admin-search admin-documents__search"
            placeholder="Поиск по имени файла…"
            aria-label="Поиск по имени файла"
            value={libraryQuery}
            maxLength={200}
            onChange={(event) => {
              setLibraryQuery(event.target.value);
              setLibraryLimit(LIBRARY_PAGE_SIZE);
            }}
          />
          {!loading && libraryLoaded && (
            <span className="admin-documents__count">
              {documents.length} {documentsPlural(documents.length)}
            </span>
          )}
        </div>
      </div>

      {loading && documents.length === 0 ? (
        <LibrarySkeleton />
      ) : !libraryLoaded && libraryError ? (
        <div className="admin-documents__empty">
          <div className="admin-documents__empty-icon"><DocumentIcon size={28} /></div>
          <strong>Библиотека не загружена</strong>
          <p>Список файлов недоступен. Нажмите «Повторить» после восстановления соединения.</p>
        </div>
      ) : documents.length === 0 ? (
        <div className="admin-documents__empty">
          <div className="admin-documents__empty-icon"><DocumentIcon size={28} /></div>
          <strong>Документов пока нет</strong>
          <p>Загрузите первый файл с помощью формы выше.</p>
        </div>
      ) : filteredDocuments.length === 0 ? (
        <div className="admin-documents__empty">
          <strong>Ничего не найдено</strong>
          <p>По запросу «{libraryQuery.trim()}» файлов нет. Измените поиск.</p>
        </div>
      ) : (
        <>
          <div className="admin-documents__list">
            {shownDocuments.map((doc) => (
              <article key={doc.id} className="admin-documents__item">
                <div className="admin-documents__item-icon"><DocumentIcon /></div>
                <div className="admin-documents__description">
                  <strong title={doc.filename}>{doc.filename}</strong>
                  {doc.slot && (
                    <span className="admin-documents__doc-slot">
                      Документ сайта · {SITE_SLOT_LABELS[doc.slot] || doc.slot}
                    </span>
                  )}
                  <span>{fileSize(doc.size_bytes)} · {formatAdminDateTime(doc.created_at)}</span>
                </div>
                <div className="admin-documents__actions">
                  <button type="button" className="admin-btn" disabled={anyBusy || preview?.status === "loading"} onClick={() => openDocumentPreview(doc)}>
                    Просмотр
                  </button>
                  <button type="button" className="admin-btn" disabled={anyBusy} onClick={() => download(doc)}>
                    {downloadingId === doc.id ? "Скачиваем…" : "Скачать"}
                  </button>
                  <button type="button" className="admin-btn admin-btn--danger" disabled={anyBusy} onClick={() => askDelete(doc)}>
                    Удалить
                  </button>
                </div>
              </article>
            ))}
          </div>
          {shownDocuments.length < filteredDocuments.length && (
            <div className="admin-documents__more">
              <span>Показано {shownDocuments.length} из {filteredDocuments.length}</span>
              <button
                type="button"
                className="admin-btn"
                disabled={anyBusy}
                onClick={() => setLibraryLimit((value) => value + LIBRARY_PAGE_SIZE)}
              >
                Показать ещё
              </button>
            </div>
          )}
        </>
      )}

      {confirmOpen && createPortal(
        <div
          className="admin-documents__modal-backdrop"
          onMouseDown={(event) => { if (event.target === event.currentTarget) closeConfirm(); }}
        >
          <div
            className="admin-documents__modal"
            role="alertdialog"
            aria-modal="true"
            aria-labelledby="admin-document-confirm-title"
            aria-describedby="admin-document-confirm-description"
            tabIndex={-1}
            ref={dialogRef}
          >
            <button type="button" className="admin-documents__modal-close" aria-label="Закрыть окно" disabled={confirmIsBusy} onClick={closeConfirm}>×</button>
            <div className="admin-documents__modal-icon" aria-hidden="true">
              <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><path d="M12 3 2 20h20L12 3Z" /><path d="M12 9v4m0 4h.01" /></svg>
            </div>
            <div className="admin-documents__modal-eyebrow">ПОДТВЕРЖДЕНИЕ ДЕЙСТВИЯ</div>
            <h2 id="admin-document-confirm-title">
              {pendingDelete
                ? "Удалить документ?"
                : pendingReset
                  ? "Вернуть исходный документ?"
                  : "Заменить документ на сайте?"}
            </h2>
            <p id="admin-document-confirm-description">
              {pendingDelete
                ? "Документ будет безвозвратно удалён из внутренней библиотеки GigaChess."
                : pendingReset
                  ? "Загруженная замена будет удалена. На сайте снова будет открываться встроенный PDF."
                  : `Текущий файл «${pendingReplace.item.document.filename}» будет заменён новым PDF. Прежняя версия будет удалена.`}
            </p>
            <div className="admin-documents__modal-file">
              <DocumentIcon size={19} />
              <strong>
                {pendingDelete
                  ? pendingDelete.filename
                  : pendingReset
                    ? pendingReset.document.filename
                    : pendingReplace.file.name}
              </strong>
            </div>
            {modalError && <p className="admin-documents__modal-error" role="alert">{modalError}</p>}
            <div className="admin-documents__modal-actions">
              <button type="button" className="admin-btn admin-documents__modal-cancel" ref={cancelRef} onClick={closeConfirm} disabled={confirmIsBusy}>Отмена</button>
              {pendingDelete ? (
                <button type="button" className="admin-btn admin-documents__modal-delete" onClick={confirmDelete} disabled={confirmIsBusy}>
                  {confirmIsBusy ? "Удаляем…" : "Удалить документ"}
                </button>
              ) : pendingReset ? (
                <button type="button" className="admin-btn admin-documents__modal-delete" onClick={confirmReset} disabled={confirmIsBusy}>
                  {confirmIsBusy ? "Возвращаем…" : "Вернуть исходный"}
                </button>
              ) : (
                <button type="button" className="admin-btn admin-documents__modal-delete" onClick={confirmReplace} disabled={confirmIsBusy}>
                  {confirmIsBusy ? "Загружаем…" : "Заменить PDF"}
                </button>
              )}
            </div>
          </div>
        </div>,
        document.body,
      )}

      <PreviewModal preview={preview} onClose={closePreview} />
    </section>
  );
}
