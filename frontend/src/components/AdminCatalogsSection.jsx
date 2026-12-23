import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import {
  downloadAdminCatalog,
  fetchAdminCatalogs,
  uploadAdminCatalog,
  validateAdminCatalog,
} from "../api.js";
import {
  adminErrorMessage,
  adminNumberFormat,
  formatAdminBytes,
  formatAdminDateTime,
  pluralRu,
} from "../adminFormat.js";
import { AdminToastStack, Skeleton, useAdminToasts } from "./AdminUi.jsx";
import "./AdminCatalogsSection.css";

/*
 * Секция «Справочники вне БД» в панели «База данных».
 * Паззлы и дебюты живут в JSON-файлах и перечитываются сервером без
 * перезапуска. Флоу загрузки: выбрать JSON -> проверка на сервере без
 * применения (статистика/ошибки) -> «Применить» с подтверждением в модалке.
 */

const fmt = adminNumberFormat;

function statusMeta(catalog) {
  if (catalog.loaded) return { tone: "ok", label: "Загружен" };
  if (catalog.file_exists) return { tone: "warn", label: "Не загружен" };
  return { tone: "off", label: "Файл не найден" };
}

function puzzleExample(item) {
  const parts = [item.id || "без id"];
  if (item.rating != null) parts.push(String(item.rating));
  if (Array.isArray(item.themes) && item.themes.length) parts.push(item.themes.join(", "));
  return parts.join(" · ");
}

function openingExample(item) {
  const parts = [item.eco || "—", item.name || "без названия"];
  if (item.pgn) parts.push(item.pgn);
  return parts.join(" · ");
}

function CatalogReportModal({ dialog, busy, onClose, onApply, returnFocusRef }) {
  const dialogRef = useRef(null);
  const cancelRef = useRef(null);
  const onCloseRef = useRef(onClose);
  const busyRef = useRef(busy);
  onCloseRef.current = onClose;
  busyRef.current = busy;

  // Модалка монтируется на открытие: фокус, Escape, Tab-ловушка и блокировка прокрутки.
  useEffect(() => {
    const previouslyFocused = returnFocusRef?.current || document.activeElement;
    const oldOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    cancelRef.current?.focus();

    const onKeyDown = (event) => {
      if (event.key === "Escape") {
        if (busyRef.current) return;
        event.preventDefault();
        onCloseRef.current();
        return;
      }
      if (event.key !== "Tab") return;
      const focusable = [...(dialogRef.current?.querySelectorAll("button:not([disabled])") || [])];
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
        if (
          previouslyFocused &&
          previouslyFocused !== document.body &&
          previouslyFocused.isConnected &&
          !previouslyFocused.disabled &&
          typeof previouslyFocused.focus === "function"
        ) {
          previouslyFocused.focus();
          return;
        }
        const fallback = document.getElementById(`admin-catalog-${dialog.kind}`);
        if (fallback && !fallback.disabled) fallback.focus();
      });
    };
  }, []);

  const { report } = dialog;
  const valid = Boolean(report?.valid);
  const stats = report?.stats || {};
  const examples = report?.examples || [];
  const errors = report?.errors || [];
  const errorCount = Number(report?.error_count || 0);

  const statItems = dialog.kind === "puzzles"
    ? [
        { label: "Записей", value: fmt.format(stats.count ?? 0) },
        {
          label: "Рейтинг",
          value:
            stats.min_rating != null || stats.max_rating != null
              ? `${stats.min_rating ?? "—"}–${stats.max_rating ?? "—"}`
              : "—",
        },
        { label: "Тем", value: fmt.format(stats.themes ?? 0) },
      ]
    : [
        { label: "Линий", value: fmt.format(stats.count ?? 0) },
        { label: "ECO-кодов", value: fmt.format(stats.eco_codes ?? 0) },
        { label: "Макс. линия, полуходов", value: fmt.format(stats.longest_line ?? 0) },
      ];

  return createPortal(
    <div
      className="catalogs-modal-backdrop"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && !busy) onClose();
      }}
    >
      <div
        className="catalogs-modal"
        role="alertdialog"
        aria-modal="true"
        aria-labelledby="catalogs-modal-title"
        aria-describedby="catalogs-modal-state"
        tabIndex={-1}
        ref={dialogRef}
      >
        <button
          type="button"
          className="catalogs-modal__close"
          aria-label="Закрыть окно"
          onClick={onClose}
          disabled={busy}
        >
          ×
        </button>
        <div className="catalogs-modal__eyebrow">ПРОВЕРКА СПРАВОЧНИКА</div>
        <h2 id="catalogs-modal-title">{dialog.label}</h2>
        <div className="catalogs-modal__file">
          <strong title={dialog.file.name}>{dialog.file.name}</strong>
          <span>{formatAdminBytes(dialog.file.size)}</span>
        </div>

        <p
          id="catalogs-modal-state"
          className={`catalogs-modal__state catalogs-modal__state--${valid ? "ok" : "error"}`}
        >
          {valid
            ? `Проверка пройдена: ${fmt.format(stats.count ?? 0)} ${pluralRu(stats.count ?? 0, ["запись", "записи", "записей"])}. Файл готов к применению.`
            : `Файл не будет применён: найдено ошибок — ${fmt.format(errorCount)}.`}
        </p>

        <dl className="catalogs-modal__stats">
          {statItems.map((item) => (
            <div key={item.label} className="catalogs-modal__stat">
              <dt>{item.label}</dt>
              <dd>{item.value}</dd>
            </div>
          ))}
        </dl>

        {examples.length > 0 && (
          <>
            <div className="catalogs-modal__section-title">Примеры записей</div>
            <ul className="catalogs-modal__examples">
              {examples.map((item, index) => (
                <li key={index}>
                  {dialog.kind === "puzzles" ? puzzleExample(item) : openingExample(item)}
                </li>
              ))}
            </ul>
          </>
        )}

        {errors.length > 0 && (
          <>
            <div className="catalogs-modal__section-title">Ошибки</div>
            <ul className="catalogs-modal__errors" role="alert">
              {errors.map((message, index) => (
                <li key={index}>{message}</li>
              ))}
            </ul>
            {errorCount > errors.length && (
              <p className="catalogs-modal__note">
                Показаны первые {errors.length} из {fmt.format(errorCount)} ошибок.
              </p>
            )}
          </>
        )}

        {dialog.error && <p className="catalogs-modal__error" role="alert">{dialog.error}</p>}

        {valid && (
          <p className="catalogs-modal__note">
            Текущий файл будет сохранён в резервные копии, справочник перечитается
            без перезапуска сервера.
          </p>
        )}

        <div className="catalogs-modal__actions">
          <button
            type="button"
            className="catalogs-modal__btn-cancel"
            ref={cancelRef}
            onClick={onClose}
            disabled={busy}
          >
            {valid ? "Отмена" : "Закрыть"}
          </button>
          {valid && (
            <button
              type="button"
              className="catalogs-modal__btn-apply"
              onClick={onApply}
              disabled={busy}
            >
              {busy ? "Применяем…" : "Применить"}
            </button>
          )}
        </div>
      </div>
    </div>,
    document.body,
  );
}

function CatalogsSkeleton() {
  return (
    <div className="catalogs-grid" aria-hidden="true">
      {Array.from({ length: 2 }, (_, index) => (
        <article key={index} className="catalogs-card catalogs-card--skeleton">
          <div className="catalogs-card__head">
            <div className="catalogs-card__titles">
              <Skeleton h={18} w={92} mb={7} />
              <Skeleton h={17} w="56%" />
            </div>
            <Skeleton h={24} w={96} />
          </div>
          <div className="catalogs-card__meta">
            {Array.from({ length: 4 }, (__, row) => (
              <div key={row}>
                <Skeleton h={10} w="52%" mb={5} />
                <Skeleton h={12} w="70%" />
              </div>
            ))}
          </div>
          <div className="catalogs-card__actions">
            <Skeleton h={40} w="48%" />
            <Skeleton h={40} w="48%" />
          </div>
        </article>
      ))}
    </div>
  );
}

export default function AdminCatalogsSection() {
  const [catalogs, setCatalogs] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [revision, setRevision] = useState(0);
  const [checkingKind, setCheckingKind] = useState(null);
  const [downloadingKind, setDownloadingKind] = useState(null);
  const [applyingKind, setApplyingKind] = useState(null);
  const [dialog, setDialog] = useState(null);
  const returnFocusRef = useRef(null);

  const { toasts, push: pushToast, dismiss: dismissToast } = useAdminToasts();
  const busy = checkingKind !== null || downloadingKind !== null || applyingKind !== null;
  const controlsDisabled = busy || dialog != null;

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    fetchAdminCatalogs()
      .then((result) => {
        if (!active) return;
        setCatalogs(result.catalogs || []);
      })
      .catch((err) => {
        if (!active) return;
        // Последнее удачное состояние не сбрасываем при ошибке обновления.
        setError(
          adminErrorMessage(err, {
            forbidden: "Для просмотра справочников необходимы права администратора.",
            fallback: "Не удалось загрузить справочники.",
          }),
        );
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [revision]);

  const downloadCatalog = async (catalog) => {
    if (controlsDisabled) return;
    setDownloadingKind(catalog.kind);
    try {
      const blob = await downloadAdminCatalog(catalog.kind);
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = catalog.filename || `${catalog.kind}.json`;
      document.body.append(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (err) {
      pushToast(
        "error",
        adminErrorMessage(err, { fallback: "Не удалось скачать файл справочника." }),
      );
    } finally {
      setDownloadingKind(null);
    }
  };

  const pickFile = async (catalog, file) => {
    if (!file || controlsDisabled) return;
    if (!/\.json$/i.test(file.name)) {
      pushToast("error", "Разрешены только JSON-файлы (.json).");
      return;
    }
    const maxBytes = catalog.limits?.max_bytes;
    if (maxBytes && file.size > maxBytes) {
      pushToast("error", `Файл превышает лимит ${formatAdminBytes(maxBytes)}.`);
      return;
    }
    const active = document.activeElement;
    returnFocusRef.current = active instanceof HTMLElement ? active : null;
    setCheckingKind(catalog.kind);
    try {
      const result = await validateAdminCatalog(catalog.kind, file);
      setDialog({
        kind: catalog.kind,
        label: result.label || catalog.label,
        file,
        report: result.report || {},
        error: "",
      });
    } catch (err) {
      pushToast(
        "error",
        adminErrorMessage(err, { fallback: "Не удалось проверить файл справочника." }),
      );
      // После ошибки валидации модалка не открывается — возвращаем фокус на
      // поле загрузки, когда оно снова станет активным.
      window.requestAnimationFrame(() => {
        const fallback = document.getElementById(`admin-catalog-${catalog.kind}`);
        if (fallback && !fallback.disabled) fallback.focus();
      });
    } finally {
      setCheckingKind(null);
    }
  };

  const applyDialog = async () => {
    if (!dialog || applyingKind) return;
    const { kind, label, file } = dialog;
    setApplyingKind(kind);
    setDialog((prev) => (prev ? { ...prev, error: "" } : prev));
    try {
      const result = await uploadAdminCatalog(kind, file);
      const count = result?.report?.stats?.count ?? result?.catalog?.count ?? 0;
      setDialog(null);
      setRevision((value) => value + 1);
      pushToast(
        "success",
        `Справочник «${label}» обновлён: ${fmt.format(count)} ${pluralRu(count, ["запись", "записи", "записей"])}.`,
      );
    } catch (err) {
      setDialog((prev) =>
        prev
          ? {
              ...prev,
              error: adminErrorMessage(err, { fallback: "Не удалось применить справочник." }),
            }
          : prev,
      );
    } finally {
      setApplyingKind(null);
    }
  };

  return (
    <section
      className="catalogs-section adm-panel db-catalogs-panel"
      aria-labelledby="db-cat-title"
      aria-busy={loading}
    >
      <div className="adm-panel__head catalogs-head">
        <h2 id="db-cat-title">Справочники вне БД</h2>
        <button
          type="button"
          className="admin-btn"
          onClick={() => setRevision((value) => value + 1)}
          disabled={loading || busy}
        >
          Обновить справочники
        </button>
      </div>

      <AdminToastStack toasts={toasts} dismiss={dismissToast} />

      {error && <div role="alert" className="admin-warning">{error}</div>}

      {loading && catalogs.length === 0 ? (
        <CatalogsSkeleton />
      ) : catalogs.length === 0 ? (
        <div className="adm-empty-state" role="status">
          <strong>Справочников нет</strong>
          <span>Сервер не вернул список JSON-справочников.</span>
        </div>
      ) : (
        <div className="catalogs-grid">
          {catalogs.map((catalog) => {
            const status = statusMeta(catalog);
            const isChecking = checkingKind === catalog.kind;
            const isDownloading = downloadingKind === catalog.kind;
            return (
              <article key={catalog.kind} className="catalogs-card">
                <div className="catalogs-card__head">
                  <div className="catalogs-card__titles">
                    <span className="catalogs-card__filename">{catalog.filename}</span>
                    <h2>{catalog.label}</h2>
                  </div>
                  <span className={`catalogs-status catalogs-status--${status.tone}`}>
                    {status.label}
                  </span>
                </div>

                <dl className="catalogs-card__meta">
                  <div>
                    <dt>Записей</dt>
                    <dd>{catalog.loaded ? fmt.format(catalog.count || 0) : "—"}</dd>
                  </div>
                  <div>
                    <dt>Источник</dt>
                    <dd title={catalog.source || undefined}>{catalog.source || "—"}</dd>
                  </div>
                  <div>
                    <dt>Размер файла</dt>
                    <dd>{catalog.file_exists ? formatAdminBytes(catalog.size_bytes) : "Файл не найден"}</dd>
                  </div>
                  <div>
                    <dt>Изменён</dt>
                    <dd>{catalog.modified_at ? formatAdminDateTime(catalog.modified_at) : "—"}</dd>
                  </div>
                </dl>

                {catalog.backups?.length > 0 && (
                  <div className="catalogs-card__backups">
                    <span className="catalogs-card__backups-title">
                      Резервные копии ({catalog.backups.length})
                    </span>
                    <ul>
                      {catalog.backups.map((backup) => (
                        <li key={backup.filename}>
                          <span title={backup.filename}>{backup.filename}</span>
                          <small>
                            {formatAdminBytes(backup.size_bytes)} · {formatAdminDateTime(backup.modified_at)}
                          </small>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                <div className="catalogs-card__actions">
                  <button
                    type="button"
                    className="catalogs-btn"
                    disabled={controlsDisabled || !catalog.file_exists}
                    onClick={() => downloadCatalog(catalog)}
                  >
                    {isDownloading ? "Скачиваем…" : "Скачать текущий"}
                  </button>
                  <input
                    id={`admin-catalog-${catalog.kind}`}
                    className="catalogs-file-input"
                    type="file"
                    accept=".json,application/json"
                    disabled={controlsDisabled}
                    aria-describedby={`admin-catalog-note-${catalog.kind}`}
                    onChange={(event) => {
                      const file = event.target.files?.[0];
                      event.target.value = "";
                      if (file) pickFile(catalog, file);
                    }}
                  />
                  <label
                    className={`catalogs-btn catalogs-btn--primary${controlsDisabled ? " catalogs-btn--disabled" : ""}`}
                    htmlFor={`admin-catalog-${catalog.kind}`}
                  >
                    {isChecking ? "Проверяем…" : "Загрузить JSON"}
                  </label>
                </div>

                <small id={`admin-catalog-note-${catalog.kind}`} className="catalogs-card__note">
                  JSON · до {formatAdminBytes(catalog.limits?.max_bytes)} · массив{" "}
                  {catalog.kind === "puzzles" ? "«puzzles»" : "«openings»"}
                </small>
              </article>
            );
          })}
        </div>
      )}

      {dialog && (
        <CatalogReportModal
          dialog={dialog}
          busy={applyingKind !== null}
          onClose={() => setDialog(null)}
          onApply={applyDialog}
          returnFocusRef={returnFocusRef}
        />
      )}
    </section>
  );
}
