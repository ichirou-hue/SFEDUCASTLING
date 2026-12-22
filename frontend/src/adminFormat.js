/*
 * Общие форматтеры и разбор ошибок для секций админки.
 * Раньше каждый раздел держал собственные копии Intl-форматтеров и
 * readableError - из-за этого guard от не-строкового detail был не везде.
 */

export const adminNumberFormat = new Intl.NumberFormat("ru-RU");

const ADMIN_DATE_TIME = new Intl.DateTimeFormat("ru-RU", {
  day: "2-digit",
  month: "2-digit",
  year: "numeric",
  hour: "2-digit",
  minute: "2-digit",
});

const ADMIN_DATE_TIME_SECONDS = new Intl.DateTimeFormat("ru-RU", {
  day: "2-digit",
  month: "2-digit",
  year: "numeric",
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
});

/* Размер файла/БД в человекочитаемых единицах; пустое/битое значение - «—». */
export function formatAdminBytes(bytes) {
  if (bytes == null || !Number.isFinite(Number(bytes))) return "—";
  const value = Math.max(0, Number(bytes));
  if (value < 1024) return `${value} Б`;
  const units = ["КБ", "МБ", "ГБ", "ТБ"];
  let size = value / 1024;
  let index = 0;
  while (size >= 1024 && index < units.length - 1) {
    size /= 1024;
    index += 1;
  }
  return `${size >= 10 ? Math.round(size) : size.toFixed(1)} ${units[index]}`;
}

/* Дата и время для таблиц и карточек админки; пустое/битое значение - «—». */
export function formatAdminDateTime(value, { seconds = false } = {}) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "—";
  return (seconds ? ADMIN_DATE_TIME_SECONDS : ADMIN_DATE_TIME).format(date);
}

/*
 * Текст ошибки запроса для админки. FastAPI при 422 присылает detail
 * массивом - наружу отдаём только строку, иначе в alert попадёт объект.
 */
export function adminErrorMessage(error, { forbidden = "", fallback = "Не удалось выполнить запрос." } = {}) {
  const status = error?.response?.status;
  if (status === 401) return "Сессия истекла. Войдите снова.";
  if (status === 403 && forbidden) return forbidden;
  const detail = error?.response?.data?.detail;
  if (typeof detail === "string" && detail.trim()) return detail;
  return error?.message || fallback;
}
