/*
 * Чистая модель лидерборда: без React и DOM.
 *
 * Склонения, цвет аватара, разбиение подиум/таблица и подписи периодов
 * вынесены из компонента, чтобы их можно было проверить в юнит-тестах
 * (frontend/tests/leaderboard.test.js).
 */

// Метрики рейтинга: id совпадает со scope в /api/leaderboard.
export const SCOPES = [
  { id: "elo", label: "Elo", valueTitle: "Рейтинг Elo" },
  { id: "puzzles", label: "Пазлы", valueTitle: "Пазлов решено" },
  { id: "streak", label: "Серия", valueTitle: "Дней подряд" },
];

export const PERIODS = [
  { id: "all", label: "За всё время" },
  { id: "week", label: "За неделю" },
];

export const LIMITS = [10, 20, 50, 100];

// Сколько цветовых тонов аватара описано в CSS (leaderboard-avatar--0..5).
export const AVATAR_TONES = 6;

export function scopeById(scopeId) {
  return SCOPES.find((option) => option.id === scopeId) ?? SCOPES[0];
}

// Призовые места: у медалей и карточек подиума один и тот же тир.
export function rankTier(rank) {
  if (rank === 1) return "gold";
  if (rank === 2) return "silver";
  if (rank === 3) return "bronze";
  return "";
}

// Цвет аватара детерминирован по user_id: у одного игрока
// он не меняется между перезагрузками и фильтрами.
export function avatarTone(seed) {
  const text = String(seed ?? "");
  let hash = 0;
  for (let index = 0; index < text.length; index += 1) {
    hash = (hash * 31 + text.charCodeAt(index)) >>> 0;
  }
  return hash % AVATAR_TONES;
}

// Первая буква ника. Array.from — чтобы эмодзи не резались по суррогатной паре.
export function initialOf(nickname) {
  const text = String(nickname ?? "").trim();
  if (!text) return "?";
  return Array.from(text)[0].toUpperCase();
}

// Русское склонение единицы измерения: 1 пазл, 2 пазла, 5 пазлов.
export function plural(value, one, few, many) {
  const number = Math.abs(Number(value) || 0);
  const mod10 = number % 10;
  const mod100 = number % 100;
  if (mod10 === 1 && mod100 !== 11) return one;
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 10 || mod100 >= 20)) return few;
  return many;
}

export function unitFor(scopeId, value) {
  if (scopeId === "puzzles") return plural(value, "пазл", "пазла", "пазлов");
  if (scopeId === "streak") return plural(value, "день", "дня", "дней");
  return "Elo";
}

// Ширина полосы значения как доля от лидера; минимум 6%, чтобы
// ненулевое значение не сливалось с нулевой полосой.
export function barWidth(value, maxValue) {
  const numeric = Number(value) || 0;
  const max = Number(maxValue) || 0;
  if (max <= 0 || numeric <= 0) return "0%";
  return `${Math.max(6, Math.round((numeric / max) * 100))}%`;
}

/*
 * Подиум имеет смысл только когда есть все три призёра,
 * иначе список целиком показываем таблицей.
 */
export function splitLeaderboard(items) {
  const list = Array.isArray(items) ? items : [];
  const hasPodium = list.length >= 3;
  return {
    podium: hasPodium ? list.slice(0, 3) : [],
    tableItems: hasPodium ? list.slice(3) : list,
    maxValue: list.reduce(
      (acc, item) => Math.max(acc, Number(item?.value) || 0),
      0
    ),
  };
}

/*
 * Подсказка про неприменимый период. Берём период и scope из
 * реально загруженного ответа, а не из текущих фильтров.
 */
export function periodHintFor(loaded) {
  if (!loaded || loaded.period !== "week" || loaded.periodApplied) return "";
  return loaded.scope === "elo"
    ? "Рейтинг Elo не зависит от периода — показан общий рейтинг за всё время."
    : "Период для этого рейтинга не применяется.";
}
