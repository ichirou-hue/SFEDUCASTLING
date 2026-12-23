// Чистые функции истории GigaCoin.
// Вынесены из компонента, чтобы их можно было проверить `node --test`
// (frontend/tests/gigacoinHistory.test.js).

const CATEGORY_BY_REASON = {
  puzzle: "puzzle",
  puzzle_activity: "puzzle",
  puzzle_streak: "rewards",
  module_complete: "learning",
  training_first: "learning",
  training_repeat: "learning",
  training_activity: "learning",
  level_test: "learning",
  onboarding: "learning",
  onboarding_completed: "learning",
  game_activity: "game",
  maia_game: "game",
  maia_level_complete: "game",
  achievement: "rewards",
  daily_goal: "learning",
  maia_loss: "game",
  shop_purchase: "shop",
  consumable_purchase: "shop",
  consumable_use: "shop",
  nickname_change: "profile",
  activity_day: "rewards",
  active_streak: "rewards",
  daily: "rewards",
  quest_play_game: "rewards",
  quest_solve_puzzles: "rewards",
  quest_do_lesson: "rewards",
  quest_active_week: "rewards",
};

const CATEGORIES = {
  puzzle: { label: "Задачи", icon: "puzzle" },
  learning: { label: "Обучение", icon: "book" },
  game: { label: "Партии", icon: "knight" },
  shop: { label: "Магазин", icon: "bag" },
  profile: { label: "Профиль", icon: "user" },
  rewards: { label: "Награды", icon: "star" },
  other: { label: "", icon: "coin" },
};

const pad = (value) => String(value).padStart(2, "0");

const dayKey = (date) =>
  `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;

export function historyCategory(reason) {
  const key = CATEGORY_BY_REASON[reason] || "other";
  const category = CATEGORIES[key];
  return { key, label: category.label, icon: category.icon };
}

// Бэкенд отдаёт created_at без часового пояса (наивный UTC). Если пояс
// не указан, считаем время UTC, как и раньше; готовый ISO-суффикс не трогаем.
export function parseHistoryDate(value) {
  if (!value) return null;
  if (value instanceof Date) {
    return Number.isNaN(value.getTime()) ? null : value;
  }
  const text = String(value).trim();
  if (!text) return null;
  const hasZone = /(?:Z|[+-]\d{2}:?\d{2})$/i.test(text);
  const date = new Date(hasZone ? text : `${text}Z`);
  return Number.isNaN(date.getTime()) ? null : date;
}

export function formatHistoryTime(date) {
  if (!(date instanceof Date) || Number.isNaN(date.getTime())) return "";
  return date.toLocaleTimeString("ru-RU", {
    hour: "2-digit",
    minute: "2-digit",
  });
}

const NUMBER_FORMAT = new Intl.NumberFormat("ru-RU");

export function formatHistoryAmount(amount) {
  const value = Number(amount) || 0;
  const formatted = NUMBER_FORMAT.format(Math.abs(value));
  if (value > 0) return `+${formatted}`;
  if (value < 0) return `−${formatted}`;
  return "0";
}

export function historyAmountKind(amount) {
  const value = Number(amount) || 0;
  if (value > 0) return "credit";
  if (value < 0) return "debit";
  return "neutral";
}

export function historyAmountAria(amount) {
  const value = Number(amount) || 0;
  if (value > 0) return `Начислено ${value} GigaCoin`;
  if (value < 0) return `Списано ${Math.abs(value)} GigaCoin`;
  return "Без изменения баланса";
}

function formatCalendarDate(date, now) {
  const options = { day: "numeric", month: "long" };
  if (date.getFullYear() !== now.getFullYear()) options.year = "numeric";
  return date.toLocaleDateString("ru-RU", options);
}

function formatDayLabel(date, now) {
  if (!date) return { label: "Без даты", dateLabel: "" };
  const key = dayKey(date);
  const todayKey = dayKey(now);
  const yesterday = new Date(now.getFullYear(), now.getMonth(), now.getDate() - 1);
  if (key === todayKey) {
    return { label: "Сегодня", dateLabel: formatCalendarDate(date, now) };
  }
  if (key === dayKey(yesterday)) {
    return { label: "Вчера", dateLabel: formatCalendarDate(date, now) };
  }
  return { label: formatCalendarDate(date, now), dateLabel: "" };
}

// Группирует записи по локальному календарному дню браузера, сохраняя
// порядок исходного списка (API отдаёт новые записи первыми). Это осознанно:
// время в карточках тоже показывается в локальном поясе пользователя.
export function groupHistoryItems(items, now = new Date()) {
  const groups = [];
  const byKey = new Map();

  for (const item of Array.isArray(items) ? items : []) {
    if (!item) continue;
    const date = parseHistoryDate(item.created_at);
    const key = date ? dayKey(date) : "unknown";

    let group = byKey.get(key);
    if (!group) {
      const labels = formatDayLabel(date, now);
      group = {
        key,
        label: labels.label,
        dateLabel: labels.dateLabel,
        isoDate: date ? key : "",
        items: [],
      };
      byKey.set(key, group);
      groups.push(group);
    }

    const amount = Number(item.amount) || 0;
    group.items.push({
      ...item,
      amount,
      amountLabel: formatHistoryAmount(amount),
      amountKind: historyAmountKind(amount),
      amountAria: historyAmountAria(amount),
      category: historyCategory(item.reason),
      time: date ? formatHistoryTime(date) : "",
      dateTime: date ? date.toISOString() : "",
    });
  }

  return groups;
}
