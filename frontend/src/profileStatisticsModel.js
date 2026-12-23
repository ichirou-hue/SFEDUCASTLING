// Чистые функции блока «Игровая статистика».
// Вынесены из компонента, чтобы их можно было проверить `node --test`
// (frontend/tests/profileStatistics.test.js).

export const MODE_OPTIONS = [
  ["all", "Все партии"],
  ["maia3", "Maia"],
  ["pvp", "PvP"],
  ["tournament", "Турнир"],
];

export const PERIOD_OPTIONS = [
  ["all", "Всё время"],
  ["7", "7 дней"],
  ["30", "30 дней"],
  ["90", "90 дней"],
];

export const MODE_LABELS = Object.fromEntries(MODE_OPTIONS);
export const PERIOD_LABELS = Object.fromEntries(PERIOD_OPTIONS);

const FALLBACK_ACCURACY = [
  { key: "opening", title: "Дебют", minimum: 8 },
  { key: "middlegame", title: "Миттельшпиль", minimum: 10 },
  { key: "endgame", title: "Эндшпиль", minimum: 5 },
  { key: "overall", title: "Вся партия", minimum: 20 },
];

const numberOrZero = (value) => {
  const number = Number(value);
  return Number.isFinite(number) ? number : 0;
};

const nullableNumber = (value) => {
  if (value === null || value === undefined || value === "") return null;
  const number = Number(value);
  return Number.isFinite(number) ? number : null;
};

export function statisticsQuery(mode, period) {
  const params = new URLSearchParams({ mode, period });
  return `?${params.toString()}`;
}

export function modeLabel(mode) {
  return MODE_LABELS[mode] || mode;
}

export function periodLabel(period) {
  return PERIOD_LABELS[period] || period;
}

export function emptyFilterMessage(mode, period) {
  if (mode === "all" && period === "all") {
    return "Завершите первую партию с Maia, PvP или в турнире — статистика появится здесь.";
  }
  if (mode === "all") {
    return `За последние ${period} дней нет завершённых партий.`;
  }
  if (period === "all") {
    return `В режиме «${modeLabel(mode)}» пока нет завершённых партий.`;
  }
  return `В режиме «${modeLabel(mode)}» за последние ${period} дней нет завершённых партий.`;
}

function emptyAccuracyRow(row) {
  return { ...row, moves: 0, percent: null, best: null };
}

function normalizeAccuracy(raw) {
  const rows = Array.isArray(raw) ? raw.filter((row) => row && typeof row === "object") : [];
  if (!rows.length) {
    return FALLBACK_ACCURACY.map(emptyAccuracyRow);
  }
  const fallbackByKey = Object.fromEntries(FALLBACK_ACCURACY.map((row) => [row.key, row]));
  const byKey = new Map();
  const extras = [];
  rows.forEach((row, index) => {
    const key = typeof row.key === "string" && row.key ? row.key : `phase-${index}`;
    const fallback = fallbackByKey[key];
    const normalized = {
      key,
      title: typeof row.title === "string" && row.title ? row.title : fallback?.title || key,
      moves: numberOrZero(row.moves),
      percent: nullableNumber(row.percent),
      best: nullableNumber(row.best),
      minimum: numberOrZero(row.minimum) || fallback?.minimum || 0,
    };
    if (fallback) byKey.set(key, normalized);
    else extras.push(normalized);
  });
  const ordered = FALLBACK_ACCURACY.map((row) => byKey.get(row.key) || emptyAccuracyRow(row));
  return [...ordered, ...extras];
}

// Приводит ответ API к предсказуемой форме: при неполном ответе блок
// показывает прочерки и нули, а не роняет всю страницу профиля.
export function normalizeStatistics(raw) {
  const source = raw && typeof raw === "object" ? raw : {};
  const byMode = source.by_mode && typeof source.by_mode === "object" ? source.by_mode : {};
  const rawRecords = source.records && typeof source.records === "object" ? source.records : {};
  const pending = Array.isArray(source.pending) ? source.pending : [];

  return {
    games: numberOrZero(source.games),
    wins: numberOrZero(source.wins),
    losses: numberOrZero(source.losses),
    draws: numberOrZero(source.draws),
    by_mode: {
      maia3: numberOrZero(byMode.maia3),
      pvp: numberOrZero(byMode.pvp),
      tournament: numberOrZero(byMode.tournament),
    },
    win_percent: nullableNumber(source.win_percent),
    moves: numberOrZero(source.moves),
    analyzed: numberOrZero(source.analyzed),
    brilliant: numberOrZero(source.brilliant),
    pending: pending
      .filter((item) => {
        if (!item || !["maia3", "pvp", "tournament"].includes(item.mode)) return false;
        const value = item.number;
        if (value === null || value === undefined || value === "" || typeof value === "boolean") return false;
        const number = Number(value);
        return Number.isInteger(number) && number > 0;
      })
      .map((item) => ({ mode: item.mode, number: Number(item.number) })),
    undated: numberOrZero(source.undated),
    invalid: numberOrZero(source.invalid),
    records: {
      streak: nullableNumber(rawRecords.streak),
      most_brilliant: nullableNumber(rawRecords.most_brilliant),
      best_bot: nullableNumber(rawRecords.best_bot),
      best_player: nullableNumber(rawRecords.best_player),
      fastest_mate: nullableNumber(rawRecords.fastest_mate),
    },
    accuracy: normalizeAccuracy(source.accuracy),
    rating: nullableNumber(source.rating),
    peak: nullableNumber(source.peak),
  };
}
