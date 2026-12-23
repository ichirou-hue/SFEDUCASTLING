/*
 * Чистая модель «Недельного плана обучения»: без React и DOM.
 *
 * Маппинг кодов задач на иконки и маршруты и форматирование технических
 * полей вынесены из компонента, чтобы их можно было проверить `node --test`
 * (frontend/tests/weekPlan.test.js).
 */

export function weekPlanIcon(code = "") {
  const value = String(code ?? "");
  if (value.startsWith("phase_")) return "book";
  if (value.startsWith("opening_")) return "knight";
  if (value.startsWith("topic_")) return "puzzle";
  return "calendar";
}

export function weekPlanLink(code = "") {
  const value = String(code ?? "");
  if (value === "clock_games") return "/play";
  const [type, ...parts] = value.split("_");
  const key = parts.join("_").trim();
  const query = key && key !== "unknown" ? encodeURIComponent(key) : "";
  if (type === "topic") return query ? `/puzzles?topic=${query}` : "/puzzles";
  if (type === "opening") return `/play?opening=${query}`;
  return "/review";
}

const formatPercent = (raw) => {
  const numeric = Number(String(raw).replace(",", "."));
  if (!Number.isFinite(numeric)) return String(raw);
  return new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 1 }).format(
    numeric,
  );
};

// После «из N …»: 1 — партии, 21 — партии, остальные — партий.
const gamesWord = (games) => {
  const mod10 = games % 10;
  const mod100 = games % 100;
  return mod10 === 1 && mod100 !== 11 ? "партии" : "партий";
};

// Бэкенд для слабого дебюта отдаёт техническую строку вида
// «win_percent = 40.5%, games = 5 в дебюте 'Итальянская партия'».
const OPENING_WHY_RE =
  /^win_percent\s*=\s*([\d.,]+)%?,\s*games\s*=\s*(\d+)\s+в дебюте\s+['"«](.+)['"»]\s*$/i;

export function weekPlanWhy(task) {
  const why = String(task?.why ?? "").trim();
  if (!why) return "";
  const code = String(task?.code ?? "");
  if (!code.startsWith("opening_")) return why;

  const match = why.match(OPENING_WHY_RE);
  if (!match) return why;

  const percent = formatPercent(match[1]);
  const games = Number(match[2]);
  const title = match[3].trim();
  return `В дебюте «${title}»: ${percent}% побед из ${games} ${gamesWord(games)}`;
}

// У задачи по дебюту target («повторить линию в тренажёре») дословно
// дублирует заголовок — на экран его не выводим.
export function weekPlanTarget(task) {
  const code = String(task?.code ?? "");
  const target = String(task?.target ?? "").trim();
  if (!target) return "";
  if (code.startsWith("opening_")) return "";
  return target;
}
