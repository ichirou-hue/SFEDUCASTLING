// Чистые помощники разбора партии: оценка хода без DOM и React.

// MATE_CP = 1000: ровно эта оценка означает мат. Сравниваем с допуском,
// чтобы не принять реальный перевес в 10+ пешек за мат.
export const MATE_CP = 1000;
const MATE_TOLERANCE = 0.5;

function isMateScore(cp) {
  return Math.abs(Math.abs(cp) - MATE_CP) <= MATE_TOLERANCE;
}

/*
 * Перевес после хода в пешках, как в списке ходов Lichess: всегда со
 * знаком, мат - как «+M#3». Оценка берётся от лица белых, поэтому
 * сравнение позиций в партии читается без пересчёта сторон.
 */
export function formatEval(analysis) {
  const mate = analysis?.mate;
  if (mate != null) {
    if (mate === 0) return "#";
    return `${mate > 0 ? "+" : "-"}#${Math.abs(mate)}`;
  }

  const cp = analysis?.eval_cp;
  if (cp == null) return "—";
  if (isMateScore(cp)) return cp > 0 ? "+#" : "-#";

  const pawns = cp / 100;
  // «-0.0» читается как ошибка округления: около нуля знак не ставим.
  const shown = Math.abs(pawns) < 0.05 ? 0 : pawns;
  return `${shown > 0 ? "+" : ""}${shown.toFixed(1)}`;
}

/*
 * Подпись над доской. Пока идёт автопрокрутка разбора, честно пишем,
 * что считает Stockfish: иначе страница выглядит зависшей на старте.
 */
export function reviewStageText(reviewing, busy, hasReport) {
  if (reviewing) return "Разбор партии: Stockfish оценивает ходы…";
  if (busy) return "Оцениваем ходы Stockfish…";
  return hasReport ? "Разбор готов. Выберите ход или запустите повтор." : "Просмотр партии";
}

/*
 * Класс хода для раскраски числа: бэкенд отдаёт grade и для ходов
 * соперника (только для цвета, в счётчики игрока они не входят).
 */
export function gradeKeyFor(ply) {
  if (ply?.grade) return ply.grade;
  if (ply?.classification) return ply.classification;
  if (ply?.analysis?.decided) return "decided";
  return "unscored";
}

/*
 * Шаг автопрокрутки во время разбора партии, мс.
 *
 * Сервер разбирает партию в общем бюджете времени (бэкенд,
 * backend/analysis/engine_eval.py: TOTAL_REVIEW_BUDGET_MS), а на длинных
 * партиях сокращает время на ход, но не ниже 150 мс. Тем же темпом
 * листаем партию, чтобы полоса прогресса заполнялась примерно за то же
 * время, что и реальный разбор: короткая партия - до 300 мс на ход,
 * длинная - быстрее, но не чаще 150 мс.
 */
export const REVIEW_BUDGET_MS = 24000;
const REVIEW_MIN_STEP_MS = 150;
const REVIEW_MAX_STEP_MS = 300;

export function reviewStepMs(plies) {
  const count = Math.max(1, plies || 1);
  const step = Math.round(REVIEW_BUDGET_MS / count);
  return Math.min(REVIEW_MAX_STEP_MS, Math.max(REVIEW_MIN_STEP_MS, step));
}
