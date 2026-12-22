/*
 * Чистая модель часов партии: без React и DOM.
 *
 * Правила времени (тик, инкремент, просрочка) держим отдельно от
 * компонентов, чтобы их можно было проверить в юнит-тестах и
 * использовать и в карточке часов, и в компактной строке у доски.
 */

// Шаг списания времени: 250 мс - та же плавность, что была у BotClock.
export const CLOCK_TICK_SECONDS = 0.25;

/*
 * Режимы контроля времени для партии с Maia3: «без часов» и три
 * фиксированных контроля (базовое время + инкремент, секунды).
 */
export const CLOCK_PRESETS = [
  { label: "Без часов", baseSeconds: 0, increment: 0 },
  { label: "3+2", baseSeconds: 180, increment: 2 },
  { label: "5+0", baseSeconds: 300, increment: 0 },
  { label: "10+0", baseSeconds: 600, increment: 0 },
];

// С какого остатка время подсвечивается красным как «на исходе».
export const LOW_TIME_SECONDS = 30;

export function initialRemaining(preset) {
  return { player: preset.baseSeconds, ai: preset.baseSeconds };
}

// Формат mm:ss как в PvpPage и прежнем BotClock: ceil, чтобы 0:59.2
// показывалось как 1:00, а не как 0:59 за миг до первого тика.
export function formatClock(seconds) {
  const safe = Math.max(0, Math.ceil(seconds));
  return `${Math.floor(safe / 60)}:${String(Math.floor(safe % 60)).padStart(2, "0")}`;
}

export function isLowTime(seconds) {
  return seconds > 0 && seconds < LOW_TIME_SECONDS;
}

/*
 * Один тик: списывает время активной стороны. flagged=true, когда
 * время вышло - обработчик просрочки регистрирует хук.
 */
export function tickRemaining(remaining, activeSide, tick = CLOCK_TICK_SECONDS) {
  const next = Math.max(0, remaining[activeSide] - tick);
  return { remaining: { ...remaining, [activeSide]: next }, flagged: next <= 0 };
}

/*
 * Ход сделан: стороне, которая ходила, достаётся инкремент, очередь
 * переходит сопернику.
 */
export function afterMove(remaining, side, increment) {
  return {
    remaining: { ...remaining, [side]: remaining[side] + increment },
    activeSide: side === "player" ? "ai" : "player",
  };
}
