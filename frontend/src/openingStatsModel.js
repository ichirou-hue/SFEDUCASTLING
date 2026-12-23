// Форматирование статистики дебютов. Вынесено из компонента для тестов.

export function formatWinPercent(value) {
  if (value === null || value === undefined) return "—";
  if (typeof value === "string" && value.trim() === "") return "—";
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  return `${number.toLocaleString("ru-RU", { maximumFractionDigits: 1 })}%`;
}

export function gamesLabel(value) {
  const count = Number(value) || 0;
  const mod10 = count % 10;
  const mod100 = count % 100;
  const word = mod10 === 1 && mod100 !== 11
    ? "партия"
    : mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)
      ? "партии"
      : "партий";
  return `${count} ${word}`;
}
