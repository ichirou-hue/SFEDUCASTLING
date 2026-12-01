// Чистые помощники панели дебютов: их удобно проверять без DOM.

export const START_FEN =
  "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

export function movePercents(move) {
  const white = Number(move?.white) || 0;
  const draws = Number(move?.draws) || 0;
  const black = Number(move?.black) || 0;
  const total = white + draws + black;
  if (!total) return null;
  return {
    white: (white * 100) / total,
    draws: (draws * 100) / total,
    black: (black * 100) / total,
    total,
  };
}

export function formatGames(value) {
  const number = Number(value) || 0;
  if (!number) return "";
  return number.toLocaleString("ru-RU");
}

export function openingTitle(opening) {
  if (!opening) return "";
  return opening.name_ru || opening.name || "";
}

export function explorerSourceNote(data) {
  if (!data) return "";
  // Когда статистика мастеров доступна, подпись источника не нужна:
  // в панели и так есть колонки с партиями и рейтингами.
  if (data.stats_available) return "";
  if (data.moves?.length) {
    return "Статистика Lichess недоступна: показаны линии базы ECO.";
  }
  return "Продолжений для этой позиции нет.";
}

export function lineNotation(path) {
  return (path || []).map((step) => step.san).join(" ");
}
