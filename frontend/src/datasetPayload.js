/*
 * Полезная нагрузка для тренировочного датасета: позиция ДО хода и UCI-ход
 * с фигурой превращения. Сервер валидирует ход на этой позиции и отвечает
 * 422, если прислать позицию после хода, поэтому контракт живёт в одном
 * месте и покрыт тестом.
 */
export function datasetPayload(move) {
  if (!move || !move.before || !move.from || !move.to) return null;
  return { fen: move.before, move: `${move.from}${move.to}${move.promotion || ""}` };
}
