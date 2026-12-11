/*
 * Слой кружочков поверх доски. Вынесен из customSquareStyles, чтобы
 * пометка рисовалась над фигурой и не портила фон клетки: у react-chessboard
 * квадрат получает inline-стили, и круглая обводка там обрезала бы фон.
 * Геометрия повторяет расчёт доски: 8 клеток на boardWidth, ориентация
 * учитывает переворот.
 */
export default function BoardAnnotationCircles({
  squares,
  boardWidth,
  flipped = false,
}) {
  if (!squares?.length || !boardWidth) return null;

  const cell = boardWidth / 8;

  return (
    <div className="board-annotation-layer" aria-hidden="true">
      {squares.map((square) => {
        const file = square.charCodeAt(0) - 97;
        const rank = Number(square[1]);
        const left = (flipped ? 7 - file : file) * cell;
        const top = (flipped ? rank - 1 : 8 - rank) * cell;

        return (
          <span
            key={square}
            className="board-annotation-circle"
            style={{ left, top, width: cell, height: cell }}
          />
        );
      })}
    </div>
  );
}
