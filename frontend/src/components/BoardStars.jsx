/*
 * Слой звёзд поверх доски для заданий collect_stars. Копирует геометрию
 * BoardAnnotationCircles: те же 8 клеток на boardWidth и тот же слой, чтобы
 * пометка вела себя как кружочки и не перехватывала клики. Звезда - это
 * обычная пометка нейтрального цвета, а не отдельный визуальный язык:
 * цвет берётся из текстовых токенов темы.
 */
export default function BoardStars({ squares, boardWidth, flipped = false }) {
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
            className="board-star"
            style={{
              left,
              top,
              width: cell,
              height: cell,
              fontSize: cell * 0.5,
            }}
          >
            ★
          </span>
        );
      })}
    </div>
  );
}