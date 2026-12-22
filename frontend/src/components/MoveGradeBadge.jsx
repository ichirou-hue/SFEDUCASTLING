import { useLayoutEffect, useRef } from "react";

/*
 * Метка оценки хода поверх доски разбора: те же значки, что в списке
 * ходов, но прямо у поля, куда пришла фигура. Геометрия повторяет
 * BoardAnnotationCircles: клетка = boardWidth / 8, ориентация учитывает
 * переворот. Слой не перехватывает мышь, а метка не обрезается по краям
 * доски - у слоя свой overflow, а позиция прижимается к границам доски,
 * чтобы у h-линии или верхнего ряда она не наезжала на соседние панели.
 */
export default function MoveGradeBadge({
  gradeKey,
  symbol,
  label,
  square,
  boardWidth,
  flipped = false,
}) {
  const badgeRef = useRef(null);
  const valid = Boolean(square && boardWidth);
  const cell = valid ? boardWidth / 8 : 0;
  const file = valid ? square.charCodeAt(0) - 97 : -1;
  const rank = valid ? Number(square[1]) : 0;
  const originLeft = (flipped ? 7 - file : file) * cell;
  const originTop = (flipped ? rank - 1 : 8 - rank) * cell;
  // Угол поля назначения: правый край клетки и её верхняя грань.
  const anchorX = originLeft + cell;
  const anchorY = originTop;

  // Метка шире клетки, поэтому у края доски её центр сдвигается внутрь.
  // Считаем после раскладки, до отрисовки: первый кадр уже в границах.
  useLayoutEffect(() => {
    const node = badgeRef.current;
    if (!node) return;
    const halfWidth = node.offsetWidth / 2;
    const halfHeight = node.offsetHeight / 2;
    const maxX = Math.max(halfWidth, boardWidth - halfWidth);
    const maxY = Math.max(halfHeight, boardWidth - halfHeight);
    node.style.left = `${Math.min(Math.max(anchorX, halfWidth), maxX)}px`;
    node.style.top = `${Math.min(Math.max(anchorY, halfHeight), maxY)}px`;
  }, [anchorX, anchorY, boardWidth]);

  if (!valid) return null;

  // На узких досках подпись не помещается - остаётся только символ.
  const compact = cell < 46;

  return (
    <div className="review-board-grade-layer" aria-hidden="true">
      <span
        ref={badgeRef}
        className={`review-board-grade review-grade--${gradeKey}${compact ? " review-board-grade--compact" : ""}`}
        style={{
          left: anchorX,
          top: anchorY,
          fontSize: Math.max(9, Math.round(cell * 0.21)),
        }}
      >
        <span className="review-board-grade-symbol">{symbol}</span>
        <span className="review-board-grade-label">{label}</span>
      </span>
    </div>
  );
}
