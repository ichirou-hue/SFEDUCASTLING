import { useCallback, useEffect, useState } from "react";

/*
 * Кружочки-пометки на доске в духе lichess.
 * Стрелки рисует сам react-chessboard (правый клик с перетаскиванием);
 * библиотека сообщает о простом правом клике через onSquareRightClick,
 * и мы переключаем кружок на этой клетке. Левый клик по доске снимает
 * пометки, как на lichess; смена позиции тоже очищает слой.
 */
export default function useBoardAnnotations({ fen = null, enabled = true } = {}) {
  const [circles, setCircles] = useState([]);

  useEffect(() => {
    setCircles([]);
  }, [fen]);

  const toggleCircle = useCallback(
    (square) => {
      if (!enabled || !square) return;
      setCircles((prev) =>
        prev.includes(square)
          ? prev.filter((item) => item !== square)
          : [...prev, square],
      );
    },
    [enabled],
  );

  const clearCircles = useCallback(() => {
    setCircles([]);
  }, []);

  // Левый клик (ход, выбор клетки) убирает пометки. Правый клик не трогаем:
  // он либо ставит кружок, либо тянет стрелку.
  const handleBoardMouseDown = useCallback(
    (event) => {
      if (event.button === 0) clearCircles();
    },
    [clearCircles],
  );

  return { circles, toggleCircle, clearCircles, handleBoardMouseDown };
}
