import { useMemo } from "react";
import { Chessboard as ReactChessboard } from "react-chessboard";
import { getCheckState, getKingCheckStyle } from "../chessStatus.js";
import BoardAnnotationCircles from "./BoardAnnotationCircles.jsx";

export const MOVE_ANIMATION_MS = 200;

export const PIECE_FILE_NAMES = {
  p: "pawn",
  n: "knight",
  b: "bishop",
  r: "rook",
  q: "queen",
  k: "king",
};

const customPieces = Object.fromEntries(
  ["w", "b"].flatMap(color => Object.entries(PIECE_FILE_NAMES).map(([type, name]) => [
    color + type.toUpperCase(),
    () => <img alt="" draggable={false} src={`/pieces/${color === "w" ? "white" : "black"}_${name}.svg`}
      style={{ width: "100%", height: "100%" }} />,
  ])),
);

// Обе игры с Maia3 используют одно поле. Управление партией остаётся снаружи.
export default function GameBoardSurface({
  fen, game, boardWidth, boardFlipped = false, lastMove, selectedSquare,
  legalMovesForSelected = [], premove, circles, dragFrom, cursor, ...events
}) {
  const checkState = useMemo(() => getCheckState(fen), [fen]);

  const cornerStyle = (radius) => ({
    borderRadius: radius,
  });

  const customSquareStyles = {};

  if (!boardFlipped) {
    customSquareStyles.a1 =
      cornerStyle("15px 0 0 0");

    customSquareStyles.h1 =
      cornerStyle("0 15px 0 0");

    customSquareStyles.a8 =
      cornerStyle("0 0 0 15px");

    customSquareStyles.h8 =
      cornerStyle("0 0 15px 0");
  } else {
    customSquareStyles.a8 =
      cornerStyle("15px 0 0 0");

    customSquareStyles.h8 =
      cornerStyle("0 15px 0 0");

    customSquareStyles.a1 =
      cornerStyle("0 0 0 15px");

    customSquareStyles.h1 =
      cornerStyle("0 0 15px 0");
  }

  /*
   * Последний ход.
   */
  if (lastMove) {
    customSquareStyles[lastMove.from] = {
      backgroundColor:
        "rgba(201, 169, 110, 0.45)",
    };

    customSquareStyles[lastMove.to] = {
      backgroundColor:
        "rgba(201, 169, 110, 0.6)",
    };
  }

  /*
   * Выбранная клетка.
   */
  if (selectedSquare) {
    customSquareStyles[selectedSquare] = {
      backgroundColor:
        "rgba(201, 169, 110, 0.55)",
    };
  }

  /*
   * Легальные ходы.
   */
  for (const sq of legalMovesForSelected) {
    const targetPiece = game.get(sq);
    customSquareStyles[sq] = {
      ...(customSquareStyles[sq] || {}),
      backgroundImage: targetPiece
        ? "radial-gradient(circle, transparent 48%, rgba(20,50,33,0.4) 50%, rgba(20,50,33,0.4) 80%, transparent 82%)"
        : "radial-gradient(circle, rgba(20,50,33,0.55) 15%, transparent 16%)",
      backgroundPosition: "center",
      backgroundSize: "100% 100%",
      backgroundRepeat: "no-repeat",
    };
  }

  /*
   * Предход рисуем последним, чтобы он перекрывал подсветку
   * последнего хода и выбранной клетки.
   */
  if (premove) {
    customSquareStyles[premove.from] = {
      ...(customSquareStyles[premove.from] || {}),
      backgroundColor: "rgba(179, 84, 58, 0.5)",
    };

    customSquareStyles[premove.to] = {
      ...(customSquareStyles[premove.to] || {}),
      backgroundColor: "rgba(179, 84, 58, 0.72)",
    };
  }

  /*
   * Шах рисуем последним: красная подсветка короля должна быть видна
   * поверх подсветки последнего хода, выбранной клетки и предхода.
   */
  if (checkState.kingSquare) {
    customSquareStyles[checkState.kingSquare] = {
      ...(customSquareStyles[checkState.kingSquare] || {}),
      ...getKingCheckStyle(checkState.isCheckmate),
    };
  }

  if (cursor) {
    customSquareStyles[cursor] = {
      ...customSquareStyles[cursor], outline: "3px solid #774415", outlineOffset: "-3px",
    };
  }

  const dragGhost = (() => {
    if (!dragFrom) return null;

    const { square, piece } = dragFrom;
    const file = square.charCodeAt(0) - 97;
    const rank = Number(square[1]);
    const squareSize = boardWidth / 8;
    const left =
      (boardFlipped ? 7 - file : file) * squareSize;
    const top =
      (boardFlipped ? rank - 1 : 8 - rank) * squareSize;
    const colorName =
      piece[0] === "w" ? "white" : "black";
    const pieceName =
      PIECE_FILE_NAMES[piece[1]?.toLowerCase()];

    if (!pieceName) return null;

    return (
      <img
        src={`/pieces/${colorName}_${pieceName}.svg`}
        alt=""
        aria-hidden="true"
        draggable={false}
        style={{
          position: "absolute",
          left,
          top,
          width: squareSize,
          height: squareSize,
          opacity: 0.4,
          pointerEvents: "none",
          zIndex: 7,
        }}
      />
    );
  })();

  return <>
    <ReactChessboard
      {...events}
      position={fen}
      boardWidth={boardWidth}
      boardOrientation={boardFlipped ? "black" : "white"}
      animationDuration={MOVE_ANIMATION_MS}
      showBoardNotation
      customNotationStyle={{
        fontSize: "12px", fontFamily: "var(--font-ui)", fontWeight: "500", color: "#4a3220",
      }}
      areArrowsAllowed
      customArrowColor="rgba(0, 150, 50, 0.75)"
      onPromotionCheck={() => false}
      showPromotionDialog={false}
      customPieces={customPieces}
      customSquareStyles={customSquareStyles}
      customBoardStyle={{
        borderRadius: "15px",
        backgroundImage:
          "linear-gradient(0deg, rgba(74, 178, 45, 0.43) 0%, rgba(74, 178, 45, 0.43) 100%), url(/textures/green-marble.png)",
        backgroundPosition:
          "-0.111px 0px",
        backgroundSize:
          "100.027% 100%",
        backgroundRepeat:
          "no-repeat",
        backgroundColor:
          "lightgray",
      }}

      customDarkSquareStyle={{
        boxShadow:
          "inset 1px 0 0 rgba(226, 213, 124, 0.5), inset 0 1px 0 rgba(226, 213, 124, 0.5)",
        backgroundColor:
          "rgba(223, 239, 252, 0.20)",
      }}

      customLightSquareStyle={{
        boxShadow:
          "inset 1px 0 0 rgba(226, 213, 124, 0.5), inset 0 1px 0 rgba(226, 213, 124, 0.5)",
        backgroundImage:
          "url(/textures/white-marble.png)",
        backgroundPosition: "50%",
        backgroundSize: "cover",
        backgroundRepeat:
          "no-repeat",
        backgroundColor:
          "rgba(255, 255, 255, 0.75)",
      }}
    />
    <BoardAnnotationCircles squares={circles} boardWidth={boardWidth} flipped={boardFlipped} />
    {dragGhost}
  </>;
}
