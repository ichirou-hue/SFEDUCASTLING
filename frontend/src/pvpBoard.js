import { Chess } from "chess.js";

const values = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 0 };

export function materialBalance(fen) {
  let score = 0;
  for (const piece of fen.split(" ")[0]) {
    const value = values[piece.toLowerCase()];
    if (value) score += piece === piece.toUpperCase() ? value : -value;
  }
  return score;
}

export function replayPositions(moves) {
  const chess = new Chess();
  const positions = [{ fen: chess.fen(), lastMove: null }];
  for (const san of moves) {
    const move = chess.move(san);
    positions.push({ fen: chess.fen(), lastMove: move.from + move.to });
  }
  return positions;
}

export function squareHints(fen, selected, lastMove) {
  const styles = {};
  if (lastMove) {
    for (const square of [lastMove.slice(0, 2), lastMove.slice(2, 4)]) {
      styles[square] = { boxShadow: "inset 0 0 0 100px rgba(248,215,56,.36)" };
    }
  }
  if (!selected) return styles;
  styles[selected] = { boxShadow: "inset 0 0 0 100px rgba(255,201,36,.65)" };
  const chess = new Chess(fen);
  for (const move of chess.moves({ square: selected, verbose: true })) {
    const capture = move.captured && !move.isEnPassant();
    const marker = capture
      ? "radial-gradient(circle, transparent 56%, rgba(13,54,34,.55) 58%, rgba(13,54,34,.55) 69%, transparent 71%)"
      : "radial-gradient(circle, rgba(20,50,33,.55) 15%, transparent 16%)";
    styles[move.to] = { ...styles[move.to], backgroundImage: marker };
  }
  return styles;
}
