/**
 * A new match forfeits an already-started, unfinished Maia match.
 * Merely opening/cancelling the side picker never changes the result.
 * Matches with no move by the human player may be restarted for free.
 */
export function buildNewGameForfeit({
  playerMovesPlayed,
  positionImported = false,
  gameFinished,
  finishAlreadySent,
  sanMoveCount,
  uciMoves,
  playerColor,
  elo,
}) {
  if (playerMovesPlayed <= 0 || positionImported || gameFinished || finishAlreadySent) return null;

  // Do not silently erase a match if its history cannot be verified by the API.
  if (uciMoves.length === 0 || uciMoves.length !== sanMoveCount) {
    throw new Error(
      "Не удалось подтвердить историю партии. Новая игра не начата — текущая партия сохранена.",
    );
  }

  return {
    moves: uciMoves,
    elo,
    engine: "maia3",
    result: playerColor === "w" ? "0-1" : "1-0",
    status: "resigned",
    playerColor,
  };
}
