import test from "node:test";
import assert from "node:assert/strict";
import { buildNewGameForfeit } from "../src/newGameOutcome.js";

const base = {
  playerMovesPlayed: 1,
  gameFinished: false,
  finishAlreadySent: false,
  sanMoveCount: 2,
  uciMoves: ["e2e4", "e7e5"],
  playerColor: "w",
  elo: 1600,
};

test("New game forfeits active game as white", () => {
  assert.deepEqual(buildNewGameForfeit(base), {
    moves: ["e2e4", "e7e5"], elo: 1600, engine: "maia3",
    result: "0-1", status: "resigned", playerColor: "w",
  });
});

test("New game forfeits active game as black", () => {
  assert.equal(buildNewGameForfeit({ ...base, playerColor: "b" }).result, "1-0");
});

test("No forfeit before first human move", () => {
  assert.equal(buildNewGameForfeit({ ...base, playerMovesPlayed: 0 }), null);
});

test("Finished, already sent matches are not charged twice", () => {
  assert.equal(buildNewGameForfeit({ ...base, gameFinished: true }), null);
  assert.equal(buildNewGameForfeit({ ...base, finishAlreadySent: true }), null);
});

test("Unreplayable history cannot silently disappear", () => {
  assert.throws(() => buildNewGameForfeit({ ...base, uciMoves: ["e2e4"] }), /историю партии/);
});

test("A FEN-imported position is not treated as a full match", () => {
  assert.equal(buildNewGameForfeit({ ...base, positionImported: true }), null);
});
