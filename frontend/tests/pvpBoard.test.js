import test from "node:test";
import assert from "node:assert/strict";
import { Chess } from "chess.js";
import { materialBalance, replayPositions, squareHints } from "../src/pvpBoard.js";

test("legal markers include captures and exclude pinned moves", () => {
  const chess = new Chess();
  assert.deepEqual(Object.keys(squareHints(chess.fen(), "e2")).sort(), ["e2", "e3", "e4"]);
  chess.move("e4"); chess.move("d5");
  assert.match(squareHints(chess.fen(), "e4").d5.backgroundImage, /transparent 56%/);
  const pinned = "k3r3/8/8/8/8/8/4R3/4K3 w - - 0 1";
  assert.equal(squareHints(pinned, "e2").d2, undefined);
});

test("replay includes the start, captures, promotion material, and castling", () => {
  const frames = replayPositions(["e4", "d5", "exd5", "Qxd5"]);
  assert.equal(frames[0].fen, new Chess().fen());
  assert.deepEqual(frames.map(f => materialBalance(f.fen)), [0,0,0,1,0]);
  assert.equal(frames[3].lastMove, "e4d5");
  assert.equal(materialBalance("q6k/8/8/8/8/8/8/3K4 w - - 0 1"), -9);
  assert.equal(materialBalance("QQ5k/8/8/8/8/8/8/3K4 w - - 0 1"), 18);
  const castle = replayPositions(["e4","e5","Nf3","Nc6","Bc4","Nf6","O-O"]).at(-1);
  assert.equal(new Chess(castle.fen).get("f1").type, "r");
});

test("en passant target uses a dot and removes the captured pawn in history", () => {
  const frames = replayPositions(["e4","a6","e5","d5","exd6"]);
  assert.match(squareHints(frames[4].fen, "e5").d6.backgroundImage, /15%/);
  assert.equal(materialBalance(frames[5].fen), 1);
});
