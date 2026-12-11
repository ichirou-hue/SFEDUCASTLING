import test from "node:test";
import assert from "node:assert/strict";
import { isPlayRoute, shouldKeepPlayMounted, playOwnerKey } from "../src/routeKeepAlive.js";

test("only /play is the live game route", () => {
  assert.equal(isPlayRoute("/play"), true);
  assert.equal(isPlayRoute("/"), false);
  assert.equal(isPlayRoute("/puzzles"), false);
  assert.equal(isPlayRoute("/play/history"), false);
});

test("game mounts on first visit, then remains mounted on other pages", () => {
  assert.equal(shouldKeepPlayMounted(false, false), false);
  assert.equal(shouldKeepPlayMounted(true, false), true);
  assert.equal(shouldKeepPlayMounted(false, true), true);
  assert.equal(shouldKeepPlayMounted(true, true), true);
});

test("account identity creates separate game trees", () => {
  assert.equal(playOwnerKey(null), "guest");
  assert.equal(playOwnerKey({id: 42, role: "learner"}), "user:42");
  assert.equal(playOwnerKey({id: 43}), "user:43");
  assert.equal(playOwnerKey({id: 42, role: "admin"}), "user:42");
});
