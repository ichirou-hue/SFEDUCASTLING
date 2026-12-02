import test from "node:test";
import assert from "node:assert/strict";
import { formatMateLabel } from "../src/mateIn.js";

test("shows mate for white relative to white at bottom", () => {
  assert.equal(formatMateLabel(3, 1), "#3");
  assert.equal(formatMateLabel(-3, 1), "-#3");
});

test("flipped board reverses mate sign", () => {
  assert.equal(formatMateLabel(3, -1), "-#3");
  assert.equal(formatMateLabel(-2, -1), "#2");
});

test("handles checkmate on board and unexpected engine values", () => {
  assert.equal(formatMateLabel(0, 1), "#");
  assert.equal(formatMateLabel(null), "");
  assert.equal(formatMateLabel("not-a-number"), "");
});
