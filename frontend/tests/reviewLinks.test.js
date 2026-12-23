import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const read = (path) => readFileSync(new URL(path, import.meta.url), "utf8");

test("chessboard review links fall back to the history tab instead of /review", () => {
  const source = read("../src/components/Chessboard.jsx");
  assert.equal(source.includes('"/review"'), false);
  assert.ok(
    (source.match(/\/mistakes\?tab=history/g) || []).length >= 2,
    "both game-over and controls review links should fall back to /mistakes?tab=history",
  );
});

test("sidebar exposes the merged «Разбор партий» item", () => {
  const source = read("../src/components/Sidebar.jsx");
  assert.match(source, /to="\/mistakes"/);
  assert.match(source, /Разбор партий/);
  assert.equal(source.includes("Мои ошибки"), false);
});
