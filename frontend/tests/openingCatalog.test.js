import { test } from "node:test";
import assert from "node:assert/strict";
import {
  ECO_VOLUMES,
  OTHER_VOLUME,
  buildOpeningCatalog,
  capGroups,
  ecoVolume,
  enterCatalogTarget,
  groupByVolume,
  highlightParts,
  normalizeQuery,
  searchOpeningLines,
  splitNotation,
  stepCatalogActive,
} from "../src/openingCatalog.js";

// Токен нотации без подсветки: кусок подсветки всегда один - весь токен.
const token = (text, kind = "move") => ({ text, kind, parts: [{ text, hit: false }] });

const opening = (over = {}) => ({
  eco: "A00",
  name: "Amar Opening",
  name_ru: "Австралийская защита",
  pgn: "1. Nh3",
  moves: ["g1h3"],
  ...over,
});

test("ecoVolume maps ECO letters to encyclopedia volumes", () => {
  assert.equal(ecoVolume("A40").letter, "A");
  assert.equal(ecoVolume("b12").letter, "B");
  assert.equal(ecoVolume("C50").title, "Открытые дебюты");
  assert.equal(ecoVolume("").letter, OTHER_VOLUME.letter);
  assert.equal(ecoVolume(null).letter, OTHER_VOLUME.letter);
  assert.equal(ECO_VOLUMES.length, 5);
});

test("buildOpeningCatalog keeps the shortest line per family and all distinct lines", () => {
  const catalog = buildOpeningCatalog([
    opening({ name: "Sicilian: Najdorf", name_ru: "Сицилианская: Найдорф", eco: "B90", pgn: "1. e4 c5 2. Nf3 d6 3. d4", moves: [1, 2, 3, 4, 5, 6] }),
    opening({ name: "Sicilian", name_ru: "Сицилианская защита", eco: "B20", pgn: "1. e4 c5", moves: [1, 2] }),
    opening({ name: "Sicilian", name_ru: "Сицилианская защита (дубль)", eco: "B20", pgn: "1. e4 c5 2. Nf3", moves: [1, 2, 3] }),
    opening({ name: "Sicilian", name_ru: "Сицилианская защита (точный дубль)", eco: "B20", pgn: "1. e4 c5", moves: [1, 2] }),
    opening({ name: "", name_ru: "Без названия" }),
  ]);

  assert.equal(catalog.families.length, 1);
  assert.equal(catalog.families[0].pgn, "1. e4 c5");
  // У одного названия бывают разные линии: поиску доступны обе, но точный
  // дубль (то же название и те же ходы) схлопывается.
  assert.equal(catalog.lines.length, 3);
  assert.equal(catalog.totalLines, 3);
  // Сортировка по русскому названию.
  assert.ok(catalog.lines[0].name_ru.localeCompare(catalog.lines[1].name_ru, "ru") <= 0);
});

test("buildOpeningCatalog tolerates bad input", () => {
  assert.deepEqual(buildOpeningCatalog(null), { families: [], lines: [], totalLines: 0 });
  assert.deepEqual(buildOpeningCatalog([]), { families: [], lines: [], totalLines: 0 });
});

test("groupByVolume orders A..E, then others, and hides empty volumes", () => {
  const groups = groupByVolume([
    opening({ eco: "E60", name_ru: "Староиндийская защита" }),
    opening({ eco: "A40", name_ru: "Голландская защита" }),
    opening({ eco: "B20", name_ru: "Сицилианская защита" }),
    opening({ eco: "", name_ru: "Без кода" }),
    opening({ eco: "A15", name_ru: "Английское начало" }),
  ]);

  assert.deepEqual(
    groups.map((group) => group.letter),
    ["A", "B", "E", OTHER_VOLUME.letter],
  );
  assert.deepEqual(
    groups[0].items.map((item) => item.name_ru),
    ["Английское начало", "Голландская защита"],
  );
  assert.equal(groups[0].title, "Фланговые дебюты");
  assert.equal(groups[0].items.length, 2);
});

test("searchOpeningLines searches names, ECO and moves", () => {
  const lines = [
    opening({ eco: "B20", name: "Sicilian Defense", name_ru: "Сицилианская защита", pgn: "1. e4 c5" }),
    opening({ eco: "D00", name: "Queen's Pawn", name_ru: "Атака амазонки", pgn: "1. d4 d5 2. Qd3" }),
    opening({ eco: "C20", name: "King's Pawn", name_ru: "Атака «Бонгклауд»", pgn: "1. e4 e5 2. Ke2" }),
  ];

  assert.equal(searchOpeningLines(lines, "  "), null);
  assert.equal(searchOpeningLines(lines, ""), null);

  const byName = searchOpeningLines(lines, "сицил");
  assert.equal(byName.total, 1);
  assert.equal(byName.groups[0].letter, "B");
  assert.equal(byName.shown, 1);

  const byEco = searchOpeningLines(lines, "d00");
  assert.equal(byEco.total, 1);
  assert.equal(byEco.groups[0].letter, "D");

  const byMoves = searchOpeningLines(lines, "1. e4");
  assert.equal(byMoves.total, 2);
  assert.deepEqual(byMoves.groups.map((group) => group.letter), ["B", "C"]);
});

test("searchOpeningLines caps results evenly across volumes", () => {
  const lines = [
    ...Array.from({ length: 10 }, (_, i) => opening({ eco: `A1${i % 10}`, name: `Alpha e4 ${i}`, name_ru: `Альфа e4 ${i}` })),
    ...Array.from({ length: 10 }, (_, i) => opening({ eco: `C5${i % 10}`, name: `Ce4 ${i}`, name_ru: `Це4 ${i}` })),
  ];

  const found = searchOpeningLines(lines, "e4", 4);
  assert.equal(found.total, 20);
  assert.equal(found.shown, 4);
  // По две строки из каждого тома - ни один раздел не пропал.
  assert.deepEqual(found.groups.map((group) => group.items.length), [2, 2]);
  // А в заголовках томов остаётся полное число совпадений.
  assert.deepEqual(found.groups.map((group) => group.total), [10, 10]);
});

test("capGroups keeps everything when the limit is larger than the result", () => {
  const groups = groupByVolume([
    opening({ eco: "A00", name_ru: "Один" }),
    opening({ eco: "C00", name_ru: "Два" }),
  ]);
  const capped = capGroups(groups, 60);
  assert.equal(capped.shown, 2);
  assert.equal(capped.groups.length, 2);
  assert.equal(capGroups([], 60).shown, 0);
});

test("splitNotation separates move numbers from moves", () => {
  assert.deepEqual(splitNotation("1. e4 c5 2. Nf3"), [
    token("1.", "number"),
    token("e4"),
    token("c5"),
    token("2.", "number"),
    token("Nf3"),
  ]);
  assert.deepEqual(splitNotation(""), []);
  assert.deepEqual(splitNotation(null), []);
  assert.deepEqual(splitNotation("   1.  d4   Na6  "), [
    token("1.", "number"),
    token("d4"),
    token("Na6"),
  ]);
});

test("splitNotation highlights matches inside tokens, including multi-word queries", () => {
  const byMove = splitNotation("1. e4 c5 2. Nf3", "nf");
  assert.deepEqual(byMove[4].parts, [
    { text: "Nf", hit: true },
    { text: "3", hit: false },
  ]);

  // Запрос из двух ходов матчит строку целиком - подсвечиваются оба токена.
  const byPair = splitNotation("1. e4 c5 2. Nf3", "e4 c5");
  assert.deepEqual(byPair[1].parts, [{ text: "e4", hit: true }]);
  assert.deepEqual(byPair[2].parts, [{ text: "c5", hit: true }]);
  assert.deepEqual(byPair[0].parts, [{ text: "1.", hit: false }]);

  // Запрос с номером хода подсвечивает и номер, и сам ход.
  const byNumber = splitNotation("1. e4 c5", "1. e4");
  assert.deepEqual(byNumber[0].parts, [{ text: "1.", hit: true }]);
  assert.deepEqual(byNumber[1].parts, [{ text: "e4", hit: true }]);
});

test("stepCatalogActive walks the list and clamps at the edges", () => {
  assert.equal(stepCatalogActive(-1, "ArrowDown", 5), 0);
  assert.equal(stepCatalogActive(0, "ArrowDown", 5), 1);
  assert.equal(stepCatalogActive(4, "ArrowDown", 5), 4);
  assert.equal(stepCatalogActive(-1, "ArrowUp", 5), 4);
  assert.equal(stepCatalogActive(4, "ArrowUp", 5), 3);
  assert.equal(stepCatalogActive(0, "ArrowUp", 5), 0);
  // Пустой список и мусорное состояние не ломают навигацию.
  assert.equal(stepCatalogActive(-1, "ArrowDown", 0), -1);
  assert.equal(stepCatalogActive(9, "ArrowDown", 3), 0);
  assert.equal(stepCatalogActive(1, "Enter", 5), 1);
});

test("enterCatalogTarget prefers the active row and accepts a single match", () => {
  const items = [{ name: "a" }, { name: "b" }];
  assert.equal(enterCatalogTarget(items, 1), items[1]);
  assert.equal(enterCatalogTarget(items, -1), null);
  assert.equal(enterCatalogTarget(items.slice(0, 1), -1), items[0]);
  assert.equal(enterCatalogTarget([], -1), null);
  assert.equal(enterCatalogTarget(null, 0), null);
});

test("highlightParts marks every match regardless of case", () => {
  assert.deepEqual(highlightParts("Сицилианская защита", "сиц"), [
    { text: "Сиц", hit: true },
    { text: "илианская защита", hit: false },
  ]);
  assert.deepEqual(highlightParts("A40 A40", "a40"), [
    { text: "A40", hit: true },
    { text: " ", hit: false },
    { text: "A40", hit: true },
  ]);
  // Пустой запрос или пустой текст - без подсветки.
  assert.deepEqual(highlightParts("e4 c5", ""), [{ text: "e4 c5", hit: false }]);
  assert.deepEqual(highlightParts("", "e4"), []);
  // Ничего не найдено - строка целиком.
  assert.deepEqual(highlightParts("e4 c5", "zzz"), [{ text: "e4 c5", hit: false }]);
});

test("normalizeQuery trims and lowercases", () => {
  assert.equal(normalizeQuery("  Сиц "), "сиц");
  assert.equal(normalizeQuery(null), "");
});

test("normalizeQuery folds a Cyrillic ECO code to Latin", () => {
  assert.equal(normalizeQuery("А40"), "a40");
  assert.equal(normalizeQuery("е60"), "e60");
  // Обычный текст с цифрами не трогаем.
  assert.equal(normalizeQuery("Атака 4"), "атака 4");
});

test("searchOpeningLines finds an ECO typed on the Russian layout", () => {
  const lines = [opening({ eco: "A40", name: "English Defense", name_ru: "Английская защита" })];
  const found = searchOpeningLines(lines, "А40");
  assert.equal(found.total, 1);
  assert.equal(found.groups[0].letter, "A");
});
