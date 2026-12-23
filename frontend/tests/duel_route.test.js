import test from "node:test";
import assert from "node:assert/strict";
import {
  duelFormatFromSearch,
  duelInviteUrl,
  duelResultModel,
  duelRoomCodeFromHash,
  formatClock,
  isDuelSearch,
  normalizeDuelCode,
  opponentRole,
  penaltyRoundRows,
  searchForParty,
  searchWithDuel,
  seriesTrack,
} from "../src/duelRoute.js";

test("duel submode and format come from the query string", () => {
  assert.equal(isDuelSearch(""), false);
  assert.equal(isDuelSearch("?mode=human"), false);
  assert.equal(isDuelSearch("?mode=human&duel=series"), true);
  assert.equal(isDuelSearch("?mode=human&duel=penalty"), true);
  assert.equal(isDuelSearch("?mode=human&duel=other"), false);
  assert.equal(duelFormatFromSearch(""), "series");
  assert.equal(duelFormatFromSearch("?mode=human&duel=penalty"), "penalty");
});

test("search helpers keep the human mode and switch duel param", () => {
  assert.equal(searchWithDuel("?mode=human", "series"), "?mode=human&duel=series");
  assert.equal(searchWithDuel("?mode=human&duel=series", "penalty"), "?mode=human&duel=penalty");
  assert.equal(searchForParty("?mode=human&duel=penalty"), "?mode=human");
  assert.equal(searchForParty("?duel=series&mode=human&x=1"), "?mode=human&x=1");
});

test("duel room code is parsed from the dedicated hash only", () => {
  assert.equal(duelRoomCodeFromHash("#duel/ab12c"), "AB12C");
  assert.equal(duelRoomCodeFromHash("#pvp/ABCDE"), "");
  assert.equal(duelRoomCodeFromHash("#duel/TOOLONG"), "");
  assert.equal(duelRoomCodeFromHash(""), "");
});

test("invite link and code input normalize pasted text to five characters", () => {
  assert.equal(
    duelInviteUrl("https://gigachess.ru", "penalty", "d7k2m"),
    "https://gigachess.ru/play?mode=human&duel=penalty#duel/D7K2M",
  );
  assert.equal(
    duelInviteUrl("https://gigachess.ru", "unknown", "abcde"),
    "https://gigachess.ru/play?mode=human&duel=series#duel/ABCDE",
  );
  assert.equal(normalizeDuelCode("https://gigachess.ru/play?mode=human&duel=series#duel/abcde"), "ABCDE");
  assert.equal(normalizeDuelCode("  d7 k2m "), "D7K2M");
  assert.equal(normalizeDuelCode("abc"), "ABC");
});

test("clock formatting rounds up and never goes negative", () => {
  assert.equal(formatClock(0), "0:00");
  assert.equal(formatClock(-5), "0:00");
  assert.equal(formatClock(59.2), "1:00");
  assert.equal(formatClock(600), "10:00");
  assert.equal(formatClock(59), "0:59");
});

test("result model maps winner role to win/loss/draw and resignation context", () => {
  const base = { reason: "series_complete", winner_role: "host", winner_user_id: 1, score: { host: 7, guest: 6 } };
  assert.equal(duelResultModel(base, "host", 1).outcome, "win");
  assert.equal(duelResultModel(base, "host", 1).title, "Победа!");
  assert.equal(duelResultModel(base, "guest", 2).outcome, "loss");
  assert.equal(duelResultModel(base, "guest", 2).title, "Поражение");
  const draw = { ...base, winner_role: null, winner_user_id: null, reason: "time" };
  assert.equal(duelResultModel(draw, "host", 1).outcome, "draw");
  assert.equal(duelResultModel(draw, "host", 1).title, "Ничья");
  const resigned = { ...base, reason: "resignation", by_user_id: 2 };
  assert.equal(duelResultModel(resigned, "host", 1).reasonText, "Соперник сдался");
  assert.equal(duelResultModel(resigned, "host", 2).reasonText, "Вы сдались");
  assert.equal(opponentRole("host"), "guest");
  assert.equal(opponentRole("guest"), "host");
});

test("series track renders ten cells and pads missing results", () => {
  assert.deepEqual(seriesTrack({ results: [true, false] }), [true, false, null, null, null, null, null, null, null, null]);
  assert.deepEqual(seriesTrack({}), [null, null, null, null, null, null, null, null, null, null]);
});

test("penalty strip merges history with the current round without duplicates", () => {
  const round = {
    number: 2,
    sudden_death: false,
    outcomes: { host: false, guest: null },
    history: [{ round: 1, sudden_death: false, host: true, guest: false }],
  };
  assert.deepEqual(penaltyRoundRows(round), [
    { round: 1, sudden_death: false, host: true, guest: false, current: false },
    { round: 2, sudden_death: false, host: false, guest: null, current: true },
  ]);
  const finished = {
    number: 1,
    sudden_death: false,
    outcomes: { host: true, guest: false },
    history: [{ round: 1, sudden_death: false, host: true, guest: false }],
  };
  assert.equal(penaltyRoundRows(finished).length, 1);
  assert.equal(penaltyRoundRows(null).length, 0);
});
