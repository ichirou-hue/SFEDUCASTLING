import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  coachPositionKey,
  continuationRows,
  deviationMoveLabel,
  deviationNotice,
  halfMovesWord,
  mainLineInfo,
  moveTheoryTag,
  openingSummaryMessage,
  openingTitle,
  theoryByPly,
  theoryProgressLabel,
} from '../src/reviewOpening.js';

const layer = {
  available: true,
  opening: { eco: 'C60', name: 'Ruy Lopez', name_ru: 'Испанская партия' },
  theory_plies: 5,
  in_book: false,
  summary: 'Испанская партия (C60). Отклонение.',
  deviation: {
    ply: 6,
    expected_uci: 'a7a6',
    expected_san: 'a6',
    alternatives: [
      { uci: 'a7a6', san: 'a6', games: 120, share: 72.3, white_percent: 40, draw_percent: 30, black_percent: 30 },
      { uci: 'g8f6', san: 'Nf6', games: 46, share: 27.7, white_percent: null, draw_percent: null, black_percent: null },
    ],
  },
  plies: [
    { ply: 1, san: 'e4', in_book: true, is_deviation: false, fen_before: 'fen1' },
    { ply: 6, san: 'Qf6', in_book: false, is_deviation: true, fen_before: 'fen6' },
    { ply: 7, san: 'd4', in_book: false, is_deviation: false, fen_before: 'fen7' },
  ],
};

test('theoryByPly indexes entries by ply number', () => {
  const map = theoryByPly(layer);
  assert.equal(map.get(1).san, 'e4');
  assert.equal(map.get(6).is_deviation, true);
  assert.equal(theoryByPly(null).size, 0);
  assert.equal(theoryByPly({ available: false, plies: layer.plies }).size, 0);
});

test('moveTheoryTag labels theory, deviation and out-of-book moves', () => {
  assert.deepEqual(moveTheoryTag(layer.plies[0]), { kind: 'theory', label: 'Теория' });
  assert.deepEqual(moveTheoryTag(layer.plies[1]), { kind: 'deviation', label: '≠ Теория' });
  assert.deepEqual(moveTheoryTag(layer.plies[2]), { kind: 'beyond', label: 'Вне книги' });
  assert.equal(moveTheoryTag(null), null);
});

test('deviationNotice shows the expected move softly', () => {
  assert.equal(deviationNotice(layer), 'Ожидался ход: a6');
  assert.equal(deviationNotice({ ...layer, deviation: null }), '');
  assert.equal(deviationNotice({ ...layer, available: false }), '');
});

test('continuationRows formats shares and marks the expected move', () => {
  const rows = continuationRows(layer.deviation);
  assert.equal(rows.length, 2);
  assert.equal(rows[0].share, '72.3%');
  assert.equal(rows[0].white, '40%');
  assert.equal(rows[0].expected, true);
  assert.equal(rows[1].draw, '—');
  assert.equal(rows[1].expected, false);
  assert.deepEqual(continuationRows(null), []);
});

test('coachPositionKey uses opening eco and fen before the move', () => {
  assert.equal(coachPositionKey(layer, layer.plies[0]), 'C60|fen1');
  assert.equal(coachPositionKey({}, layer.plies[0]), '?|fen1');
  assert.equal(coachPositionKey(layer, {}), null);
});

test('openingTitle and summary message prefer Russian name', () => {
  assert.equal(openingTitle(layer), 'Испанская партия · C60');
  assert.equal(openingTitle({ opening: { eco: 'C60', name: 'Ruy Lopez' } }), 'Ruy Lopez · C60');
  assert.equal(openingTitle({ opening: null }), '');
  assert.equal(openingSummaryMessage(layer), layer.summary);
  assert.equal(openingSummaryMessage({ error: 'База знаний не загружена' }), 'База знаний не загружена');
  assert.equal(openingSummaryMessage({ notice: 'Партия начата не со стандартной позиции' }), 'Партия начата не со стандартной позиции');
  assert.equal(openingSummaryMessage(null), '');
});

test('deviationMoveLabel formats white and black moves', () => {
  assert.equal(deviationMoveLabel({ side: 'b', move_no: 3, san: 'd6' }), '3... d6');
  assert.equal(deviationMoveLabel({ side: 'w', move_no: 4, san: 'Bc4' }), '4. Bc4');
  assert.equal(deviationMoveLabel(null), '');
});

test('halfMovesWord uses Russian plural forms', () => {
  assert.equal(halfMovesWord(1), 'полуход');
  assert.equal(halfMovesWord(2), 'полухода');
  assert.equal(halfMovesWord(5), 'полуходов');
  assert.equal(halfMovesWord(11), 'полуходов');
  assert.equal(halfMovesWord(21), 'полуход');
  assert.equal(theoryProgressLabel(layer, 10), '5 из 10 полуходов по теории');
});

test('mainLineInfo formats curated main line meta', () => {
  assert.equal(mainLineInfo(layer), null);
  const info = mainLineInfo({
    opening: {
      main_line: {
        pgn: '1. e4 e5 2. Nf3 Nc6 3. Bc4',
        name_ru: 'Итальянская партия: Классический вариант',
        masters_games: 3280,
        eval_cp: -72,
      },
    },
  });
  assert.equal(info.pgn, '1. e4 e5 2. Nf3 Nc6 3. Bc4');
  assert.equal(info.name, 'Итальянская партия: Классический вариант');
  assert.match(info.meta, /3\s?280 партий мастеров/);
  assert.match(info.meta, /−0\.7/);

  const noGames = mainLineInfo({
    opening: { main_line: { pgn: '1. d4', masters_games: 0, eval_cp: 20 } },
  });
  assert.ok(!noGames.meta.includes('0 партий'));
  assert.match(noGames.meta, /\+0\.2/);
});

test('theoryProgressLabel counts theory plies against the game length', () => {
  assert.equal(theoryProgressLabel(layer, 10), '5 из 10 полуходов по теории');
  assert.equal(theoryProgressLabel(layer, 0), '');
  assert.equal(theoryProgressLabel({ available: false }, 10), '');
});
