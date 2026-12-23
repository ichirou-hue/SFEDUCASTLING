import { test } from 'node:test';
import assert from 'node:assert/strict';
import { buildPgn } from '../src/pgn.js';

const tagOrder = (text) => [...text.matchAll(/^\[(\w+)/gm)].map((match) => match[1]);
const bodyLines = (text) => text.split('\n\n')[1].split('\n');

test('buildPgn keeps the Seven Tag Roster order first', () => {
  const text = buildPgn({
    headers: { Result: '1-0', Black: 'Петров', White: 'Иванов', Event: 'SFEDUCASTLING' },
    sanMoves: ['e4'],
    result: '1-0',
  });
  assert.deepEqual(tagOrder(text).slice(0, 7), [
    'Event', 'Site', 'Date', 'Round', 'White', 'Black', 'Result',
  ]);
  assert.match(text, /^\[Event "SFEDUCASTLING"\]$/m);
  assert.match(text, /^\[White "Иванов"\]$/m);
  assert.match(text, /^\[Result "1-0"\]$/m);
});

test('buildPgn prints empty header values as question marks', () => {
  const text = buildPgn({ headers: { Event: '' }, sanMoves: ['e4'], result: '' });
  assert.match(text, /^\[Event "\?"\]$/m);
  assert.match(text, /^\[Site "\?"\]$/m);
  assert.match(text, /^\[Date "\?"\]$/m);
  assert.match(text, /^\[Round "\?"\]$/m);
  assert.match(text, /^\[White "\?"\]$/m);
  assert.match(text, /^\[Black "\?"\]$/m);
  // Пустой результат - незавершённая партия, поэтому "*", а не "?".
  assert.match(text, /^\[Result "\*"\]$/m);
  assert.ok(text.endsWith('1. e4 *'));
});

test('buildPgn keeps headers and result for an empty move list', () => {
  const text = buildPgn({ headers: { White: 'Иванов', Black: 'Петров' }, sanMoves: [], result: '1/2-1/2' });
  assert.deepEqual(tagOrder(text), [
    'Event', 'Site', 'Date', 'Round', 'White', 'Black', 'Result',
  ]);
  assert.equal(text.split('\n\n')[1], '1/2-1/2');
});

test('buildPgn writes cyrillic player names without escaping', () => {
  const text = buildPgn({
    headers: { White: 'Максим Смирнов', Black: 'Анна Ёлкина' },
    sanMoves: ['d4', 'd5'],
    result: '*',
  });
  assert.match(text, /^\[White "Максим Смирнов"\]$/m);
  assert.match(text, /^\[Black "Анна Ёлкина"\]$/m);
});

test('buildPgn numbers moves by pairs and ends with the result', () => {
  const text = buildPgn({
    headers: { Event: 'SFEDUCASTLING', White: 'White', Black: 'Black', Result: '1-0' },
    sanMoves: ['e4', 'e5', 'Nf3', 'Nc6', 'Bb5'],
  });
  assert.equal(text.split('\n\n')[1], '1. e4 e5 2. Nf3 Nc6 3. Bb5 1-0');
});

test('buildPgn breaks the body every ten plies', () => {
  const sanMoves = Array.from({ length: 14 }, (_, index) => `m${index + 1}`);
  const lines = bodyLines(buildPgn({ headers: {}, sanMoves, result: '*' }));
  assert.equal(lines.length, 2);
  assert.equal(lines[0], '1. m1 m2 2. m3 m4 3. m5 m6 4. m7 m8 5. m9 m10');
  assert.equal(lines[1], '6. m11 m12 7. m13 m14 *');
});

test('buildPgn appends extra headers after the Seven Tag Roster', () => {
  const text = buildPgn({
    headers: { Event: 'SFEDUCASTLING', ECO: 'B90', FEN: '' },
    sanMoves: ['e4'],
    result: '*',
  });
  const tags = tagOrder(text);
  assert.equal(tags[7], 'ECO');
  // Пустой необязательный заголовок в вывод не попадает.
  assert.equal(tags.includes('FEN'), false);
});
test('buildPgn numbers from startFen when white is to move', () => {
  const pgn = buildPgn({
    headers: {},
    sanMoves: ['e4', 'e5', 'Nf3'],
    startFen: 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 12',
  });
  const body = pgn.split('\n\n')[1];
  assert.equal(body, '12. e4 e5 13. Nf3 *');
});

test('buildPgn numbers from startFen when black is to move', () => {
  const pgn = buildPgn({
    headers: {},
    sanMoves: ['Kb1', 'Ka2', 'Kb2', 'Ka3'],
    startFen: '8/8/8/8/8/8/4K3/6Rk b - - 12 20',
  });
  const body = pgn.split('\n\n')[1];
  // Чёрные завершают 20-й ход, белые начинают 21-й: "20..." и "21.".
  assert.equal(body, '20... Kb1 21. Ka2 Kb2 22. Ka3 *');
});

test('buildPgn keeps default numbering without startFen', () => {
  const pgn = buildPgn({ headers: {}, sanMoves: ['e4', 'e5'] });
  assert.equal(pgn.split('\n\n')[1], '1. e4 e5 *');
});

test('buildPgn adds SetUp and FEN only for non-standard start', () => {
  const custom = buildPgn({
    headers: {},
    sanMoves: ['Ka2'],
    startFen: '8/8/8/8/8/8/4K3/6Rk b - - 12 20',
  });
  assert.match(custom, /\[SetUp "1"\]/);
  assert.match(custom, /\[FEN "8\/8\/8\/8\/8\/8\/4K3\/6Rk b - - 12 20"\]/);

  const standard = buildPgn({
    headers: {},
    sanMoves: ['e4'],
    startFen: 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1',
  });
  assert.doesNotMatch(standard, /\[SetUp/);
  assert.doesNotMatch(standard, /\[FEN/);
});
