import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  START_FEN,
  explorerSourceNote,
  formatGames,
  lineNotation,
  movePercents,
  openingTitle,
  topContinuation,
} from '../src/openingExplorerModel.js';

test('movePercents normalises W/D/B into shares', () => {
  const shares = movePercents({ white: 50, draws: 30, black: 20 });
  assert.equal(shares.white, 50);
  assert.equal(shares.draws, 30);
  assert.equal(shares.black, 20);
  assert.equal(shares.total, 100);
  assert.equal(movePercents({ white: 0, draws: 0, black: 0 }), null);
  assert.equal(movePercents(null), null);
});

test('formatGames hides zero and formats thousands', () => {
  assert.equal(formatGames(0), '');
  assert.equal(formatGames(null), '');
  assert.ok(formatGames(1234).replace(/\s/g, ' ').includes('1'));
});

test('openingTitle prefers the Russian name', () => {
  assert.equal(
    openingTitle({ name: 'Sicilian Defense', name_ru: 'Сицилианская защита' }),
    'Сицилианская защита',
  );
  assert.equal(openingTitle({ name: 'Sicilian Defense' }), 'Sicilian Defense');
  assert.equal(openingTitle(null), '');
});

test('explorerSourceNote explains fallbacks', () => {
  assert.equal(explorerSourceNote({ stats_available: true, moves: [] }), '');
  assert.match(explorerSourceNote({ stats_available: false, moves: [{}] }), /базы ECO/);
  assert.match(explorerSourceNote({ stats_available: false, moves: [] }), /нет/);
  assert.equal(explorerSourceNote(null), '');
});

test('lineNotation joins moves and START_FEN is the initial position', () => {
  assert.equal(lineNotation([{ san: 'e4' }, { san: 'c5' }]), 'e4 c5');
  assert.equal(lineNotation([]), '');
  assert.ok(START_FEN.startsWith('rnbqkbnr/pppppppp'));
});

test('topContinuation prefers top_move over moves[0]', () => {
  const top = topContinuation({
    top_move: { uci: 'e2e4', san: 'e4', name: 'King Pawn', name_ru: 'Ход королевской пешкой' },
    top_line: ['e4', 'e5', 'Nf3'],
    moves: [{ uci: 'd2d4', san: 'd4' }],
  });
  assert.equal(top.san, 'e4');
  assert.equal(top.name, 'Ход королевской пешкой');
  assert.deepEqual(top.line, ['e4', 'e5', 'Nf3']);
  assert.equal(top.move.uci, 'e2e4');
});

test('topContinuation falls back to moves[0]', () => {
  const top = topContinuation({ moves: [{ uci: 'c7c5', san: 'c5', name: 'Sicilian' }] });
  assert.equal(top.san, 'c5');
  assert.equal(top.name, 'Sicilian');
  assert.deepEqual(top.line, []);
});

test('topContinuation returns null when there is no move', () => {
  assert.equal(topContinuation(null), null);
  assert.equal(topContinuation({}), null);
  assert.equal(topContinuation({ moves: [] }), null);
  assert.equal(topContinuation({ top_move: { uci: 'e2e4' } }), null);
});

test('topContinuation filters empty entries from top_line', () => {
  const top = topContinuation({
    top_move: { san: 'e4' },
    top_line: ['e4', '', null, 'e5', undefined],
  });
  assert.deepEqual(top.line, ['e4', 'e5']);
});
