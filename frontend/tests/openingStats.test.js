import { test } from 'node:test';
import assert from 'node:assert/strict';
import { formatWinPercent, gamesLabel } from '../src/openingStatsModel.js';

test('formatWinPercent не превращает отсутствие данных в 0%', () => {
  assert.equal(formatWinPercent(null), '—');
  assert.equal(formatWinPercent(undefined), '—');
  assert.equal(formatWinPercent(''), '—');
  assert.equal(formatWinPercent('   '), '—');
  assert.equal(formatWinPercent('n/a'), '—');
  assert.equal(formatWinPercent(0), '0%');
  assert.equal(formatWinPercent('33.3'), '33,3%');
  assert.equal(formatWinPercent(50), '50%');
});

test('gamesLabel склоняет партии по числу', () => {
  assert.equal(gamesLabel(0), '0 партий');
  assert.equal(gamesLabel(1), '1 партия');
  assert.equal(gamesLabel(2), '2 партии');
  assert.equal(gamesLabel(5), '5 партий');
  assert.equal(gamesLabel(11), '11 партий');
  assert.equal(gamesLabel(12), '12 партий');
  assert.equal(gamesLabel(14), '14 партий');
  assert.equal(gamesLabel(21), '21 партия');
  assert.equal(gamesLabel(22), '22 партии');
  assert.equal(gamesLabel(101), '101 партия');
});
