import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  CLOCK_PRESETS,
  formatClock,
  afterMove,
  initialRemaining,
  isLowTime,
  tickRemaining,
} from '../src/clockModel.js';
import { createClockStore } from '../src/useGameClock.js';

test('formatClock prints mm:ss and never goes negative', () => {
  assert.equal(formatClock(0), '0:00');
  assert.equal(formatClock(59.2), '1:00');
  assert.equal(formatClock(180), '3:00');
  assert.equal(formatClock(65), '1:05');
  assert.equal(formatClock(-3), '0:00');
});

test('initialRemaining gives both sides the base time', () => {
  const preset = CLOCK_PRESETS.find((item) => item.label === '3+2');
  assert.deepEqual(initialRemaining(preset), { player: 180, ai: 180 });
});

test('tickRemaining spends the active side only and reports the flag', () => {
  const first = tickRemaining({ player: 10, ai: 20 }, 'player');
  assert.deepEqual(first.remaining, { player: 9.75, ai: 20 });
  assert.equal(first.flagged, false);

  const last = tickRemaining({ player: 0.25, ai: 20 }, 'player');
  assert.deepEqual(last.remaining, { player: 0, ai: 20 });
  assert.equal(last.flagged, true);

  // Ноль не уходит в минус при повторном тике.
  const repeat = tickRemaining(last.remaining, 'player');
  assert.equal(repeat.remaining.player, 0);
  assert.equal(repeat.flagged, true);
});

test('afterMove adds the increment and hands the turn over', () => {
  const next = afterMove({ player: 100, ai: 100 }, 'player', 2);
  assert.deepEqual(next.remaining, { player: 102, ai: 100 });
  assert.equal(next.activeSide, 'ai');

  const back = afterMove(next.remaining, 'ai', 2);
  assert.deepEqual(back.remaining, { player: 102, ai: 102 });
  assert.equal(back.activeSide, 'player');
});

test('isLowTime marks running low but not a zero or comfortable clock', () => {
  assert.equal(isLowTime(29.9), true);
  assert.equal(isLowTime(30), false);
  assert.equal(isLowTime(0), false);
  assert.equal(isLowTime(600), false);
});

const preset3plus2 = CLOCK_PRESETS.find((item) => item.label === '3+2');

test('clock store ticks only the active side and can be suspended', () => {
  const store = createClockStore(preset3plus2);
  store.onMove('player');
  assert.equal(store.getSnapshot().activeSide, 'ai');
  assert.equal(store.getSnapshot().started, true);
  assert.equal(store.getSnapshot().remaining.player, 182);

  const before = store.getSnapshot().remaining.ai;
  store.tick();
  assert.equal(store.getSnapshot().remaining.ai, before - 0.25);
  assert.equal(store.getSnapshot().remaining.player, 182);

  // Просмотр истории останавливает отсчёт, возврат - продолжает.
  store.suspend('view');
  store.tick();
  assert.equal(store.getSnapshot().remaining.ai, before - 0.25);
  store.resume('view');
  store.tick();
  assert.equal(store.getSnapshot().remaining.ai, before - 0.5);

  store.dispose();
});

test('clock store flags once and reset clears the flag', () => {
  const store = createClockStore(preset3plus2);
  const flags = [];
  store.setFlagHandler((side) => flags.push(side));
  store.onMove('player');

  // Ход бесконечно долго: время Maia кончилось.
  for (let i = 0; i < 1000; i += 1) store.tick();
  assert.deepEqual(flags, ['ai']);
  assert.equal(store.getSnapshot().remaining.ai, 0);

  // Повторные тики после флага ничего не делают.
  store.tick();
  assert.deepEqual(flags, ['ai']);

  store.reset('player');
  const snapshot = store.getSnapshot();
  assert.deepEqual(snapshot.remaining, { player: 180, ai: 180 });
  assert.equal(snapshot.started, false);

  store.dispose();
});

test('clock store without time does not start', () => {
  const store = createClockStore(CLOCK_PRESETS[0]);
  store.onMove('player');
  assert.equal(store.getSnapshot().started, false);
  store.tick();
  assert.deepEqual(store.getSnapshot().remaining, { player: 0, ai: 0 });
  store.dispose();
});
