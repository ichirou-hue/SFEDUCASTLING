import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  emptyFilterMessage,
  modeLabel,
  normalizeStatistics,
  periodLabel,
  statisticsQuery,
} from '../src/profileStatisticsModel.js';

test('normalizeStatistics переживает пустой и неполный ответ API', () => {
  for (const raw of [null, undefined, {}, 'oops', { accuracy: null }, { accuracy: [null] }]) {
    const data = normalizeStatistics(raw);
    assert.equal(data.games, 0);
    assert.equal(data.win_percent, null);
    assert.equal(data.rating, null);
    assert.deepEqual(data.pending, []);
    assert.deepEqual(data.by_mode, { maia3: 0, pvp: 0, tournament: 0 });
    assert.equal(data.accuracy.length, 4);
    assert.deepEqual(
      data.accuracy.map((row) => row.key),
      ['opening', 'middlegame', 'endgame', 'overall'],
    );
    assert.equal(data.accuracy[0].percent, null);
    assert.equal(data.accuracy[0].moves, 0);
  }
});

test('normalizeStatistics достраивает пропущенные этапы точности', () => {
  const data = normalizeStatistics({
    accuracy: [{ key: 'opening', title: 'Дебют', moves: 2, percent: null, best: null }],
  });
  assert.deepEqual(
    data.accuracy.map((row) => row.key),
    ['opening', 'middlegame', 'endgame', 'overall'],
  );
  assert.equal(data.accuracy[0].moves, 2);
  assert.equal(data.accuracy[1].moves, 0);
  assert.equal(data.accuracy[3].title, 'Вся партия');
  assert.equal(data.accuracy[3].percent, null);
  assert.equal(data.accuracy[3].minimum, 20);
});

test('normalizeStatistics приводит поля и отбрасывает мусор в pending', () => {
  const data = normalizeStatistics({
    games: '3',
    wins: 1,
    losses: '2',
    draws: null,
    by_mode: { maia3: '3', pvp: 1, tournament: -1, unknown: 9 },
    win_percent: '33.3',
    moves: 61,
    analyzed: 2,
    brilliant: 4,
    pending: [
      { mode: 'maia3', number: '12' },
      { mode: '', number: 5 },
      { mode: 'pvp', number: 'oops' },
      { mode: 'pvp', number: null },
      { mode: 'pvp', number: '' },
      { mode: 'pvp', number: true },
      { mode: 'pvp', number: 1.5 },
      { mode: 'pvp', number: -2 },
      null,
    ],
    records: { streak: 1, fastest_mate: 32, best_bot: '900' },
    accuracy: [
      { key: 'opening', title: 'Дебют', moves: '10', percent: '74.2', best: '85.2', minimum: 8 },
      { key: 'overall', percent: null, moves: 24 },
    ],
    rating: 500,
    peak: 500,
  });

  assert.equal(data.games, 3);
  assert.equal(data.losses, 2);
  assert.equal(data.draws, 0);
  assert.deepEqual(data.by_mode, { maia3: 3, pvp: 1, tournament: -1 });
  assert.equal(data.win_percent, 33.3);
  assert.deepEqual(data.pending, [{ mode: 'maia3', number: 12 }]);
  assert.equal(data.records.streak, 1);
  assert.equal(data.records.fastest_mate, 32);
  assert.equal(data.records.best_bot, 900);
  assert.equal(data.accuracy[0].percent, 74.2);
  assert.equal(data.accuracy[0].best, 85.2);
  const overall = data.accuracy.find((row) => row.key === 'overall');
  assert.equal(overall.title, 'Вся партия');
  assert.equal(overall.minimum, 20);
  assert.equal(data.rating, 500);
});

test('statisticsQuery и подписи фильтров', () => {
  assert.equal(statisticsQuery('pvp', '30'), '?mode=pvp&period=30');
  assert.equal(statisticsQuery('all', 'all'), '?mode=all&period=all');
  assert.equal(modeLabel('maia3'), 'Maia');
  assert.equal(modeLabel('unknown'), 'unknown');
  assert.equal(periodLabel('7'), '7 дней');
  assert.equal(periodLabel('all'), 'Всё время');
});

test('emptyFilterMessage объясняет выбранный фильтр', () => {
  assert.match(emptyFilterMessage('all', 'all'), /первую партию/);
  assert.match(emptyFilterMessage('all', '30'), /последние 30 дней/);
  assert.match(emptyFilterMessage('pvp', 'all'), /PvP/);
  assert.match(emptyFilterMessage('tournament', '7'), /Турнир.*последние 7 дней/);
});

test('emptyFilterMessage точно описывает каждую комбинацию фильтров', () => {
  assert.equal(
    emptyFilterMessage('all', 'all'),
    'Завершите первую партию с Maia, PvP или в турнире — статистика появится здесь.',
  );
  for (const period of ['7', '30', '90']) {
    assert.equal(emptyFilterMessage('all', period), `За последние ${period} дней нет завершённых партий.`);
  }
  const names = { maia3: 'Maia', pvp: 'PvP', tournament: 'Турнир' };
  for (const [mode, name] of Object.entries(names)) {
    assert.equal(emptyFilterMessage(mode, 'all'), `В режиме «${name}» пока нет завершённых партий.`);
    for (const period of ['7', '30', '90']) {
      assert.equal(
        emptyFilterMessage(mode, period),
        `В режиме «${name}» за последние ${period} дней нет завершённых партий.`,
      );
    }
  }
});

test('statisticsQuery строит query для всех режимов и периодов', () => {
  for (const mode of ['all', 'maia3', 'pvp', 'tournament']) {
    for (const period of ['all', '7', '30', '90']) {
      assert.equal(statisticsQuery(mode, period), `?mode=${mode}&period=${period}`);
    }
  }
});

test('normalizeStatistics переживает массивы, числа и неверные типы вложенных полей', () => {
  const raws = [
    [],
    42,
    true,
    { accuracy: { bad: 1 }, records: 'oops', by_mode: [], pending: {} },
    { accuracy: 'нет', records: [], by_mode: null, pending: [{ mode: 'pvp', number: 'NaN' }, null] },
  ];
  for (const raw of raws) {
    const data = normalizeStatistics(raw);
    assert.equal(data.games, 0);
    assert.deepEqual(data.by_mode, { maia3: 0, pvp: 0, tournament: 0 });
    assert.deepEqual(data.records, {
      streak: null,
      most_brilliant: null,
      best_bot: null,
      best_player: null,
      fastest_mate: null,
    });
    assert.equal(data.accuracy.length, 4);
    assert.deepEqual(data.pending, []);
    assert.equal(data.rating, null);
    assert.equal(data.peak, null);
  }
});

test('normalizeStatistics отбрасывает не-объекты в accuracy и подставляет fallback-поля', () => {
  const data = normalizeStatistics({
    accuracy: [
      null,
      7,
      'x',
      { key: 'opening', title: '', moves: 'nope', percent: 'bad', best: '', minimum: 'oops' },
      { title: 'Свой этап', moves: '12', percent: '80,5' },
      { key: 'custom', percent: 101, best: 150 },
    ],
  });

  assert.deepEqual(
    data.accuracy.map((row) => row.key),
    ['opening', 'middlegame', 'endgame', 'overall', 'phase-1', 'custom'],
  );

  assert.equal(data.accuracy[0].title, 'Дебют');
  assert.equal(data.accuracy[0].moves, 0);
  assert.equal(data.accuracy[0].percent, null);
  assert.equal(data.accuracy[0].best, null);
  assert.equal(data.accuracy[0].minimum, 8);

  assert.equal(data.accuracy[1].title, 'Миттельшпиль');
  assert.equal(data.accuracy[1].moves, 0);
  assert.equal(data.accuracy[1].percent, null);
  assert.equal(data.accuracy[1].minimum, 10);

  assert.equal(data.accuracy[3].title, 'Вся партия');
  assert.equal(data.accuracy[3].minimum, 20);

  assert.equal(data.accuracy[4].title, 'Свой этап');
  assert.equal(data.accuracy[4].moves, 12);
  assert.equal(data.accuracy[4].percent, null);
  assert.equal(data.accuracy[4].minimum, 0);

  assert.equal(data.accuracy[5].title, 'custom');
  assert.equal(data.accuracy[5].percent, 101);
  assert.equal(data.accuracy[5].best, 150);
});

test('normalizeStatistics фильтрует pending с нечисловыми и невалидными режимами', () => {
  const data = normalizeStatistics({
    pending: [
      { mode: 'maia3', number: '12' },
      { mode: 'pvp', number: 7 },
      { mode: 'pvp', number: Infinity },
      { mode: 'pvp', number: 'oops' },
      { mode: 'pvp', number: null },
      { mode: 'pvp', number: '' },
      { mode: 'pvp', number: true },
      { mode: 'pvp', number: 1.5 },
      { mode: 'pvp', number: -2 },
      { mode: 'unknown', number: 1 },
      { mode: 'tournament', number: 0 },
      'строка',
      null,
      undefined,
    ],
  });
  assert.deepEqual(data.pending, [
    { mode: 'maia3', number: 12 },
    { mode: 'pvp', number: 7 },
  ]);
});
