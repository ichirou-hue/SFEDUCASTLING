import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  AVATAR_TONES,
  avatarTone,
  barWidth,
  initialOf,
  periodHintFor,
  plural,
  rankTier,
  scopeById,
  splitLeaderboard,
  unitFor,
} from '../src/leaderboardModel.js';

test('plural склоняет русские единицы по числу', () => {
  assert.equal(plural(0, 'пазл', 'пазла', 'пазлов'), 'пазлов');
  assert.equal(plural(1, 'пазл', 'пазла', 'пазлов'), 'пазл');
  assert.equal(plural(2, 'пазл', 'пазла', 'пазлов'), 'пазла');
  assert.equal(plural(4, 'пазл', 'пазла', 'пазлов'), 'пазла');
  assert.equal(plural(5, 'пазл', 'пазла', 'пазлов'), 'пазлов');
  // Исключения 11..14.
  assert.equal(plural(11, 'пазл', 'пазла', 'пазлов'), 'пазлов');
  assert.equal(plural(12, 'пазл', 'пазла', 'пазлов'), 'пазлов');
  assert.equal(plural(14, 'пазл', 'пазла', 'пазлов'), 'пазлов');
  // 21/22/25 и сотни.
  assert.equal(plural(21, 'пазл', 'пазла', 'пазлов'), 'пазл');
  assert.equal(plural(22, 'пазл', 'пазла', 'пазлов'), 'пазла');
  assert.equal(plural(25, 'пазл', 'пазла', 'пазлов'), 'пазлов');
  assert.equal(plural(101, 'пазл', 'пазла', 'пазлов'), 'пазл');
  assert.equal(plural(111, 'пазл', 'пазла', 'пазлов'), 'пазлов');
  assert.equal(plural(112, 'пазл', 'пазла', 'пазлов'), 'пазлов');
  // Мусорные значения не ломают склонение.
  assert.equal(plural(null, 'пазл', 'пазла', 'пазлов'), 'пазлов');
  assert.equal(plural(undefined, 'пазл', 'пазла', 'пазлов'), 'пазлов');
});

test('unitFor подбирает единицу по scope и значению', () => {
  assert.equal(unitFor('elo', 1500), 'Elo');
  assert.equal(unitFor('puzzles', 1), 'пазл');
  assert.equal(unitFor('puzzles', 2), 'пазла');
  assert.equal(unitFor('puzzles', 113), 'пазлов');
  assert.equal(unitFor('streak', 21), 'день');
  assert.equal(unitFor('streak', 3), 'дня');
  assert.equal(unitFor('streak', 11), 'дней');
  // Неизвестный scope ведёт себя как Elo.
  assert.equal(unitFor('unknown', 10), 'Elo');
});

test('initialOf берёт первую букву и не режет эмодзи', () => {
  assert.equal(initialOf('strayedmoon'), 'S');
  assert.equal(initialOf('  okay  '), 'O');
  assert.equal(initialOf(''), '?');
  assert.equal(initialOf('   '), '?');
  assert.equal(initialOf(null), '?');
  assert.equal(initialOf(undefined), '?');
  assert.equal(initialOf('😀abc'), '😀');
});

test('avatarTone детерминирован и укладывается в палитру', () => {
  for (const seed of [0, 1, 42, '42', 'strayedmoon', 'fwwyhwvfgsy3']) {
    const tone = avatarTone(seed);
    assert.ok(Number.isInteger(tone), `tone для ${seed} целый`);
    assert.ok(tone >= 0 && tone < AVATAR_TONES, `tone для ${seed} в диапазоне`);
    assert.equal(avatarTone(seed), avatarTone(seed));
  }
  // Пустой seed тоже не падает.
  assert.ok(avatarTone(undefined) >= 0);
  assert.ok(avatarTone(null) >= 0);
});

test('rankTier помечает только призовые места', () => {
  assert.equal(rankTier(1), 'gold');
  assert.equal(rankTier(2), 'silver');
  assert.equal(rankTier(3), 'bronze');
  assert.equal(rankTier(4), '');
  assert.equal(rankTier(10), '');
  assert.equal(rankTier(undefined), '');
});

test('barWidth считает долю от лидера и не ломается на нулях', () => {
  assert.equal(barWidth(1500, 1500), '100%');
  assert.equal(barWidth(750, 1500), '50%');
  // Ненулевое значение получает хотя бы видимый минимум.
  assert.equal(barWidth(1, 1500), '6%');
  assert.equal(barWidth(0, 1500), '0%');
  assert.equal(barWidth(-10, 1500), '0%');
  // Нулевой/отсутствующий максимум — пустая полоса, без деления на ноль.
  assert.equal(barWidth(0, 0), '0%');
  assert.equal(barWidth(50, 0), '0%');
  assert.equal(barWidth(50, undefined), '0%');
  // Строковые значения из JSON тоже считаются.
  assert.equal(barWidth('600', '1200'), '50%');
});

test('splitLeaderboard раскладывает на подиум и таблицу', () => {
  const make = (count) =>
    Array.from({ length: count }, (_, index) => ({
      rank: index + 1,
      user_id: index + 1,
      nickname: `player${index}`,
      value: 100 - index * 10,
      is_me: false,
    }));

  // Пустой и мусорный вход.
  for (const empty of [[], null, undefined]) {
    assert.deepEqual(splitLeaderboard(empty), {
      podium: [],
      tableItems: [],
      maxValue: 0,
    });
  }

  // Меньше трёх игроков — подиума нет, все строки идут в таблицу.
  for (const count of [1, 2]) {
    const result = splitLeaderboard(make(count));
    assert.equal(result.podium.length, 0);
    assert.equal(result.tableItems.length, count);
    assert.equal(result.maxValue, 100);
  }

  // Ровно три — подиум без пустой таблицы.
  const three = splitLeaderboard(make(3));
  assert.deepEqual(three.podium.map((item) => item.rank), [1, 2, 3]);
  assert.equal(three.tableItems.length, 0);
  assert.equal(three.maxValue, 100);

  // Больше трёх — топ-3 на подиум, остальные в таблицу, максимум по всем.
  const five = splitLeaderboard(make(5));
  assert.deepEqual(five.podium.map((item) => item.rank), [1, 2, 3]);
  assert.deepEqual(five.tableItems.map((item) => item.rank), [4, 5]);
  assert.equal(five.maxValue, 100);
});

test('periodHintFor опирается на загруженный ответ, а не на текущие фильтры', () => {
  assert.equal(periodHintFor(null), '');
  // Период "all" — подсказка не нужна.
  assert.equal(periodHintFor({ scope: 'elo', period: 'all', periodApplied: false }), '');
  // Период применён — подсказки нет.
  assert.equal(periodHintFor({ scope: 'puzzles', period: 'week', periodApplied: true }), '');
  // Elo + неделя: бэкенд период не применяет.
  assert.match(
    periodHintFor({ scope: 'elo', period: 'week', periodApplied: false }),
    /Elo не зависит от периода/,
  );
  // Защитная ветка на случай, если бэкенд начнёт отвечать иначе.
  assert.match(
    periodHintFor({ scope: 'streak', period: 'week', periodApplied: false }),
    /Период для этого рейтинга не применяется/,
  );
});

test('scopeById отдаёт описание метрики и безопасно падает на Elo', () => {
  assert.equal(scopeById('puzzles').valueTitle, 'Пазлов решено');
  assert.equal(scopeById('streak').label, 'Серия');
  assert.equal(scopeById('unknown').id, 'elo');
  assert.equal(scopeById(undefined).id, 'elo');
});
