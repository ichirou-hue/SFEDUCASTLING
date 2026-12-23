import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  formatHistoryAmount,
  groupHistoryItems,
  historyAmountAria,
  historyAmountKind,
  historyCategory,
  parseHistoryDate,
} from '../src/gigacoinHistoryModel.js';

test('historyCategory раскладывает reason по категориям и не выдумывает неизвестные', () => {
  assert.deepEqual(historyCategory('maia_loss'), {
    key: 'game',
    label: 'Партии',
    icon: 'knight',
  });
  assert.deepEqual(historyCategory('shop_purchase'), {
    key: 'shop',
    label: 'Магазин',
    icon: 'bag',
  });
  assert.deepEqual(historyCategory('quest_active_week'), {
    key: 'rewards',
    label: 'Награды',
    icon: 'star',
  });
  // Коды, которые реально пишет бэкенд (backend/services/gigacoin_labels.py),
  // все получают подпись категории.
  for (const reason of [
    'puzzle',
    'puzzle_activity',
    'puzzle_streak',
    'game_activity',
    'maia_game',
    'maia_loss',
    'shop_purchase',
    'module_complete',
    'training_first',
    'training_repeat',
    'training_activity',
    'level_test',
    'onboarding',
    'onboarding_completed',
    'nickname_change',
    'activity_day',
    'active_streak',
    'consumable_purchase',
    'consumable_use',
    'daily',
    'quest_play_game',
    'quest_solve_puzzles',
    'quest_do_lesson',
    'quest_active_week',
  ]) {
    assert.notEqual(historyCategory(reason).label, '', `нет категории для ${reason}`);
  }
  assert.equal(historyCategory('training_first').key, 'learning');
  assert.equal(historyCategory('training_repeat').key, 'learning');

  // Неизвестный код не получает выдуманную подпись, но иконка остаётся.
  assert.deepEqual(historyCategory('mystery_reason'), {
    key: 'other',
    label: '',
    icon: 'coin',
  });
});

test('parseHistoryDate считает время без пояса UTC и понимает готовые пояса', () => {
  const naive = parseHistoryDate('2026-12-23T15:54:00');
  assert.equal(naive.toISOString(), '2026-12-23T15:54:00.000Z');

  const withOffset = parseHistoryDate('2026-12-23T15:54:00+03:00');
  assert.equal(withOffset.toISOString(), '2026-12-23T12:54:00.000Z');

  assert.equal(parseHistoryDate('not-a-date'), null);
  assert.equal(parseHistoryDate(''), null);
  assert.equal(parseHistoryDate(null), null);
});

test('formatHistoryAmount и amountKind различают начисление, списание и ноль', () => {
  assert.equal(formatHistoryAmount(5), '+5');
  assert.equal(formatHistoryAmount(-2), '−2');
  assert.equal(formatHistoryAmount(0), '0');
  assert.equal(formatHistoryAmount(undefined), '0');
  // Разряды разделяются неразрывным пробелом, как у баланса в магазине.
  assert.equal(formatHistoryAmount(100000).replace(/\s/g, ' '), '+100 000');
  assert.equal(formatHistoryAmount(-1234567).replace(/\s/g, ' '), '−1 234 567');

  assert.equal(historyAmountKind(5), 'credit');
  assert.equal(historyAmountKind(-2), 'debit');
  assert.equal(historyAmountKind(0), 'neutral');

  assert.equal(historyAmountAria(5), 'Начислено 5 GigaCoin');
  assert.equal(historyAmountAria(-2), 'Списано 2 GigaCoin');
  assert.equal(historyAmountAria(0), 'Без изменения баланса');
});

test('groupHistoryItems группирует записи по локальным дням и сохраняет порядок', () => {
  const now = new Date(2026, 11, 23, 18, 30);
  const todayMorning = new Date(2026, 11, 23, 9, 5);
  const yesterdayLate = new Date(2026, 11, 22, 23, 29);
  const older = new Date(2026, 11, 20, 10, 0);

  const groups = groupHistoryItems(
    [
      {
        id: 1,
        reason: 'maia_loss',
        title: 'Поражение от Maia',
        amount: -2,
        created_at: todayMorning.toISOString(),
      },
      {
        id: 2,
        reason: 'onboarding',
        title: 'Анкета',
        amount: 5,
        created_at: todayMorning.toISOString(),
      },
      {
        id: 3,
        reason: 'daily',
        title: 'Награда дня',
        amount: 1,
        created_at: yesterdayLate.toISOString(),
      },
      {
        id: 4,
        reason: 'puzzle',
        title: 'Решение задачи',
        amount: 2,
        created_at: older.toISOString(),
      },
    ],
    now,
  );

  assert.equal(groups.length, 3);
  assert.equal(groups[0].label, 'Сегодня');
  assert.equal(groups[0].dateLabel, '23 декабря');
  assert.equal(groups[0].isoDate, '2026-12-23');
  assert.deepEqual(groups[0].items.map((item) => item.id), [1, 2]);

  assert.equal(groups[0].items[0].amountLabel, '−2');
  assert.equal(groups[0].items[0].amountKind, 'debit');
  assert.equal(groups[0].items[0].category.label, 'Партии');
  assert.equal(groups[0].items[0].time, '09:05');

  assert.equal(groups[0].items[1].amountLabel, '+5');
  assert.equal(groups[0].items[1].amountKind, 'credit');

  assert.equal(groups[1].label, 'Вчера');
  assert.equal(groups[1].dateLabel, '22 декабря');
  assert.equal(groups[1].items[0].id, 3);

  assert.equal(groups[2].label, '20 декабря');
  assert.equal(groups[2].dateLabel, '');
  assert.equal(groups[2].items[0].category.label, 'Задачи');
});

test('groupHistoryItems терпит пустой список и записи без даты', () => {
  assert.deepEqual(groupHistoryItems(null), []);

  const [group] = groupHistoryItems(
    [
      {
        id: 9,
        reason: 'mystery_reason',
        title: 'Непонятная операция',
        amount: 0,
        created_at: '',
      },
    ],
    new Date(2026, 11, 23),
  );

  assert.equal(group.label, 'Без даты');
  assert.equal(group.isoDate, '');
  assert.equal(group.items[0].time, '');
  assert.equal(group.items[0].category.key, 'other');
  assert.equal(group.items[0].amountKind, 'neutral');

  // Известная категория без даты: время пустое, разделитель в разметке
  // не выводится (проверяется условием item.category.label && item.time).
  const [known] = groupHistoryItems(
    [
      {
        id: 10,
        reason: 'puzzle',
        title: 'Решение задачи',
        amount: 2,
        created_at: 'oops',
      },
    ],
    new Date(2026, 11, 23),
  );
  assert.equal(known.label, 'Без даты');
  assert.equal(known.items[0].time, '');
  assert.equal(known.items[0].category.label, 'Задачи');
});

test('группировка добавляет год для дат другого года', () => {
  const now = new Date(2026, 11, 23, 12, 0);
  const lastYear = new Date(2025, 0, 5, 10, 0);
  const [group] = groupHistoryItems(
    [
      {
        id: 5,
        reason: 'puzzle',
        title: 'Решение задачи',
        amount: 2,
        created_at: lastYear.toISOString(),
      },
    ],
    now,
  );

  assert.match(group.label, /2025/);
  assert.equal(group.dateLabel, '');
});

test('«Вчера» корректно считается через границу года', () => {
  const now = new Date(2026, 0, 1, 12, 0);
  const yesterday = new Date(2025, 11, 31, 10, 0);
  const [group] = groupHistoryItems(
    [
      {
        id: 6,
        reason: 'daily',
        title: 'Награда дня',
        amount: 1,
        created_at: yesterday.toISOString(),
      },
    ],
    now,
  );

  assert.equal(group.label, 'Вчера');
  assert.match(group.dateLabel, /31 декабря/);
  assert.match(group.dateLabel, /2025/);
});

test('смесь датированных и недатированных записей не теряется', () => {
  const now = new Date(2026, 11, 23, 12, 0);
  const dated = new Date(2026, 11, 23, 10, 0);
  const groups = groupHistoryItems(
    [
      {
        id: 7,
        reason: 'puzzle',
        title: 'Решение задачи',
        amount: 2,
        created_at: dated.toISOString(),
      },
      {
        id: 8,
        reason: '',
        title: 'Непонятная операция',
        amount: 1,
        created_at: '',
      },
    ],
    now,
  );

  assert.deepEqual(groups.map((group) => group.label), ['Сегодня', 'Без даты']);
  assert.deepEqual(groups.flatMap((group) => group.items.map((item) => item.id)), [7, 8]);
});
