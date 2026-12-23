import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  applyClaimResult,
  claimReceived,
  isWeeklyQuest,
  questIcon,
  questProgress,
  questReward,
  questTitle,
  splitQuests,
} from '../src/questModel.js';

test('questReward берёт число reward, а для старого бэкенда — из reward_hint', () => {
  assert.equal(questReward({ reward: 3, reward_hint: '+3 GigaCoin' }), 3);
  assert.equal(questReward({ reward_hint: '+10 GigaCoin' }), 10);
  // Нет награды вовсе — 0, карточка не покажет чип и сумму.
  assert.equal(questReward({}), 0);
  assert.equal(questReward(null), 0);
  assert.equal(questReward({ reward: 0, reward_hint: '' }), 0);
});

test('isWeeklyQuest и splitQuests отделяют недельный квест от дневных', () => {
  const quests = [
    { code: 'play_game', period: 'daily', done: true },
    { code: 'solve_puzzles', period: 'daily', done: false },
    { code: 'active_week', period: 'weekly', done: true },
  ];
  // Старый бэкенд без period: недельный определяем по коду.
  assert.equal(isWeeklyQuest({ code: 'active_week' }), true);
  assert.equal(isWeeklyQuest({ code: 'play_game', period: 'daily' }), false);

  const { daily, weekly, total, done, dailyDone } = splitQuests(quests);
  assert.deepEqual(daily.map((q) => q.code), ['play_game', 'solve_puzzles']);
  assert.deepEqual(weekly.map((q) => q.code), ['active_week']);
  assert.equal(total, 3);
  assert.equal(done, 2);
  // Подпись «выполнено N из M» считает только дневные квесты.
  assert.equal(dailyDone, 1);
  // Мусор не ломает разбиение.
  assert.deepEqual(splitQuests(null), {
    daily: [],
    weekly: [],
    total: 0,
    done: 0,
    dailyDone: 0,
  });
});

test('questProgress ограничивает прогресс целью и считает проценты', () => {
  assert.deepEqual(questProgress({ target: 3, progress: 2 }), {
    target: 3,
    progress: 2,
    done: false,
    percent: 67,
  });
  assert.deepEqual(questProgress({ target: 1, progress: 5, done: true }), {
    target: 1,
    progress: 1,
    done: true,
    percent: 100,
  });
  assert.deepEqual(questProgress({}), {
    target: 1,
    progress: 0,
    done: false,
    percent: 0,
  });
});

test('questTitle и questIcon знают все коды квестов', () => {
  assert.equal(questTitle({ code: 'solve_puzzles', title: 'Решить 3 пазла' }), 'Решить 3 пазла');
  assert.equal(questTitle({ code: 'solve_puzzles' }), 'Решить 3 пазла без подсказок');
  assert.equal(questTitle({ code: 'unknown_code' }), 'unknown_code');
  assert.equal(questIcon('play_game'), 'knight');
  assert.equal(questIcon('active_week'), 'calendar');
  assert.equal(questIcon('unknown_code'), 'puzzle');
});

test('claimReceived считает награду полученной в любой ветке ответа claim', () => {
  // Основная ветка: начислено сейчас.
  assert.equal(claimReceived({ claimed: true, credited: true }), true);
  // Повторный claim: награда уже была получена.
  assert.equal(claimReceived({ claimed: true, credited: false, already_claimed: true }), true);
  // Устойчивость к прежнему контракту, где claimed=false, already_claimed=true.
  assert.equal(claimReceived({ claimed: false, already_claimed: true }), true);
  assert.equal(claimReceived({ claimed: false, credited: false }), false);
  assert.equal(claimReceived(null), false);
});

test('applyClaimResult помечает квест забранным и обновляет серию', () => {
  const data = {
    streak: 1,
    quests: [
      { code: 'play_game', claimed: false },
      { code: 'solve_puzzles', claimed: false },
    ],
  };

  const afterClaim = applyClaimResult(data, 'play_game', {
    claimed: true,
    credited: true,
    streak: 2,
  });
  assert.equal(afterClaim.streak, 2);
  assert.equal(afterClaim.quests[0].claimed, true);
  assert.equal(afterClaim.quests[1].claimed, false);
  // Исходные данные не мутируются.
  assert.equal(data.quests[0].claimed, false);

  // Повторный claim (already_claimed) тоже переводит карточку в «Забрано».
  const afterRepeat = applyClaimResult(data, 'solve_puzzles', {
    claimed: true,
    credited: false,
    already_claimed: true,
  });
  assert.equal(afterRepeat.quests[1].claimed, true);
  assert.equal(afterRepeat.streak, 1);

  // Неуспешный ответ не меняет карточки.
  const unchanged = applyClaimResult(data, 'play_game', { claimed: false });
  assert.equal(unchanged.quests[0].claimed, false);
  assert.equal(applyClaimResult(null, 'play_game', { claimed: true }), null);
});
