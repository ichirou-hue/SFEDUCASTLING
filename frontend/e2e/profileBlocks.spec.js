import { test, expect } from '@playwright/test';

const user = {
  id: 41,
  login: 'rook',
  nickname: 'Ладья',
  role: 'learner',
  elo: 1200,
  email: 'rook@example.com',
  onboarding_completed: true,
  created_at: '2026-01-05T10:00:00Z',
  rating_band: { rating_available: true, rating: 1200, current_band: { title: 'Любительский' } },
};

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function activityDays() {
  return Array.from({ length: 14 }, (_, i) => ({
    date: `2026-12-${String(i + 1).padStart(2, '0')}`,
    wins: 1,
    draws: 1,
    losses: 1,
    correct: 2,
    incorrect: 1,
  }));
}

function phaseRows() {
  return [
    ['Дебют', 'opening', 88],
    ['Миттельшпиль', 'middlegame', 65.5],
    ['Эндшпиль', 'endgame', 92],
  ].map(([label, key, accuracy_percent], i) => ({
    label,
    key,
    accuracy_percent,
    moves_total: 24,
    moves_scored: 20,
    moves_evaluated: 20,
    moves_decided: i * 2,
    moves_without_eval: 4,
    errors: { mistake: 1, inaccuracy: 2, blunder: 0 },
    errors_per_100_moves: 15,
  }));
}

function starsData() {
  return {
    earned: 6,
    possible: 18,
    by_task: { 1: 3, 2: 2, 3: 1, 4: 0, 5: 0, 6: 0 },
    items: [...'NRBQKP'].map((piece, i) => ({
      piece,
      id: i + 1,
      title: 'Звёзды ' + ['конём', 'ладьёй', 'слоном', 'ферзём', 'королём', 'пешкой'][i],
      completed: i < 2,
      unlocked: i < 3,
    })),
  };
}

function statsData(games = 12) {
  if (!games) {
    return {
      games: 0,
      wins: 0,
      losses: 0,
      draws: 0,
      by_mode: {},
      win_percent: null,
      moves: 0,
      analyzed: 0,
      brilliant: 0,
      pending: [],
      undated: 0,
      invalid: 0,
      records: {},
      accuracy: [],
      rating: 1200,
      peak: 1265,
    };
  }
  return {
    games,
    wins: 5,
    losses: 5,
    draws: 2,
    by_mode: { maia3: 7, pvp: 4, tournament: 1 },
    win_percent: 41.7,
    moves: 420,
    analyzed: 10,
    brilliant: 4,
    pending: [],
    undated: 0,
    invalid: 0,
    records: { streak: 3, most_brilliant: 2, best_bot: 1400, best_player: 1210, fastest_mate: 23 },
    accuracy: [
      { key: 'opening', title: 'Дебют', moves: 20, percent: 88.4, best: 91.4, minimum: 8 },
      { key: 'middlegame', title: 'Миттельшпиль', moves: 28, percent: 65.5, best: 68.5, minimum: 10 },
      { key: 'endgame', title: 'Эндшпиль', moves: 8, percent: 92.1, best: 95.1, minimum: 5 },
      { key: 'overall', title: 'Вся партия', moves: 56, percent: 76.5, best: 79.2, minimum: 20 },
    ],
    rating: 1200,
    peak: 1265,
  };
}

function openingStats() {
  return {
    total_games: 8,
    without_opening: 2,
    families: [
      {
        family: 'Испанская партия',
        eco: 'C60',
        games: 3,
        wins: 2,
        draws: 1,
        losses: 0,
        win_percent: 66.7,
        as_white: 2,
        as_black: 1,
      },
      {
        family: 'Сицилианская защита',
        eco: 'B20',
        games: 5,
        wins: 1,
        draws: 1,
        losses: 3,
        win_percent: 20,
        as_white: 1,
        as_black: 4,
      },
    ],
  };
}

function parentReport(days) {
  if (days === 30) {
    return {
      period_days: 30,
      active_days: 12,
      wins: 10,
      draws: 2,
      losses: 5,
      puzzles_solved: 40,
      puzzles_total: 50,
      accuracy_by_phase: { 'Дебют': 85, 'Миттельшпиль': 70 },
      weakest_phase: 'Эндшпиль',
    };
  }
  return {
    period_days: 7,
    active_days: 4,
    wins: 3,
    draws: 1,
    losses: 2,
    puzzles_solved: 8,
    puzzles_total: 10,
    accuracy_by_phase: { 'Дебют': 80, 'Миттельшпиль': 66 },
    weakest_phase: 'Эндшпиль',
  };
}

function defaultData(profile) {
  return {
    '/api/auth/me': { user: profile },
    '/api/profile/statistics': statsData(),
    '/api/learning/phase-accuracy': { games_analyzed: 4, phases: phaseRows() },
    '/api/learning/records': {
      records: { weekly_best_opponent_elo: 1200, longest_win_streak: 3, best_puzzle_streak: 8, brilliant_moves: 2 },
      activity: {
        starts_on: '2026-12-01',
        ends_on: '2026-12-14',
        games: activityDays(),
        puzzles: activityDays(),
      },
    },
    '/api/learning/progress': { attempted: 8, solved: 6, attempts: 10, accuracy: 75 },
    '/api/training/progress': {
      stars: starsData(),
      attempts: { total: 3, accuracy: 66.7 },
      modules: { completed: 1, total: 4, percent: 25 },
    },
    '/api/chess-profile/linked': { items: [] },
    '/api/learning/level-progress': {},
    '/api/learning/weaknesses': { topics: [], weak_topics: [], strong_topics: [] },
    '/api/learning/difficulty': { topics: [] },
    '/api/rating/history': {
      rating: 1200,
      items: [
        { rating: 1180, rd: 60, game_id: 10, source: 'maia3', created_at: '2026-12-01T10:00:00Z' },
        { rating: 1195, rd: 60, game_id: 11, source: 'maia3', created_at: '2026-12-03T10:00:00Z' },
        { rating: 1210, rd: 60, game_id: 12, source: 'maia3', created_at: '2026-12-06T10:00:00Z' },
      ],
    },
    '/api/profile/parent-report': parentReport(7),
    '/api/learning/opening-stats': openingStats(),
  };
}

async function setupProfile(page, options = {}) {
  const profile = options.profile || user;
  const base = defaultData(profile);
  const data = options.emptyResponses
    ? Object.fromEntries(
      Object.keys(base).map((key) => [key, key === '/api/auth/me' ? { user: profile } : {}]),
    )
    : { ...base, ...(options.data || {}) };
  const handlers = options.handlers || {};
  const requests = [];

  await page.addInitScript(({ storedUser, theme }) => {
    localStorage.setItem('gigachess_access', 'mock-token');
    localStorage.setItem('gigachess_user', JSON.stringify(storedUser));
    localStorage.setItem('gigachess_last_ui_activity', String(Date.now()));
    if (theme) localStorage.setItem('sfedu_theme', theme);
  }, { storedUser: profile, theme: options.theme || null });

  await page.route('**/api/**', async (route) => {
    const url = new URL(route.request().url());
    const method = route.request().method();
    requests.push(`${method} ${url.pathname}${url.search}`);
    const handler = handlers[url.pathname];
    if (handler) return handler(route, url);
    if (options.failAll && url.pathname !== '/api/auth/me') {
      return route.fulfill({ status: 500, json: { detail: 'Ошибка сервиса' } });
    }
    if (Object.prototype.hasOwnProperty.call(data, url.pathname)) {
      return route.fulfill({ json: data[url.pathname] });
    }
    return route.fulfill({ json: {} });
  });
  return requests;
}

test('opening stats shows loading state, families and summary', async ({ page }) => {
  let release;
  const gate = new Promise((resolve) => { release = resolve; });
  await setupProfile(page, {
    handlers: {
      '/api/learning/opening-stats': async (route) => {
        await gate;
        return route.fulfill({ json: openingStats() });
      },
    },
  });

  await page.goto('/profile');
  const block = page.locator('.opening-stats');
  await expect(block).toHaveAttribute('aria-busy', 'true');
  await expect(block.getByRole('status')).toHaveText('Загружаем статистику…');
  await expect(block).toHaveAttribute('aria-label', 'Ваши дебюты');
  await expect(block.getByRole('heading', { name: 'Ваши дебюты' })).toBeVisible();
  release();
  await expect(block).not.toHaveAttribute('aria-busy', 'true');
  await expect(block.locator('.opening-stats__family')).toHaveCount(2);

  const families = block.locator('.opening-stats__family');
  await expect(families).toHaveCount(2);
  await expect(block.getByRole('list')).toBeVisible();
  await expect(block.locator('.opening-stats__family h3')).toHaveCount(2);

  const spain = families.nth(0);
  await expect(spain.locator('.opening-stats__family-head strong')).toHaveText('Испанская партия');
  await expect(spain.locator('.opening-stats__eco')).toHaveText('C60');
  await expect(spain.locator('.opening-stats__win')).toHaveText('66,7%');
  await expect(spain.locator('.opening-stats__games')).toHaveText('3 партии');
  await expect(spain.locator('.opening-stats__family-meta')).toContainText('Победы 2 · Ничьи 1 · Поражения 0');
  await expect(spain.locator('.opening-stats__family-meta')).toContainText('Белыми 2 · Чёрными 1');

  const sicilian = families.nth(1);
  await expect(sicilian.locator('.opening-stats__family-head strong')).toHaveText('Сицилианская защита');
  await expect(sicilian.locator('.opening-stats__eco')).toHaveText('B20');
  await expect(sicilian.locator('.opening-stats__win')).toHaveText('20%');
  await expect(sicilian.locator('.opening-stats__games')).toHaveText('5 партий');
  await expect(sicilian.locator('.opening-stats__family-meta')).toContainText('Победы 1 · Ничьи 1 · Поражения 3');
  await expect(sicilian.locator('.opening-stats__family-meta')).toContainText('Белыми 1 · Чёрными 4');

  const summary = block.locator('.opening-stats__summary-row');
  await expect(summary).toContainText('Всего партий: 8');
  await expect(summary).toContainText('Без дебюта: 2');
  await expect(summary).toContainText('Лучший результат: 66,7%');
});

test('opening stats pluralizes game counts', async ({ page }) => {
  const expected = [
    [1, 'партия'],
    [2, 'партии'],
    [5, 'партий'],
    [11, 'партий'],
    [21, 'партия'],
    [22, 'партии'],
  ];
  const families = expected.map(([games]) => ({
    family: `Дебют ${games}`,
    eco: 'A00',
    games,
    wins: 0,
    draws: 0,
    losses: games,
    win_percent: 0,
    as_white: games,
    as_black: 0,
  }));
  await setupProfile(page, {
    data: { '/api/learning/opening-stats': { total_games: 62, without_opening: 0, families } },
  });
  await page.goto('/profile');
  const block = page.locator('.opening-stats');
  await expect(block.locator('.opening-stats__family')).toHaveCount(6);
  for (const [index, [games, word]] of expected.entries()) {
    const row = block.locator('.opening-stats__family').nth(index);
    await expect(row.locator('.opening-stats__games')).toHaveText(`${games} ${word}`);
  }
});

test('opening stats shows empty state', async ({ page }) => {
  await setupProfile(page, { data: { '/api/learning/opening-stats': {} } });
  await page.goto('/profile');
  const block = page.locator('.opening-stats');
  await expect(block).toHaveAttribute('role', 'status');
  await expect(block).toContainText(
    'Пока нет партий с определённым дебютом. Завершите партию с ботом — дебют появится здесь.',
  );
  await expect(block.getByRole('heading', { name: 'Ваши дебюты' })).toBeVisible();
  await expect(block.locator('.opening-stats__family')).toHaveCount(0);
  await expect(block.getByRole('button', { name: 'Повторить' })).toHaveCount(0);
});

test('opening stats recovers after an error with keyboard retry', async ({ page }) => {
  let calls = 0;
  let releaseRetry;
  const retryGate = new Promise((resolve) => { releaseRetry = resolve; });
  const requests = await setupProfile(page, {
    handlers: {
      '/api/learning/opening-stats': async (route) => {
        calls += 1;
        if (calls === 1) {
          return route.fulfill({ status: 500, json: { detail: 'Сервис недоступен' } });
        }
        await retryGate;
        return route.fulfill({ json: openingStats() });
      },
    },
  });

  await page.goto('/profile');
  const block = page.locator('.opening-stats');
  await expect(block).toHaveAttribute('role', 'alert');
  await expect(block).toContainText('Сервис недоступен');
  const retry = block.getByRole('button', { name: 'Повторить' });
  await expect(retry).toBeVisible();

  await page.keyboard.press('Tab');
  await retry.focus();
  const focus = await retry.evaluate((el) => ({
    outlineStyle: getComputedStyle(el).outlineStyle,
    outlineWidth: parseFloat(getComputedStyle(el).outlineWidth),
    focusVisible: el.matches(':focus-visible'),
  }));
  expect(focus.focusVisible).toBe(true);
  expect(focus.outlineStyle).not.toBe('none');
  expect(focus.outlineWidth).toBeGreaterThan(0);

  await page.keyboard.press('Enter');
  await expect(block).toHaveAttribute('aria-busy', 'true');
  await expect(block.getByRole('status')).toHaveText('Загружаем статистику…');
  releaseRetry();
  await expect(block).toHaveAttribute('aria-label', 'Ваши дебюты');
  await expect(block).toContainText('Испанская партия');
  await expect(block).toContainText('Всего партий: 8');
  await expect(block).not.toHaveAttribute('role', 'alert');
  expect(calls).toBe(2);
  expect(requests.filter((item) => item.includes('/api/learning/opening-stats'))).toHaveLength(2);
});

test('club rating and parent report update on the selected periods', async ({ page }) => {
  let releaseWeek;
  const weekGate = new Promise((resolve) => { releaseWeek = resolve; });
  const requests = await setupProfile(page, {
    handlers: {
      '/api/rating/history': async (route, url) => {
        const period = url.searchParams.get('period');
        if (period === 'week') {
          await weekGate;
          return route.fulfill({ json: { rating: 1200, items: [] } });
        }
        if (period === 'month') {
          return route.fulfill({
            json: {
              rating: 1200,
              items: [
                { rating: 1190, rd: 60, game_id: 20, source: 'maia3', created_at: '2026-12-02T10:00:00Z' },
                { rating: 1220, rd: 60, game_id: 21, source: 'maia3', created_at: '2026-12-07T10:00:00Z' },
              ],
            },
          });
        }
        return route.fulfill({
          json: {
            rating: 1200,
            items: [
              { rating: 1180, rd: 60, game_id: 10, source: 'maia3', created_at: '2026-12-01T10:00:00Z' },
              { rating: 1195, rd: 60, game_id: 11, source: 'maia3', created_at: '2026-12-03T10:00:00Z' },
              { rating: 1210, rd: 60, game_id: 12, source: 'maia3', created_at: '2026-12-06T10:00:00Z' },
            ],
          },
        });
      },
      '/api/profile/parent-report': (route, url) =>
        route.fulfill({ json: parentReport(Number(url.searchParams.get('days'))) }),
    },
  });

  await page.goto('/profile');
  const club = page.locator('.club--profile');
  const ratingSection = club.locator('section').nth(0);
  const reportSection = club.locator('section').nth(1);

  await expect(ratingSection.locator('.club-hero')).toHaveText('1210');
  await expect(ratingSection).toContainText('06.12.2026');
  await expect(ratingSection.locator('a')).toHaveAttribute('href', '/review/game/server-12');
  await expect(ratingSection.getByRole('button', { name: 'Всё время' })).toHaveAttribute('aria-pressed', 'true');
  await expect(ratingSection.getByRole('button', { name: 'Неделя' })).toHaveAttribute('aria-pressed', 'false');
  const range = ratingSection.getByLabel('Выбрать партию');
  await expect(range).toBeVisible();
  await range.fill('0');
  await expect(ratingSection.locator('.club-hero')).toHaveText('1180');
  await expect(ratingSection.locator('a')).toHaveAttribute('href', '/review/game/server-10');

  await expect(reportSection.getByRole('button', { name: '7 дней' })).toHaveAttribute('aria-pressed', 'true');
  await expect(reportSection).toContainText('Дней с занятиями 4 из 7');
  await expect(reportSection).toContainText('Победы 3');
  await expect(reportSection).toContainText('Ничьи 1');
  await expect(reportSection).toContainText('Поражения 2');
  await expect(reportSection).toContainText('Без подсказки решено 8 из 10');
  await expect(reportSection).toContainText('Дебют 80%');
  await expect(reportSection).toContainText('Миттельшпиль 66%');
  await expect(reportSection).toContainText('На следующем занятии стоит разобрать эндшпиль.');
  await expect(reportSection.getByRole('button', { name: 'Распечатать отчёт' })).toBeVisible();

  // Fast switch week -> month: the stale empty week response must not replace month data.
  await ratingSection.getByRole('button', { name: 'Неделя' }).click();
  await ratingSection.getByRole('button', { name: 'Месяц' }).click();
  await expect(ratingSection.locator('.club-hero')).toHaveText('1220');
  releaseWeek();
  await page.waitForTimeout(100);
  await expect(ratingSection.locator('.club-hero')).toHaveText('1220');
  await expect(ratingSection.getByRole('button', { name: 'Месяц' })).toHaveAttribute('aria-pressed', 'true');
  await expect(ratingSection.getByRole('button', { name: 'Неделя' })).toHaveAttribute('aria-pressed', 'false');
  expect(requests).toContain('GET /api/rating/history?period=week&limit=120');
  expect(requests).toContain('GET /api/rating/history?period=month&limit=120');

  await ratingSection.getByRole('button', { name: 'Неделя' }).click();
  await expect(ratingSection).toContainText('В этом периоде пока нет завершённых встреч.');
  await expect(ratingSection.locator('.club-hero')).toHaveCount(0);
  await expect(ratingSection.getByLabel('Выбрать партию')).toHaveCount(0);

  await ratingSection.getByRole('button', { name: 'Всё время' }).click();
  await expect(ratingSection.locator('.club-hero')).toHaveText('1210');
  await reportSection.getByRole('button', { name: '30 дней' }).click();
  await expect(reportSection).toContainText('Дней с занятиями 12 из 30');
  await expect(reportSection).toContainText('Победы 10');
  await expect(reportSection).toContainText('Без подсказки решено 40 из 50');
  await expect(reportSection.getByRole('button', { name: '30 дней' })).toHaveAttribute('aria-pressed', 'true');
  expect(requests).toContain('GET /api/profile/parent-report?days=30');
});

test('club shows endpoint errors without crashing', async ({ page }) => {
  const pageErrors = [];
  page.on('pageerror', (error) => pageErrors.push(error.message));
  await setupProfile(page, {
    handlers: {
      '/api/rating/history': (route) => route.fulfill({ status: 500, json: { detail: 'Рейтинг недоступен' } }),
      '/api/profile/parent-report': (route) => route.fulfill({ status: 500, json: { detail: 'Отчёт недоступен' } }),
    },
  });

  await page.goto('/profile');
  const club = page.locator('.club--profile');
  await expect(club.locator('section').nth(0)).toContainText('Рейтинг недоступен');
  await expect(club.locator('section').nth(1)).toContainText('Отчёт недоступен');
  await expect(club.locator('.club-hero')).toHaveCount(0);
  await expect(club.getByRole('button', { name: 'Распечатать отчёт' })).toHaveCount(0);
  await expect(page.locator('.profile-stats .ps-kpis')).toBeVisible();
  expect(pageErrors).toEqual([]);
});

test('user records shows metrics, chart toggles and selected day details', async ({ page }) => {
  await setupProfile(page);
  await page.goto('/profile');
  const records = page.locator('.user-records--profile');

  await expect(records.getByRole('heading', { name: 'Активность и серии' })).toBeVisible();
  await expect(records.locator('.user-record-card')).toHaveCount(4);
  const sacrifices = records.locator('.user-record-card').nth(3);
  await expect(sacrifices).toContainText('Бриллиантовые ходы');
  await expect(sacrifices).toContainText('2');
  await expect(records.locator('.user-record-card').nth(0)).toContainText('Победа недели');
  await expect(records.locator('.user-record-card').nth(0)).toContainText('1200');
  await expect(records.locator('.user-record-card').nth(1)).toContainText('Победная серия');
  await expect(records.locator('.user-record-card').nth(1)).toContainText('3');
  await expect(records.locator('.user-record-card').nth(2)).toContainText('Серия задач');
  await expect(records.locator('.user-record-card').nth(2)).toContainText('8');

  await expect(records.locator('.record-dial')).toContainText('67%');
  await expect(records.locator('.user-record-chart__column')).toHaveCount(14);
  await expect(records.getByRole('button', { name: '14 дней' })).toHaveAttribute('aria-pressed', 'true');
  await expect(records.getByRole('button', { name: 'Задачи', exact: true })).toHaveAttribute('aria-pressed', 'true');
  await expect(records.locator('.user-record-chart__footer')).toContainText('С 1 дек по 14 дек');
  await expect(records.locator('.user-record-chart__footer')).toContainText('42 попытки');

  await records.locator('.user-record-chart__column').nth(3).click();
  await expect(records.locator('.record-day')).toContainText('4 дек');
  await expect(records.locator('.record-day')).toContainText('Решено верно 2');
  await expect(records.locator('.record-day')).toContainText('Ошибки 1');
  await expect(records.locator('.user-record-chart__column').nth(3)).toHaveAttribute('aria-pressed', 'true');

  await records.getByRole('button', { name: '7 дней' }).click();
  await expect(records.locator('.user-record-chart__column')).toHaveCount(7);
  await expect(records.locator('.user-record-chart__footer')).toContainText('21 попытка');

  await records.getByRole('button', { name: 'Партии', exact: true }).click();
  await expect(records.getByRole('button', { name: 'Партии', exact: true })).toHaveAttribute('aria-pressed', 'true');
  await expect(records.locator('.record-dial')).toContainText('33%');
  await expect(records.locator('.user-record-chart__footer')).toContainText('21 партия');
  await expect(records.getByRole('heading', { name: 'Партии с компьютером' })).toBeVisible();
});

test('user records shows empty period message for zero and empty activity', async ({ page }) => {
  const zeroDays = activityDays().map((day) => ({
    date: day.date,
    wins: 0,
    draws: 0,
    losses: 0,
    correct: 0,
    incorrect: 0,
  }));
  let recordsPayload = {
    records: { weekly_best_opponent_elo: null, longest_win_streak: 0, best_puzzle_streak: 0 },
    activity: { starts_on: '2026-12-01', ends_on: '2026-12-14', games: zeroDays, puzzles: zeroDays },
  };
  await setupProfile(page, {
    handlers: {
      '/api/learning/records': (route) => route.fulfill({ json: recordsPayload }),
    },
  });

  await page.goto('/profile');
  const records = page.locator('.user-records--profile');
  const emptyMessage = records.locator('.user-record-chart__empty');
  await expect(emptyMessage).toHaveText('За выбранный период нет записей');
  await expect(records.locator('.record-dial')).toContainText('Нет данных');
  await expect(records.locator('.user-record-chart__footer')).toContainText('0 попыток');
  await expect(records.locator('.user-record-card').nth(0)).toContainText('Нет побед');

  await records.getByRole('button', { name: 'Партии', exact: true }).click();
  await expect(emptyMessage).toHaveText('За выбранный период нет записей');
  await expect(records.locator('.user-record-chart__footer')).toContainText('0 партий');
  await records.getByRole('button', { name: '7 дней' }).click();
  await expect(records.locator('.user-record-chart__column')).toHaveCount(7);
  await expect(emptyMessage).toBeVisible();

  recordsPayload = {
    records: { weekly_best_opponent_elo: null, longest_win_streak: 0, best_puzzle_streak: 0 },
    activity: { starts_on: '2026-12-01', ends_on: '2026-12-14', games: [], puzzles: [] },
  };
  await page.goto('/profile');
  await expect(page.locator('.user-records--profile .user-record-chart__empty'))
    .toHaveText('За выбранный период нет записей');
  await expect(page.locator('.user-records--profile .user-record-chart__column')).toHaveCount(0);
  await expect(page.locator('.user-records--profile .record-dial')).toContainText('Нет данных');
});

test('user records error state keeps the profile page alive', async ({ page }) => {
  const pageErrors = [];
  page.on('pageerror', (error) => pageErrors.push(error.message));
  await setupProfile(page, {
    handlers: {
      '/api/learning/records': (route) => route.fulfill({ status: 500, json: { detail: 'Сбой' } }),
    },
  });

  await page.goto('/profile');
  const records = page.locator('.user-records--profile');
  await expect(records).toHaveAttribute('role', 'alert');
  await expect(records).toContainText(
    'Не удалось загрузить статистику. Обновите страницу или попробуйте позже.',
  );
  await expect(page.locator('.profile-stats .ps-kpis')).toBeVisible();
  await expect(page.locator('.opening-stats__families')).toBeVisible();
  await expect(page.locator('.phase-accuracy')).toBeVisible();
  expect(pageErrors).toEqual([]);
});

test('profile blocks use distinct light and dark theme styles', async ({ page }) => {
  await setupProfile(page);
  await page.goto('/profile');
  await expect(page.locator('.profile-stats .ps-kpis')).toBeVisible();
  await expect(page.locator('.opening-stats__families')).toBeVisible();

  const styles = {};
  for (const theme of ['dark', 'light']) {
    await page.evaluate((value) => localStorage.setItem('sfedu_theme', value), theme);
    await page.reload();
    await expect(page.locator('html')).toHaveAttribute('data-theme', theme);
    await expect(page.locator('.profile-stats .ps-kpis')).toBeVisible();
    await expect(page.locator('.opening-stats__families')).toBeVisible();
    await expect(page.locator('.club--profile .club-hero')).toHaveText('1210');
    await expect(page.locator('.user-records__activity')).toBeVisible();
    styles[theme] = await page.evaluate(() => {
      const pick = (selector, property) => {
        const element = document.querySelector(selector);
        return element ? getComputedStyle(element)[property] : null;
      };
      return {
        statsColor: pick('.profile-stats', 'color'),
        statsBg: pick('.profile-stats', 'backgroundImage'),
        statsBorder: pick('.profile-stats', 'borderColor'),
        statsShadow: pick('.profile-stats', 'boxShadow'),
        stripeWins: pick('.ps-stripe span.wins', 'backgroundColor'),
        legendWins: (() => {
          const element = document.querySelector('.ps-results > span.wins');
          return element ? getComputedStyle(element, '::before').backgroundColor : null;
        })(),
        openingColor: pick('.opening-stats', 'color'),
        openingBg: pick('.opening-stats', 'backgroundImage'),
        openingWin: pick('.opening-stats__win', 'color'),
        clubSectionColor: pick('.club--profile section', 'color'),
        clubSectionBg: pick('.club--profile section', 'backgroundImage'),
        clubSectionBorder: pick('.club--profile section', 'borderColor'),
        clubPlotStroke: pick('.club-line__plot', 'stroke'),
        clubPointFill: pick('.club-line__point', 'fill'),
        clubGridStroke: pick('.club-line__grid', 'stroke'),
        recordsColor: pick('.user-records', 'color'),
        recordsBg: pick('.user-records', 'backgroundImage'),
        recordsBorder: pick('.user-records', 'borderColor'),
      };
    });
  }

  for (const key of [
    'statsColor', 'statsBg', 'statsBorder', 'statsShadow',
    'openingColor', 'openingBg', 'openingWin',
    'clubSectionColor', 'clubSectionBg', 'clubSectionBorder',
    'clubPlotStroke', 'clubPointFill', 'clubGridStroke',
    'recordsColor', 'recordsBg', 'recordsBorder',
  ]) {
    expect(styles.dark[key], key).not.toBe(styles.light[key]);
  }
  expect(styles.dark.statsColor).toBe('rgb(246, 244, 239)');
  expect(styles.light.statsColor).toBe('rgb(25, 57, 47)');
  expect(styles.dark.openingWin).toBe('rgb(146, 228, 194)');
  expect(styles.light.openingWin).toBe('rgb(46, 85, 65)');
  expect(styles.dark.clubPlotStroke).toBe('rgb(143, 225, 189)');
  expect(styles.light.clubPlotStroke).toBe('rgb(61, 143, 99)');
  expect(styles.dark.clubPointFill).toBe('rgb(226, 198, 142)');
  expect(styles.light.clubPointFill).toBe('rgb(201, 146, 46)');
  expect(styles.dark.clubGridStroke).toBe('rgba(246, 244, 239, 0.14)');
  expect(styles.light.clubGridStroke).toBe('rgba(34, 90, 115, 0.12)');
  expect(styles.dark.openingBg).toContain('rgba(7, 18, 22');
  expect(styles.light.openingBg).toContain('rgb(255, 255, 255');
  expect(styles.dark.clubSectionBg).toContain('rgba(7, 18, 22');
  expect(styles.light.clubSectionBg).toBe('none');
  expect(styles.dark.stripeWins).toBe('rgb(118, 207, 169)');
  expect(styles.light.stripeWins).toBe('rgb(86, 174, 135)');
  for (const theme of ['dark', 'light']) {
    expect(styles[theme].stripeWins, `${theme} stripe visible`).not.toBe('rgba(0, 0, 0, 0)');
    expect(styles[theme].stripeWins, `${theme} stripe matches legend`).toBe(styles[theme].legendWins);
  }
});

test('profile cards fit mobile viewport at 390 and 360 in both themes', async ({ page }) => {
  await setupProfile(page, {
    handlers: {
      '/api/profile/statistics': (route, url) => route.fulfill({
        json: statsData(url.searchParams.get('mode') === 'pvp' ? 0 : 12),
      }),
    },
  });
  await page.goto('/profile');
  await expect(page.locator('.profile-stats .ps-kpis')).toBeVisible();

  const cardSelectors = [
    '.user-profile-card',
    '.user-profile-section',
    '.profile-stats',
    '.user-records',
    '.phase-accuracy',
    '.club--profile',
    '.opening-stats',
    '.user-profile-progress-section',
  ];

  for (const theme of ['dark', 'light']) {
    await page.evaluate((value) => localStorage.setItem('sfedu_theme', value), theme);
    for (const width of [390, 360]) {
      await page.setViewportSize({ width, height: 844 });
      await page.goto('/profile');
      await expect(page.locator('html')).toHaveAttribute('data-theme', theme);
      await expect(page.locator('.profile-stats .ps-kpis')).toBeVisible();
      await expect(page.locator('.opening-stats__families')).toBeVisible();
      await expect(page.locator('.user-records__activity')).toBeVisible();
      await expect(page.locator('.club--profile .club-hero')).toBeVisible();

      const layout = await page.evaluate((selectors) => {
        const pageElement = document.querySelector('.user-profile-page');
        const problems = [];
        for (const selector of selectors) {
          const elements = document.querySelectorAll(selector);
          if (!elements.length) problems.push(`missing ${selector}`);
          for (const element of elements) {
            const rect = element.getBoundingClientRect();
            if (rect.left < -0.5 || rect.right > window.innerWidth + 0.5) {
              problems.push(`${selector} outside viewport: ${Math.round(rect.left)}..${Math.round(rect.right)}`);
            }
            if (element.scrollWidth - element.clientWidth > 1) {
              problems.push(`${selector} scroll overflow ${element.scrollWidth - element.clientWidth}`);
            }
          }
        }
        const cardWidths = selectors
          .filter((selector) => selector !== '.user-profile-section')
          .map((selector) => document.querySelector(selector)?.getBoundingClientRect().width ?? null);
        return {
          innerWidth: window.innerWidth,
          docScroll: document.documentElement.scrollWidth,
          pageScroll: pageElement.scrollWidth,
          pageClient: pageElement.clientWidth,
          cardWidths,
          problems,
        };
      }, cardSelectors);

      expect(layout.docScroll, `${theme} ${width} document`).toBeLessThanOrEqual(width);
      expect(layout.pageScroll, `${theme} ${width} profile page`)
        .toBeLessThanOrEqual(layout.pageClient + 1);
      expect(layout.problems, `${theme} ${width}`).toEqual([]);
      for (const cardWidth of layout.cardWidths) {
        expect(cardWidth, `${theme} ${width} card width`).toBeGreaterThan(width - 30);
      }

      await page.locator('.profile-stats').getByRole('button', { name: 'PvP', exact: true }).click();
      await expect(page.locator('.profile-stats .ps-empty')).toBeVisible();
      const emptyLayout = await page.evaluate(() => ({
        pageScroll: document.querySelector('.user-profile-page').scrollWidth,
        pageClient: document.querySelector('.user-profile-page').clientWidth,
        statsScroll: document.querySelector('.profile-stats').scrollWidth,
        statsClient: document.querySelector('.profile-stats').clientWidth,
      }));
      expect(emptyLayout.pageScroll).toBeLessThanOrEqual(emptyLayout.pageClient + 1);
      expect(emptyLayout.statsScroll).toBeLessThanOrEqual(emptyLayout.statsClient + 1);
    }
  }
});

test('profile blocks expose pressed states and keyboard focus', async ({ page }) => {
  await setupProfile(page);
  await page.goto('/profile');

  const records = page.locator('.user-records--profile');
  await expect(records.getByRole('button', { name: '14 дней' })).toHaveAttribute('aria-pressed', 'true');
  await expect(records.getByRole('button', { name: '7 дней' })).toHaveAttribute('aria-pressed', 'false');
  await expect(records.getByRole('button', { name: 'Задачи', exact: true })).toHaveAttribute('aria-pressed', 'true');
  await records.locator('.user-record-chart__column').nth(2).click();
  await expect(records.locator('.user-record-chart__column').nth(2)).toHaveAttribute('aria-pressed', 'true');
  await expect(records.locator('.user-record-chart__column').nth(3)).toHaveAttribute('aria-pressed', 'false');

  const club = page.locator('.club--profile');
  const ratingSection = club.locator('section').nth(0);
  await expect(ratingSection.getByRole('button', { name: 'Всё время' })).toHaveAttribute('aria-pressed', 'true');
  await expect(ratingSection.getByLabel('Выбрать партию')).toBeVisible();
  await expect(club.locator('section').nth(1).getByRole('button', { name: '7 дней' }))
    .toHaveAttribute('aria-pressed', 'true');

  await expect(page.locator('.opening-stats')).toHaveAttribute('aria-label', 'Ваши дебюты');
  await expect(page.locator('.opening-stats__families')).toBeVisible();
  await expect(page.locator('.opening-stats').getByRole('list')).toBeVisible();
  const families = page.locator('.opening-stats__families');
  expect(await families.evaluate((el) => (
    el.getAttribute('aria-label') || el.getAttribute('aria-labelledby')
  ))).toBeTruthy();

  await page.keyboard.press('Tab');
  for (const selector of [
    '.club--profile button',
    '.user-records__tabs button',
    '.user-record-chart__column',
    '.profile-stats button',
  ]) {
    const element = page.locator(selector).first();
    await element.focus();
    const focus = await element.evaluate((el) => ({
      outlineStyle: getComputedStyle(el).outlineStyle,
      outlineWidth: parseFloat(getComputedStyle(el).outlineWidth),
      focusVisible: el.matches(':focus-visible'),
    }));
    expect(focus.focusVisible, selector).toBe(true);
    expect(focus.outlineStyle, selector).not.toBe('none');
    expect(focus.outlineWidth, selector).toBeGreaterThan(0);
  }
});

test('profile tolerates empty objects from every endpoint', async ({ page }) => {
  const pageErrors = [];
  page.on('pageerror', (error) => pageErrors.push(error.message));
  await setupProfile(page, { emptyResponses: true });
  await page.goto('/profile');

  await expect(page.locator('.profile-stats .ps-empty')).toBeVisible();
  await expect(page.locator('.user-records--profile')).toHaveAttribute('role', 'alert');
  await expect(page.locator('.user-records--profile')).toContainText('Не удалось загрузить статистику');
  await expect(page.locator('.phase-accuracy')).toContainText('Пока нет данных для графика');
  await expect(page.locator('.opening-stats')).toHaveAttribute('role', 'status');
  await expect(page.locator('.opening-stats')).toContainText('Пока нет партий с определённым дебютом');
  await expect(page.locator('.club--profile section').nth(0))
    .toContainText('В этом периоде пока нет завершённых встреч.');
  const reportSection = page.locator('.club--profile section').nth(1);
  await expect(reportSection).toContainText('Нет данных за выбранный период.');
  await expect(reportSection).not.toContainText('Загрузка…');
  await expect(page.locator('.user-profile-card')).toBeVisible();
  await expect(page.locator('#root')).not.toBeEmpty();
  expect(pageErrors).toEqual([]);
});

test('profile shows error states when every endpoint fails', async ({ page }) => {
  const pageErrors = [];
  page.on('pageerror', (error) => pageErrors.push(error.message));
  await setupProfile(page, { failAll: true });
  await page.goto('/profile');

  await expect(page.locator('.profile-stats .ps-error')).toHaveAttribute('role', 'alert');
  await expect(page.locator('.profile-stats .ps-error')).toContainText('Не удалось загрузить статистику.');
  await expect(page.locator('.profile-stats').getByRole('button', { name: 'Повторить' })).toBeVisible();
  await expect(page.locator('.user-records--profile')).toHaveAttribute('role', 'alert');
  await expect(page.locator('.phase-accuracy')).toContainText(
    'Не удалось загрузить оценки ходов. Попробуйте ещё раз.',
  );
  await expect(page.locator('.phase-accuracy').getByRole('button', { name: 'Повторить' })).toBeVisible();
  await expect(page.locator('.opening-stats')).toHaveAttribute('role', 'alert');
  await expect(page.locator('.opening-stats')).toContainText('Ошибка сервиса');
  await expect(page.locator('.club--profile section').nth(0)).toContainText('Ошибка сервиса');
  await expect(page.locator('.club--profile section').nth(1)).toContainText('Ошибка сервиса');
  await expect(page.locator('.user-profile-card')).toBeVisible();
  expect(pageErrors).toEqual([]);
});


test('club tolerates partial rating and parent report payloads', async ({ page }) => {
  const pageErrors = [];
  page.on('pageerror', (error) => pageErrors.push(error.message));
  await setupProfile(page, {
    handlers: {
      '/api/rating/history': (route) => route.fulfill({ json: { items: {} } }),
      '/api/profile/parent-report': (route) => route.fulfill({
        json: { period_days: 7, weakest_phase: 123 },
      }),
    },
  });

  await page.goto('/profile');
  const club = page.locator('.club--profile');
  const ratingSection = club.locator('section').nth(0);
  const reportSection = club.locator('section').nth(1);
  await expect(ratingSection).toContainText('В этом периоде пока нет завершённых встреч.');
  await expect(ratingSection.locator('.club-hero')).toHaveCount(0);
  await expect(reportSection).toContainText('Дней с занятиями 0 из 7');
  await expect(reportSection).toContainText('Победы 0');
  await expect(reportSection).toContainText('Ничьи 0');
  await expect(reportSection).toContainText('Поражения 0');
  await expect(reportSection).toContainText('Без подсказки решено 0 из 0');
  await expect(reportSection).not.toContainText('undefined');
  await expect(reportSection).not.toContainText('NaN');
  expect(pageErrors).toEqual([]);
});

test('club grid aligns with other profile cards on desktop', async ({ page }) => {
  await setupProfile(page);
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.goto('/profile');
  await expect(page.locator('.club--profile .club-hero')).toBeVisible();
  const layout = await page.evaluate(() => {
    const pick = (selector) => {
      const rect = document.querySelector(selector).getBoundingClientRect();
      return { left: Math.round(rect.left * 10) / 10, width: Math.round(rect.width * 10) / 10 };
    };
    return {
      club: pick('.club--profile'),
      stats: pick('.profile-stats'),
      opening: pick('.opening-stats'),
    };
  });
  expect(Math.abs(layout.club.left - layout.stats.left)).toBeLessThanOrEqual(1);
  expect(Math.abs(layout.club.width - layout.stats.width)).toBeLessThanOrEqual(1);
  expect(Math.abs(layout.club.left - layout.opening.left)).toBeLessThanOrEqual(1);
  expect(Math.abs(layout.club.width - layout.opening.width)).toBeLessThanOrEqual(1);
});

test('profile avatar can be updated and removed without losing the profile', async ({ page }) => {
  await setupProfile(page, { handlers: {
    '/api/avatars/me': route => route.fulfill({ json: { user: {
      ...user, avatar_url: route.request().method() === 'POST' ? '/crown-icon_4479655.png' : null,
    } } }),
  } });
  await page.goto('/profile');
  const editor = page.locator('.user-profile-avatar-editor');
  await editor.locator('input').setInputFiles('public/crown-icon_4479655.png');
  await expect(editor.locator('img')).toBeVisible();
  await expect(editor.getByRole('status')).toHaveText('Аватар обновлён.');
  expect(await editor.evaluate(el => el.scrollWidth <= el.clientWidth + 1)).toBe(true);
  await editor.getByRole('button', { name: 'Удалить аватар' }).click();
  await expect(editor.locator('img')).toHaveCount(0);
  await expect(editor.getByRole('status')).toHaveText('Аватар удалён.');
});

test('wheel stops at footer without scrolling the desktop document', async ({ page, isMobile }) => {
  await setupProfile(page);
  for (const path of ['/rewards', '/profile', '/gigacoins', '/']) {
    await page.goto(path);
    const footer = page.locator('.site-footer').last();
    await footer.waitFor({ state: 'attached' });
    const { width, height } = page.viewportSize();
    await page.mouse.move(width / 2, height * 0.7);
    await expect(async () => {
      await page.mouse.wheel(0, 10000);
      await expect(footer).toBeInViewport({ timeout: 500 });
    }).toPass({ timeout: 5000 });
    for (let i = 0; i < 3; i++) await page.mouse.wheel(0, 10000);
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    const bottom = await footer.evaluate(node => node.getBoundingClientRect().bottom);
    expect(bottom, path).toBeGreaterThanOrEqual(height - (isMobile ? 80 : 1));
    expect(bottom, path).toBeLessThanOrEqual(height + 1);
    if (!isMobile) expect(await page.evaluate(() => window.scrollY), path).toBe(0);
  }
});
