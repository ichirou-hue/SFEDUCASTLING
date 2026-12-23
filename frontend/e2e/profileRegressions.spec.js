import { test, expect } from '@playwright/test';

// Регрессионные тесты дефектов страницы /profile, найденных при QA.
// Воспроизводят баги среза 18:56 и должны проходить на исправленном коде.

const user = {
  id: 41,
  login: 'rook',
  nickname: 'Ладья',
  role: 'learner',
  elo: 1200,
  email: 'rook@example.com',
  onboarding_completed: true,
  rating_band: { rating_available: true, rating: 1200, current_band: { title: 'Любительский' } },
};

async function setup(page, profile = user, routes = {}) {
  await page.addInitScript((storedUser) => {
    localStorage.setItem('gigachess_access', 'mock-token');
    localStorage.setItem('gigachess_user', JSON.stringify(storedUser));
    localStorage.setItem('gigachess_last_ui_activity', String(Date.now()));
  }, profile);
  await page.route('**/api/**', (route) => {
    const url = new URL(route.request().url());
    if (url.pathname === '/api/auth/me') return route.fulfill({ json: { user: profile } });
    if (url.pathname in routes) {
      const value = routes[url.pathname];
      return typeof value === 'function' ? value(route, url) : route.fulfill({ json: value });
    }
    return route.fulfill({ json: {} });
  });
}

test('profile card keeps a long email inside the mobile viewport at 390/360', async ({ page }) => {
  const longEmailUser = {
    ...user,
    email: 'very.long.email.address.for.testing@example-domain.com',
  };
  await setup(page, longEmailUser);

  for (const width of [390, 360]) {
    await page.setViewportSize({ width, height: 844 });
    await page.goto('/profile');
    await expect(page.locator('.user-profile-card')).toBeVisible();
    const layout = await page.evaluate(() => {
      const pageElement = document.querySelector('.user-profile-page');
      const overflowing = [...document.querySelectorAll('.user-profile-stat')]
        .map((element) => Math.round(element.getBoundingClientRect().right))
        .filter((right) => right > window.innerWidth + 0.5);
      return {
        innerWidth: window.innerWidth,
        pageScroll: pageElement.scrollWidth,
        pageClient: pageElement.clientWidth,
        overflowing,
      };
    });
    expect.soft(layout.pageScroll, `width ${width}: page scrollWidth`)
      .toBeLessThanOrEqual(layout.pageClient + 1);
    expect.soft(layout.overflowing, `width ${width}: stat cards outside viewport`).toEqual([]);
  }
});

test('profile survives malformed phase-accuracy payload', async ({ page }) => {
  const pageErrors = [];
  page.on('pageerror', (error) => pageErrors.push(error.message));
  let payload = { games_analyzed: 1, phases: {} };
  await setup(page, user, {
    '/api/learning/phase-accuracy': (route) => route.fulfill({ json: payload }),
  });

  for (const value of [
    { games_analyzed: 1, phases: {} },
    { games_analyzed: 1, phases: [null] },
  ]) {
    payload = value;
    pageErrors.length = 0;
    await page.goto('/profile');
    await page.waitForTimeout(400);
    expect.soft(pageErrors, `payload ${JSON.stringify(value)} must not crash`).toEqual([]);
    expect.soft(
      await page.locator('.profile-stats').count(),
      `payload ${JSON.stringify(value)} keeps profile rendered`,
    ).toBe(1);
  }
});

test('profile survives null rows in records activity', async ({ page }) => {
  const pageErrors = [];
  page.on('pageerror', (error) => pageErrors.push(error.message));
  await setup(page, user, {
    '/api/learning/records': {
      records: { weekly_best_opponent_elo: null, longest_win_streak: 1, best_puzzle_streak: 1 },
      activity: { starts_on: '2026-12-01', ends_on: '2026-12-14', games: [null], puzzles: [null] },
    },
  });

  await page.goto('/profile');
  await page.waitForTimeout(400);
  expect.soft(pageErrors, 'null activity row must not crash the page').toEqual([]);
  expect.soft(await page.locator('.user-records').count(), 'profile keeps rendered').toBe(1);
});

test('club rating loading and parent report error are announced', async ({ page }) => {
  let releaseRating;
  const ratingGate = new Promise((resolve) => { releaseRating = resolve; });
  await setup(page, user, {
    '/api/rating/history': async (route) => {
      await ratingGate;
      return route.fulfill({ json: { rating: 1200, items: [] } });
    },
    '/api/profile/parent-report': (route) => route.fulfill({
      status: 500,
      json: { detail: 'Отчёт недоступен' },
    }),
  });

  await page.goto('/profile');
  const club = page.locator('.club--profile');
  const ratingSection = club.locator('section').nth(0);
  const reportSection = club.locator('section').nth(1);
  await expect(ratingSection).toContainText('Загрузка…');
  await expect(reportSection).toContainText('Отчёт недоступен');

  const loadingAnnounced = await ratingSection.evaluate((element) => (
    element.getAttribute('aria-busy') === 'true'
    || element.getAttribute('role') === 'status'
    || Boolean(element.querySelector('[role="status"]'))
  ));
  const errorAnnounced = await reportSection.evaluate((element) => (
    element.getAttribute('role') === 'alert' || Boolean(element.querySelector('[role="alert"]'))
  ));

  releaseRating();
  await expect(ratingSection).toContainText('В этом периоде пока нет завершённых встреч.');

  expect.soft(loadingAnnounced, 'rating loading state must expose aria-busy or role=status').toBe(true);
  expect.soft(errorAnnounced, 'parent report error must be announced with role=alert').toBe(true);
});

test('user records loading state is announced', async ({ page }) => {
  let releaseRecords;
  const recordsGate = new Promise((resolve) => { releaseRecords = resolve; });
  await setup(page, user, {
    '/api/learning/records': async (route) => {
      await recordsGate;
      return route.fulfill({
        json: {
          records: { weekly_best_opponent_elo: null, longest_win_streak: 0, best_puzzle_streak: 0 },
          activity: { starts_on: '2026-12-01', ends_on: '2026-12-14', games: [], puzzles: [] },
        },
      });
    },
  });

  await page.goto('/profile');
  const records = page.locator('.user-records--profile');
  await expect(records).toContainText('Загружаем статистику…');
  const loadingAnnounced = await records.evaluate((element) => (
    element.getAttribute('aria-busy') === 'true'
    || element.getAttribute('role') === 'status'
    || Boolean(element.querySelector('[role="status"]'))
  ));

  releaseRecords();
  await expect(records).toContainText('Активность и серии');
  expect.soft(loadingAnnounced, 'records loading state must expose aria-busy or role=status').toBe(true);
});

test('opening stats does not append percent sign to a missing win_percent', async ({ page }) => {
  await setup(page, user, {
    '/api/learning/opening-stats': {
      total_games: 2,
      without_opening: 0,
      families: [
        {
          family: 'Дебют без процента',
          eco: 'A00',
          games: 2,
          wins: 1,
          draws: 0,
          losses: 1,
          as_white: 1,
          as_black: 1,
        },
      ],
    },
  });

  await page.goto('/profile');
  const block = page.locator('.opening-stats');
  await expect(block.locator('.opening-stats__family')).toHaveCount(1);
  await expect(block.locator('.opening-stats__win')).not.toHaveText('—%');
});

test('profile tolerates malformed phase-accuracy details and comparisons', async ({ page }) => {
  const pageErrors = [];
  page.on('pageerror', (error) => pageErrors.push(error.message));
  let payload = null;
  await setup(page, user, {
    '/api/learning/phase-accuracy': (route) => route.fulfill({ json: payload }),
  });

  for (const value of [
    {
      games_analyzed: 1,
      phases: [
        {
          key: 'opening',
          label: 'Дебют',
          accuracy_percent: 80,
          moves_scored: 0,
          moves_evaluated: 8,
          errors: { inaccuracy: 'x', mistake: null, blunder: [] },
          errors_per_100_moves: {},
          topic_evidence: [null, { slug: 'tactics', title: null, errors: '2' }],
        },
      ],
      comparisons: {},
    },
    {
      games_analyzed: 1,
      phases: [{ key: 'opening', label: 'Дебют' }],
      comparisons: [
        {
          days: 30,
          previous_start: 5,
          previous_end: null,
          start: {},
          end: '',
          phases: [null, { key: 'opening', previous: {}, current: 'x', delta: {} }],
        },
      ],
    },
  ]) {
    payload = value;
    pageErrors.length = 0;
    await page.goto('/profile');
    await page.waitForTimeout(300);
    expect.soft(pageErrors, `payload ${JSON.stringify(value)} must not crash`).toEqual([]);
    expect.soft(
      await page.locator('.profile-stats').count(),
      `payload ${JSON.stringify(value)} keeps profile rendered`,
    ).toBe(1);
  }

  payload = {
    games_analyzed: 1,
    phases: [{ key: 'opening', label: 'Дебют', moves_scored: 0, moves_evaluated: 8 }],
  };
  await page.goto('/profile');
  await expect(page.locator('.phase-accuracy__summary-item').first()).toContainText('8 ходов');
});

test('long linked chess nickname stays inside the mobile card', async ({ page }) => {
  const username = 'abcdefghijklmnopqrstuvwxyz1234567';
  await setup(page, user, {
    '/api/chess-profile/linked': {
      items: [{
        platform: 'chesscom',
        username,
        rating: 1500,
        rating_type: 'rapid',
        verification_status: 'verified',
      }],
    },
    '/api/auth/oauth/providers': { lichess: { oauth: true }, chesscom: { oauth: false } },
  });

  for (const width of [390, 360]) {
    await page.setViewportSize({ width, height: 844 });
    await page.goto('/profile');
    await expect(page.locator('.chess-account-card__username', { hasText: username })).toBeVisible();
    const layout = await page.evaluate(() => {
      const card = document.querySelector('.user-profile-card');
      const pageElement = document.querySelector('.user-profile-page');
      return {
        cardScroll: card.scrollWidth,
        cardClient: card.clientWidth,
        pageScroll: pageElement.scrollWidth,
        pageClient: pageElement.clientWidth,
      };
    });
    expect.soft(layout.cardScroll, `width ${width}: profile card`).toBeLessThanOrEqual(layout.cardClient + 1);
    expect.soft(layout.pageScroll, `width ${width}: profile page`).toBeLessThanOrEqual(layout.pageClient + 1);
  }
});

test('chess accounts show a loading state instead of false disconnected cards', async ({ page }) => {
  let releaseLinked;
  const linkedGate = new Promise((resolve) => { releaseLinked = resolve; });
  await setup(page, user, {
    '/api/chess-profile/linked': async (route) => {
      await linkedGate;
      return route.fulfill({
        json: {
          items: [{
            platform: 'lichess',
            username: 'rook_chess',
            rating: 1340,
            rating_type: 'rapid',
            verification_status: 'verified',
          }],
        },
      });
    },
    '/api/auth/oauth/providers': { lichess: { oauth: true }, chesscom: { oauth: false } },
  });

  await page.goto('/profile');
  const list = page.locator('.chess-accounts-section__list');
  await expect(list).toHaveAttribute('aria-busy', 'true');
  await expect(list.locator('.chess-account-skeleton')).toHaveCount(2);
  await expect(page.locator('.chess-accounts-section')).not.toContainText('Не подключён');
  await expect(list.getByRole('status')).toContainText('Загружаем шахматные аккаунты…');

  releaseLinked();
  await expect(list).toHaveAttribute('aria-busy', 'false');
  await expect(page.locator('.chess-account-card__username', { hasText: 'rook_chess' })).toBeVisible();
});

test('profile card stats and top bar fit at 768px', async ({ page }) => {
  await page.setViewportSize({ width: 768, height: 1024 });
  await setup(page, user, {
    '/api/profile/statistics': {
      games: 3,
      wins: 1,
      losses: 2,
      draws: 0,
      by_mode: { maia3: 3 },
      win_percent: 33.3,
      moves: 60,
      analyzed: 3,
      brilliant: 0,
      pending: [],
      undated: 0,
      invalid: 0,
      records: { streak: 1, most_brilliant: 0, best_bot: 900, fastest_mate: 30 },
      accuracy: [],
      rating: 1200,
      peak: 1265,
    },
  });
  await page.goto('/profile');
  await expect(page.locator('.profile-stats .ps-kpis')).toBeVisible();
  const layout = await page.evaluate(() => {
    const top = document.querySelector('.top-bar');
    const values = [...document.querySelectorAll('.user-profile-stat strong')].map((el) => ({
      text: el.textContent,
      scroll: el.scrollWidth,
      client: el.clientWidth,
    }));
    return {
      topScroll: top.scrollWidth,
      topClient: top.clientWidth,
      values,
    };
  });
  expect(layout.topScroll, 'top bar at 768').toBeLessThanOrEqual(layout.topClient + 1);
  for (const value of layout.values) {
    expect(value.scroll, `${value.text} truncated`).toBeLessThanOrEqual(value.client + 1);
  }
});

test('activity chart uses compact counts for four-digit values on mobile', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const days = Array.from({ length: 14 }, (_, i) => ({
    date: `2026-12-${String(i + 1).padStart(2, '0')}`,
    wins: 0,
    draws: 0,
    losses: 0,
    correct: i === 13 ? 1887 : 0,
    incorrect: 0,
  }));
  await setup(page, user, {
    '/api/learning/records': {
      records: { weekly_best_opponent_elo: null, longest_win_streak: 0, best_puzzle_streak: 0 },
      activity: { starts_on: days[0].date, ends_on: days[13].date, games: days, puzzles: days },
    },
  });
  await page.goto('/profile');
  const records = page.locator('.user-records--profile');
  await expect(records.locator('.user-record-chart__column')).toHaveCount(14);
  await expect(records.locator('.user-record-chart__column').last().locator('.user-record-chart__count'))
    .toHaveText('1,9k');
  const overlaps = await records.locator('.user-record-chart__plot').evaluate((plot) => {
    const counts = [...plot.querySelectorAll('.user-record-chart__count')]
      .map((el) => el.getBoundingClientRect())
      .filter((rect) => rect.width > 0);
    let hits = 0;
    for (let i = 1; i < counts.length; i += 1) {
      if (counts[i].left < counts[i - 1].right - 0.5) hits += 1;
    }
    return hits;
  });
  expect(overlaps).toBe(0);
});
