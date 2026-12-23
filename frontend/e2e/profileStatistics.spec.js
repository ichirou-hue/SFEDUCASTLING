import { test, expect } from '@playwright/test';

const user = {
  id: 41,
  login: 'rook',
  nickname: 'Ладья',
  role: 'learner',
  elo: 1200,
  onboarding_completed: true,
  rating_band: { rating_available: true, rating: 1200, current_band: { title: 'Любительский' } },
};

function stats(overrides = {}) {
  return {
    games: 12,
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
    ...overrides,
  };
}

async function setupProfile(page, statisticsHandler, routes = {}) {
  await page.addInitScript((profile) => {
    localStorage.setItem('gigachess_access', 'mock-token');
    localStorage.setItem('gigachess_user', JSON.stringify(profile));
    localStorage.setItem('gigachess_last_ui_activity', String(Date.now()));
  }, user);
  await page.route('**/api/**', async (route) => {
    const url = new URL(route.request().url());
    if (
      url.pathname === '/api/profile/statistics'
      || url.pathname.startsWith('/api/profile/statistics/analyze/')
    ) {
      return statisticsHandler(route, url);
    }
    if (url.pathname === '/api/auth/me') {
      return route.fulfill({ json: { user } });
    }
    if (url.pathname in routes) {
      const value = routes[url.pathname];
      return typeof value === 'function' ? value(route, url) : route.fulfill({ json: value });
    }
    if (url.pathname === '/api/learning/phase-accuracy') {
      return route.fulfill({ json: { games_analyzed: 0, phases: [] } });
    }
    if (url.pathname === '/api/learning/records') {
      return route.fulfill({
        json: {
          records: { weekly_best_opponent_elo: null, longest_win_streak: 0, best_puzzle_streak: 0 },
          activity: { starts_on: '2026-12-01', ends_on: '2026-12-14', games: [], puzzles: [] },
        },
      });
    }
    return route.fulfill({ json: {} });
  });
}

test('profile statistics filters update data and show empty state', async ({ page }) => {
  const requests = [];
  await setupProfile(page, async (route, url) => {
    const mode = url.searchParams.get('mode');
    const period = url.searchParams.get('period');
    requests.push({ mode, period });
    if (mode === 'pvp') {
      return route.fulfill({ json: stats({ games: 0, wins: 0, losses: 0, draws: 0, by_mode: {}, win_percent: null, pending: [] }) });
    }
    if (mode === 'maia3') {
      return route.fulfill({ json: stats({ games: 7, wins: 4, losses: 2, draws: 1, by_mode: { maia3: 7 }, win_percent: 57.1 }) });
    }
    if (period === '30') {
      return route.fulfill({ json: stats({ games: 3, wins: 2, losses: 1, draws: 0, win_percent: 66.7 }) });
    }
    return route.fulfill({ json: stats() });
  });

  await page.goto('/profile');
  const block = page.locator('.profile-stats');
  await expect(block.locator('.ps-kpis dd').first()).toHaveText('12');
  await expect(block.getByRole('button', { name: 'Все партии', exact: true })).toHaveAttribute('aria-pressed', 'true');

  await block.getByRole('button', { name: 'Maia', exact: true }).click();
  await expect(block.locator('.ps-kpis dd').first()).toHaveText('7');
  await expect(block.getByRole('button', { name: 'Maia', exact: true })).toHaveAttribute('aria-pressed', 'true');

  await block.getByRole('button', { name: 'PvP', exact: true }).click();
  await expect(block.locator('.ps-empty')).toContainText('В режиме «PvP» пока нет завершённых партий.');
  await expect(block.locator('.ps-kpis')).toHaveCount(0);
  await expect(block.getByRole('button', { name: 'PvP', exact: true })).toHaveAttribute('aria-pressed', 'true');

  await block.getByRole('button', { name: 'Все партии', exact: true }).click();
  await block.getByLabel('Период статистики').selectOption('30');
  await expect(block.locator('.ps-kpis dd').first()).toHaveText('3');

  expect(requests).toContainEqual({ mode: 'maia3', period: 'all' });
  expect(requests).toContainEqual({ mode: 'pvp', period: 'all' });
  expect(requests).toContainEqual({ mode: 'all', period: '30' });
});

test('profile statistics keeps layout while updating and retries after error', async ({ page }) => {
  let calls = 0;
  let releaseMaia;
  const maiaGate = new Promise((resolve) => { releaseMaia = resolve; });
  await setupProfile(page, async (route, url) => {
    calls += 1;
    if (calls === 1) {
      return route.fulfill({ status: 500, json: { detail: 'Сервис недоступен' } });
    }
    if (url.searchParams.get('mode') === 'maia3') {
      await maiaGate;
      return route.fulfill({ json: stats({ games: 7 }) });
    }
    return route.fulfill({ json: stats() });
  });

  await page.goto('/profile');
  const block = page.locator('.profile-stats');
  await expect(block.getByRole('alert')).toContainText('Не удалось загрузить статистику.');
  await block.getByRole('button', { name: 'Повторить' }).click();
  await expect(block.locator('.ps-kpis dd').first()).toHaveText('12');

  await block.getByRole('button', { name: 'Maia', exact: true }).click();
  await expect.poll(() => isBusy(block)).toBe(true);
  await expect(block.locator('.ps-content')).toHaveClass(/is-updating/);
  await expect(block.locator('.ps-kpis dd').first()).toHaveText('12');
  releaseMaia();
  await expect(block.locator('.ps-kpis dd').first()).toHaveText('7');
  await expect.poll(() => isBusy(block)).toBe(false);
});

test('profile statistics survives incomplete response without crashing profile', async ({ page }) => {
  await setupProfile(page, (route) => route.fulfill({ json: {} }));
  await page.goto('/profile');
  const block = page.locator('.profile-stats');
  await expect(block.locator('.ps-empty')).toBeVisible();
  await expect(page.locator('.phase-accuracy')).toBeVisible();
});

const MODES = [
  ['all', 'Все партии'],
  ['maia3', 'Maia'],
  ['pvp', 'PvP'],
  ['tournament', 'Турнир'],
];
const PERIODS = ['all', '7', '30', '90'];
const MODE_TITLES = Object.fromEntries(MODES);
const ruNumber = (value) => value.toLocaleString('ru-RU');
const ruPct = (value) => `${value.toLocaleString('ru-RU', { maximumFractionDigits: 1 })}%`;
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const isBusy = (locator) => locator.evaluate((el) => (
  el.getAttribute('aria-busy') === 'true'
  || Boolean(el.querySelector('[aria-busy="true"]'))
));

function matrixStats(mode, period) {
  const i = 1 + MODES.findIndex(([key]) => key === mode) * 4 + PERIODS.indexOf(period);
  const games = 10 + i;
  const wins = 1 + (i % 4);
  const draws = 1 + (i % 3);
  const losses = games - wins - draws;
  const byMode = mode === 'all'
    ? { maia3: i, pvp: i + 1, tournament: i + 2 }
    : { [mode]: games };
  const keys = ['opening', 'middlegame', 'endgame', 'overall'];
  const titles = ['Дебют', 'Миттельшпиль', 'Эндшпиль', 'Вся партия'];
  return {
    games,
    wins,
    draws,
    losses,
    by_mode: byMode,
    win_percent: Math.round((wins / games) * 1000) / 10,
    moves: 100 + i,
    analyzed: games - 1,
    brilliant: i,
    pending: [],
    undated: 0,
    invalid: 0,
    records: {
      streak: i,
      most_brilliant: 10 + i,
      best_bot: 100 + i,
      best_player: 200 + i,
      fastest_mate: 30 + i,
    },
    accuracy: titles.map((title, index) => ({
      key: keys[index],
      title,
      moves: 5 + i + index,
      percent: 40 + i + index,
      best: 50 + i + index,
      minimum: [8, 10, 5, 20][index],
    })),
    rating: 900 + i,
    peak: 910 + i,
  };
}

function emptyMessage(mode, period) {
  if (mode === 'all' && period === 'all') {
    return 'Завершите первую партию с Maia, PvP или в турнире — статистика появится здесь.';
  }
  if (mode === 'all') return `За последние ${period} дней нет завершённых партий.`;
  if (period === 'all') return `В режиме «${MODE_TITLES[mode]}» пока нет завершённых партий.`;
  return `В режиме «${MODE_TITLES[mode]}» за последние ${period} дней нет завершённых партий.`;
}

async function expectMatrixCombo(block, mode, period) {
  const i = 1 + MODES.findIndex(([key]) => key === mode) * 4 + PERIODS.indexOf(period);
  const data = matrixStats(mode, period);

  for (const [key, title] of MODES) {
    await expect(block.getByRole('button', { name: title, exact: true })).toHaveAttribute(
      'aria-pressed',
      key === mode ? 'true' : 'false',
    );
  }
  await expect(block.getByLabel('Период статистики')).toHaveValue(period);

  const kpis = block.locator('.ps-kpis > div');
  await expect(kpis).toHaveCount(4);
  await expect(kpis.nth(0).locator('dd')).toHaveText(ruNumber(data.games));
  await expect(kpis.nth(0).locator('small')).toHaveText(`Свои ходы · ${ruNumber(data.moves)}`);
  await expect(kpis.nth(1).locator('dd')).toHaveText(ruPct(data.win_percent));
  await expect(kpis.nth(1).locator('small')).toHaveText(`Победы · ${data.wins} из ${data.games}`);
  await expect(kpis.nth(2).locator('dd')).toContainText(`◆ ${ruNumber(data.brilliant)}`);
  await expect(kpis.nth(3).locator('dd')).toHaveText(ruNumber(data.rating));
  await expect(kpis.nth(3).locator('small')).toHaveText(`Максимум · ${ruNumber(data.peak)}`);

  await expect(block.locator('.ps-results > span.wins b')).toHaveText(String(data.wins));
  await expect(block.locator('.ps-results > span.draws b')).toHaveText(String(data.draws));
  await expect(block.locator('.ps-results > span.losses b')).toHaveText(String(data.losses));

  const byMode = block.locator('.ps-by-mode');
  if (mode === 'all') {
    await expect(byMode).toBeVisible();
    await expect(byMode).toContainText(`Maia ${i}`);
    await expect(byMode).toContainText(`PvP ${i + 1}`);
    await expect(byMode).toContainText(`Турнир ${i + 2}`);
  } else {
    await expect(byMode).toHaveCount(0);
  }

  const rows = block.locator('.ps-table tbody tr');
  await expect(rows).toHaveCount(4);
  for (let index = 0; index < 4; index += 1) {
    const source = data.accuracy[index];
    const row = rows.nth(index);
    await expect(row.locator('th')).toHaveText(source.title);
    await expect(row.locator('.ps-col-moves')).toHaveText(String(source.moves));
    await expect(row.locator('.ps-accuracy-value')).toHaveText(ruPct(source.percent));
    await expect(row.locator('.ps-col-best')).toHaveText(ruPct(source.best));
    expect(await row.locator('.ps-meter i').evaluate((el) => el.style.width)).toBe(`${source.percent}%`);
  }

  const recordValue = (label) =>
    block.locator('.ps-records > div').filter({ hasText: label }).locator('dd');
  await expect(recordValue('Побед подряд')).toHaveText(String(data.records.streak));
  await expect(recordValue('Бриллиантов за партию')).toHaveText(String(data.records.most_brilliant));
  await expect(recordValue('Самый быстрый мат, ходов')).toHaveText(String(data.records.fastest_mate));
  const botRow = block.locator('.ps-records > div').filter({ hasText: 'Сильнейший побеждённый бот' });
  const playerRow = block.locator('.ps-records > div').filter({ hasText: 'Сильнейший побеждённый игрок' });
  if (mode === 'pvp') {
    await expect(botRow).toHaveCount(0);
    await expect(playerRow.locator('dd')).toHaveText(`${data.records.best_player} Elo`);
  } else if (mode === 'all') {
    await expect(botRow.locator('dd')).toHaveText(`${data.records.best_bot} Elo`);
    await expect(playerRow.locator('dd')).toHaveText(`${data.records.best_player} Elo`);
  } else {
    await expect(botRow.locator('dd')).toHaveText(`${data.records.best_bot} Elo`);
    await expect(playerRow).toHaveCount(0);
  }

  await expect(block.locator('.ps-foot')).toContainText(
    `Полностью разобрано партий ${data.analyzed} из ${data.games}`,
  );
  await expect(block.getByRole('button', { name: /Разобрать оставшиеся/ })).toHaveCount(0);
  expect(await isBusy(block)).toBe(false);
  await expect(block.locator('.ps-content')).not.toHaveClass(/is-updating/);
}

test('profile statistics updates every KPI for all modes and periods', async ({ page }) => {
  const requests = [];
  await setupProfile(page, async (route, url) => {
    const mode = url.searchParams.get('mode');
    const period = url.searchParams.get('period');
    requests.push(`${mode}:${period}`);
    return route.fulfill({ json: matrixStats(mode, period) });
  });

  await page.goto('/profile');
  const block = page.locator('.profile-stats');
  await expectMatrixCombo(block, 'all', 'all');

  for (const period of ['7', '30', '90']) {
    await block.getByLabel('Период статистики').selectOption(period);
    await expectMatrixCombo(block, 'all', period);
  }
  for (const mode of ['maia3', 'pvp', 'tournament']) {
    await block.getByRole('button', { name: MODE_TITLES[mode], exact: true }).click();
    for (const period of ['all', '7', '30', '90']) {
      await block.getByLabel('Период статистики').selectOption(period);
      await expectMatrixCombo(block, mode, period);
    }
  }

  const uniqueQueries = new Set(requests);
  for (const [mode] of MODES) {
    for (const period of PERIODS) {
      expect(uniqueQueries.has(`${mode}:${period}`), `query ${mode}:${period}`).toBe(true);
    }
  }
  expect(requests[0]).toBe('all:all');
});

test('profile statistics shows filter-specific empty state for every mode and period', async ({ page }) => {
  await setupProfile(page, (route) => route.fulfill({
    json: stats({
      games: 0, wins: 0, draws: 0, losses: 0, by_mode: {}, win_percent: null, records: {}, accuracy: [],
    }),
  }));

  await page.goto('/profile');
  const block = page.locator('.profile-stats');

  async function expectEmpty(mode, period) {
    await expect(block.getByRole('button', { name: MODE_TITLES[mode], exact: true }))
      .toHaveAttribute('aria-pressed', 'true');
    await expect(block.getByLabel('Период статистики')).toHaveValue(period);
    const empty = block.locator('.ps-empty');
    await expect(empty).toBeVisible();
    await expect(empty).toHaveAttribute('role', 'status');
    await expect(empty).toContainText('Нет завершённых партий');
    await expect(empty.locator('p')).toHaveText(emptyMessage(mode, period));
    await expect(block.locator('.ps-kpis')).toHaveCount(0);
    await expect(block.locator('.ps-foot')).toHaveCount(0);
    await expect(block.locator('.ps-table')).toHaveCount(0);
    await expect(block.locator('.ps-by-mode')).toHaveCount(0);
    expect(await isBusy(block)).toBe(false);
  }

  await expectEmpty('all', 'all');
  for (const period of ['7', '30', '90']) {
    await block.getByLabel('Период статистики').selectOption(period);
    await expectEmpty('all', period);
  }
  for (const mode of ['maia3', 'pvp', 'tournament']) {
    await block.getByRole('button', { name: MODE_TITLES[mode], exact: true }).click();
    for (const period of ['all', '7', '30', '90']) {
      await block.getByLabel('Период статистики').selectOption(period);
      await expectEmpty(mode, period);
    }
  }
});

test('profile statistics ignores stale responses on fast clicks and period changes', async ({ page }) => {
  const requests = [];
  let releaseInitial;
  let releaseMaia;
  let releaseWeek;
  const initialGate = new Promise((resolve) => { releaseInitial = resolve; });
  const maiaGate = new Promise((resolve) => { releaseMaia = resolve; });
  const weekGate = new Promise((resolve) => { releaseWeek = resolve; });
  let allAllCalls = 0;
  await setupProfile(page, async (route, url) => {
    const mode = url.searchParams.get('mode');
    const period = url.searchParams.get('period');
    requests.push(`${mode}:${period}`);
    if (mode === 'all' && period === 'all') {
      allAllCalls += 1;
      if (allAllCalls === 1) await initialGate;
      return route.fulfill({ json: stats({ games: 12 }) });
    }
    if (mode === 'maia3') {
      await maiaGate;
      return route.fulfill({ json: stats({ games: 7 }) });
    }
    if (mode === 'pvp') {
      return route.fulfill({ json: stats({ games: 4, by_mode: { pvp: 4 } }) });
    }
    if (period === '7') {
      await weekGate;
      return route.fulfill({ json: stats({ games: 70 }) });
    }
    if (period === '30') {
      return route.fulfill({ json: stats({ games: 30 }) });
    }
    return route.fulfill({ json: stats() });
  });

  await page.goto('/profile');
  const block = page.locator('.profile-stats');
  // Initial slow request: the user changes filter before it finishes.
  await expect.poll(() => isBusy(block)).toBe(true);
  await block.getByRole('button', { name: 'PvP', exact: true }).click();
  await expect(block.locator('.ps-kpis dd').first()).toHaveText('4');
  await expect(block.getByRole('button', { name: 'PvP', exact: true })).toHaveAttribute('aria-pressed', 'true');
  releaseInitial();
  await page.waitForTimeout(100);
  await expect(block.locator('.ps-kpis dd').first()).toHaveText('4');
  expect(await isBusy(block)).toBe(false);

  const observeKpi = () => block.evaluate((el) => {
    window.__kpiMutations = [];
    const target = el.querySelector('.ps-kpis dd');
    new MutationObserver(() => window.__kpiMutations.push(target.textContent.trim()))
      .observe(target, { characterData: true, childList: true, subtree: true });
  });

  // Mode race: slow Maia must not overwrite fast PvP.
  await observeKpi();
  await block.getByRole('button', { name: 'Maia', exact: true }).click();
  await block.getByRole('button', { name: 'PvP', exact: true }).click();
  await expect(block.locator('.ps-kpis dd').first()).toHaveText('4');
  releaseMaia();
  await page.waitForTimeout(100);
  await expect(block.locator('.ps-kpis dd').first()).toHaveText('4');
  expect(await page.evaluate(() => window.__kpiMutations)).not.toContain('7');

  // Return to all modes before checking the period race.
  await block.getByRole('button', { name: 'Все партии', exact: true }).click();
  await expect(block.locator('.ps-kpis dd').first()).toHaveText('12');

  // Period race: slow 7 days must not overwrite fast 30 days.
  await observeKpi();
  await block.getByLabel('Период статистики').selectOption('7');
  await block.getByLabel('Период статистики').selectOption('30');
  await expect(block.locator('.ps-kpis dd').first()).toHaveText('30');
  releaseWeek();
  await page.waitForTimeout(100);
  await expect(block.locator('.ps-kpis dd').first()).toHaveText('30');
  expect(await page.evaluate(() => window.__kpiMutations)).not.toContain('70');

  expect(requests[0]).toBe('all:all');
  expect(requests).toContain('pvp:all');
  expect(requests).toContain('maia3:all');
  expect(requests).toContain('all:7');
  expect(requests).toContain('all:30');
});

test('profile statistics shows skeleton initially and keeps layout while updating', async ({ page }) => {
  let releaseInitial;
  let releaseMaia;
  const initialGate = new Promise((resolve) => { releaseInitial = resolve; });
  const maiaGate = new Promise((resolve) => { releaseMaia = resolve; });
  await setupProfile(page, async (route, url) => {
    if (url.searchParams.get('mode') === 'maia3') {
      await maiaGate;
      return route.fulfill({ json: stats({ games: 7 }) });
    }
    await initialGate;
    return route.fulfill({ json: stats() });
  });

  await page.goto('/profile');
  const block = page.locator('.profile-stats');
  await expect(block.locator('.ps-skeleton')).toBeVisible();
  await expect.poll(() => isBusy(block)).toBe(true);
  await expect(block.locator('.ps-sr')).toHaveText('Загружаем статистику: Все партии, Всё время…');
  const skeletonBox = await block.boundingBox();
  expect(skeletonBox.height).toBeGreaterThan(150);

  releaseInitial();
  await expect(block.locator('.ps-kpis dd').first()).toHaveText('12');
  await expect.poll(() => isBusy(block)).toBe(false);
  await expect(block.locator('.ps-skeleton')).toHaveCount(0);
  await expect(block.locator('.ps-sr')).not.toContainText('Загружаем статистику');

  const before = await block.boundingBox();
  await block.getByRole('button', { name: 'Maia', exact: true }).click();
  await expect.poll(() => isBusy(block)).toBe(true);
  await expect(block.locator('.ps-content')).toHaveClass(/is-updating/);
  await expect(block.locator('.ps-kpis')).toHaveCount(1);
  await expect(block.locator('.ps-kpis dd').first()).toHaveText('12');
  await expect(block.locator('.ps-sr')).toHaveText('Загружаем статистику: Maia, Всё время…');
  const during = await block.boundingBox();
  expect(during.height).toBeGreaterThan(before.height * 0.85);
  expect(Math.abs(during.width - before.width)).toBeLessThanOrEqual(1);

  releaseMaia();
  await expect(block.locator('.ps-kpis dd').first()).toHaveText('7');
  await expect.poll(() => isBusy(block)).toBe(false);
  await expect(block.locator('.ps-content')).not.toHaveClass(/is-updating/);
});

test('profile statistics retries failed filter with the same query', async ({ page }) => {
  const requests = [];
  let fail = true;
  await setupProfile(page, async (route, url) => {
    const mode = url.searchParams.get('mode');
    const period = url.searchParams.get('period');
    requests.push(`${mode}:${period}`);
    if (mode === 'maia3' && period === '30' && fail) {
      return route.fulfill({ status: 500, json: { detail: 'Сервис недоступен' } });
    }
    if (mode === 'maia3' && period === '30') {
      return route.fulfill({ json: stats({ games: 8 }) });
    }
    if (mode === 'maia3') return route.fulfill({ json: stats({ games: 7 }) });
    if (period === '30') return route.fulfill({ json: stats({ games: 3 }) });
    return route.fulfill({ json: stats() });
  });

  await page.goto('/profile');
  const block = page.locator('.profile-stats');
  await expect(block.locator('.ps-kpis dd').first()).toHaveText('12');

  await block.getByRole('button', { name: 'Maia', exact: true }).click();
  await block.getByLabel('Период статистики').selectOption('30');
  const alert = block.getByRole('alert');
  await expect(alert).toContainText('Не удалось загрузить статистику.');
  await expect(block.getByRole('button', { name: 'Повторить' })).toBeVisible();
  expect(await isBusy(block)).toBe(false);
  expect(requests.filter((item) => item === 'maia3:30')).toHaveLength(1);

  fail = false;
  await alert.getByRole('button', { name: 'Повторить' }).click();
  await expect(block.locator('.ps-kpis dd').first()).toHaveText('8');
  await expect(block.getByRole('alert')).toHaveCount(0);
  await expect.poll(() => isBusy(block)).toBe(false);
  expect(requests.filter((item) => item === 'maia3:30')).toHaveLength(2);
});

test('profile statistics analyzes pending matches one by one and refreshes data', async ({ page }) => {
  const posts = [];
  let statsCalls = 0;
  const pending = [
    { mode: 'maia3', number: 12 },
    { mode: 'pvp', number: 7 },
    { mode: 'tournament', number: 3 },
  ];
  await page.addInitScript(() => {
    window.__reviewsUpdated = 0;
    window.addEventListener('sfedu-reviews-updated', () => { window.__reviewsUpdated += 1; });
  });
  const postGates = [];
  const waitPostGate = () => new Promise((resolve) => postGates.push(resolve));
  await setupProfile(page, async (route, url) => {
    if (url.pathname === '/api/profile/statistics') {
      statsCalls += 1;
      if (statsCalls === 1) {
        return route.fulfill({ json: stats({ games: 12, analyzed: 10, pending }) });
      }
      return route.fulfill({ json: stats({ games: 13, analyzed: 13, pending: [] }) });
    }
    posts.push(url.pathname);
    await waitPostGate();
    return route.fulfill({ json: { analyzed: true } });
  });

  await page.goto('/profile');
  const block = page.locator('.profile-stats');
  await expect(block.locator('.ps-foot')).toContainText('Полностью разобрано партий 10 из 12');
  await expect(block.getByRole('button', { name: 'Разобрать оставшиеся · 3' })).toBeVisible();

  await block.locator('.ps-foot details summary').click();
  const minimumNote = block.locator('.ps-foot details p').filter({ hasText: 'минимум собственных ходов' });
  await expect(minimumNote).toBeVisible();
  await expect(minimumNote).toContainText(
    'минимум собственных ходов по этапам — дебют 8, миттельшпиль 10, эндшпиль 5, вся партия 20',
  );

  const runButton = block.getByRole('button', { name: 'Разобрать оставшиеся · 3' });
  await runButton.focus();
  await page.keyboard.press('Enter');
  await expect(block.locator('.ps-foot [role="status"]')).toContainText('Разбираем партию 1 из 3…');
  const stopButton = block.getByRole('button', { name: 'Остановить после партии' });
  await expect(stopButton).toBeVisible();
  await expect(stopButton).toBeFocused();
  for (const name of ['Все партии', 'Maia', 'PvP', 'Турнир']) {
    await expect(block.getByRole('button', { name, exact: true })).toBeDisabled();
  }
  await expect(block.getByLabel('Период статистики')).toBeDisabled();
  await expect.poll(() => postGates.length).toBe(1);
  postGates.shift()();
  await expect(block.locator('.ps-foot [role="status"]')).toContainText('Разбираем партию 2 из 3…');
  await expect.poll(() => postGates.length).toBe(1);
  postGates.shift()();
  await expect(block.locator('.ps-foot [role="status"]')).toContainText('Разбираем партию 3 из 3…');
  await expect.poll(() => postGates.length).toBe(1);
  postGates.shift()();
  await expect(block.locator('.ps-foot')).toContainText(
    'Полностью разобрано партий 13 из 13',
    { timeout: 5000 },
  );

  expect(posts).toEqual([
    '/api/profile/statistics/analyze/maia3/12',
    '/api/profile/statistics/analyze/pvp/7',
    '/api/profile/statistics/analyze/tournament/3',
  ]);
  expect(statsCalls).toBe(2);
  await expect(block.getByRole('button', { name: /Разобрать оставшиеся/ })).toHaveCount(0);
  await expect(block.getByRole('button', { name: 'Maia', exact: true })).toBeEnabled();
  await expect(block.getByLabel('Период статистики')).toBeEnabled();
  await expect(block).toHaveAttribute('aria-busy', 'false');
  expect(await page.evaluate(() => window.__reviewsUpdated)).toBe(1);
});

test('profile statistics stops analysis after the current match', async ({ page }) => {
  const posts = [];
  let statsCalls = 0;
  let releaseStop;
  const stopGate = new Promise((resolve) => { releaseStop = resolve; });
  const pending = [
    { mode: 'maia3', number: 12 },
    { mode: 'pvp', number: 7 },
    { mode: 'tournament', number: 3 },
  ];
  await setupProfile(page, async (route, url) => {
    if (url.pathname === '/api/profile/statistics') {
      statsCalls += 1;
      if (statsCalls === 1) {
        return route.fulfill({ json: stats({ games: 12, analyzed: 10, pending }) });
      }
      return route.fulfill({ json: stats({ games: 12, analyzed: 11, pending: pending.slice(1) }) });
    }
    posts.push(url.pathname);
    await stopGate;
    return route.fulfill({ json: { analyzed: true } });
  });

  await page.goto('/profile');
  const block = page.locator('.profile-stats');
  await block.getByRole('button', { name: 'Разобрать оставшиеся · 3' }).click();
  await expect(block.locator('.ps-foot [role="status"]')).toContainText('Разбираем партию 1 из 3…');
  const stop = block.getByRole('button', { name: 'Остановить после партии' });
  await stop.click();
  await expect(block.locator('.ps-foot [role="status"]')).toContainText('Завершаем текущий разбор…');
  await expect(stop).toBeDisabled();
  releaseStop();
  await expect(block.locator('.ps-foot')).toContainText(
    'Полностью разобрано партий 11 из 12',
    { timeout: 5000 },
  );
  expect(posts).toEqual(['/api/profile/statistics/analyze/maia3/12']);
  await expect(block.getByRole('button', { name: 'Разобрать оставшиеся · 2' })).toBeVisible();
  await expect(block.getByRole('button', { name: 'Maia', exact: true })).toBeEnabled();
  await expect(block).toHaveAttribute('aria-busy', 'false');
});

test('profile statistics reports analysis errors and allows continuing', async ({ page }) => {
  const posts = [];
  let statsCalls = 0;
  const pending = [
    { mode: 'maia3', number: 12 },
    { mode: 'pvp', number: 7 },
  ];
  await setupProfile(page, async (route, url) => {
    if (url.pathname === '/api/profile/statistics') {
      statsCalls += 1;
      if (statsCalls === 1) {
        return route.fulfill({ json: stats({ games: 12, analyzed: 10, pending }) });
      }
      return route.fulfill({ json: stats({ games: 12, analyzed: 11, pending: pending.slice(1) }) });
    }
    posts.push(url.pathname);
    if (url.pathname.endsWith('/analyze/pvp/7')) {
      return route.fulfill({
        status: 503,
        json: { detail: 'Stockfish недоступен. Готовые разборы сохранены.' },
      });
    }
    return route.fulfill({ json: { analyzed: true } });
  });

  await page.goto('/profile');
  const block = page.locator('.profile-stats');
  await block.getByRole('button', { name: 'Разобрать оставшиеся · 2' }).click();
  const alert = block.getByRole('alert');
  await expect(alert).toContainText('Stockfish недоступен. Готовые разборы сохранены.');
  await expect(block.locator('.ps-foot')).toContainText('Полностью разобрано партий 11 из 12');
  expect(posts).toEqual([
    '/api/profile/statistics/analyze/maia3/12',
    '/api/profile/statistics/analyze/pvp/7',
  ]);
  await expect(block.getByRole('button', { name: 'Maia', exact: true })).toBeEnabled();
  await expect(block.getByRole('button', { name: 'Разобрать оставшиеся · 1' })).toBeVisible();

  await block.getByRole('button', { name: 'Maia', exact: true }).click();
  await expect(block.getByRole('alert')).toHaveCount(0);
});

test('profile statistics exposes accessible states and keyboard controls', async ({ page }) => {
  let calls = 0;
  await setupProfile(page, async (route) => {
    calls += 1;
    if (calls === 1) return route.fulfill({ status: 500, json: { detail: 'Сервис недоступен' } });
    return route.fulfill({ json: stats() });
  });

  await page.goto('/profile');
  const block = page.getByRole('region', { name: 'Игровая статистика' });
  await expect(block).toBeVisible();
  expect(await isBusy(block)).toBe(false);

  const group = block.getByRole('group', { name: 'Тип партии' });
  await expect(group).toBeVisible();
  for (const [title, pressed] of [
    ['Все партии', 'true'],
    ['Maia', 'false'],
    ['PvP', 'false'],
    ['Турнир', 'false'],
  ]) {
    await expect(group.getByRole('button', { name: title, exact: true })).toHaveAttribute('aria-pressed', pressed);
  }
  await expect(block.getByLabel('Период статистики')).toHaveValue('all');

  const alert = block.getByRole('alert');
  await expect(alert).toContainText('Не удалось загрузить статистику.');
  const retry = alert.getByRole('button', { name: 'Повторить' });
  await retry.focus();
  await page.keyboard.press('Enter');
  await expect(block.locator('.ps-kpis dd').first()).toHaveText('12');
  await expect.poll(() => isBusy(block)).toBe(false);

  await page.keyboard.press('Tab');
  const modeButton = group.getByRole('button', { name: 'Все партии', exact: true });
  await modeButton.focus();
  const focus = await modeButton.evaluate((el) => ({
    outlineStyle: getComputedStyle(el).outlineStyle,
    outlineWidth: parseFloat(getComputedStyle(el).outlineWidth),
    focusVisible: el.matches(':focus-visible'),
  }));
  expect(focus.focusVisible).toBe(true);
  expect(focus.outlineStyle).not.toBe('none');
  expect(focus.outlineWidth).toBeGreaterThan(0);

  const summary = block.locator('.ps-foot details summary');
  await summary.focus();
  const summaryFocus = await summary.evaluate((el) => ({
    outlineStyle: getComputedStyle(el).outlineStyle,
    focusVisible: el.matches(':focus-visible'),
  }));
  expect(summaryFocus.focusVisible).toBe(true);
  expect(summaryFocus.outlineStyle).not.toBe('none');
});

test('profile statistics tolerates null, array, broken JSON and partial payloads', async ({ page }) => {
  const pageErrors = [];
  page.on('pageerror', (error) => pageErrors.push(error.message));
  let response = { json: {} };
  await setupProfile(page, (route) => route.fulfill(response));
  const block = page.locator('.profile-stats');

  const cases = [
    ['empty object', { json: {} }],
    ['null', { status: 200, contentType: 'application/json', body: 'null' }],
    ['array', { json: [] }],
    ['broken json', { status: 200, contentType: 'application/json', body: '{not-json' }],
  ];
  for (const [name, payload] of cases) {
    response = payload;
    await page.goto('/profile');
    await expect(block.locator('.ps-empty'), name).toBeVisible();
    await expect(block.locator('.ps-empty'), name).toContainText('Нет завершённых партий');
    await expect(block).toHaveAttribute('aria-busy', 'false');
  }

  response = {
    json: {
      games: 5,
      wins: 1,
      losses: 2,
      draws: 2,
      accuracy: [null, 5, 'x', {}],
      records: null,
      by_mode: null,
      pending: 'bad',
    },
  };
  await page.goto('/profile');
  const kpis = block.locator('.ps-kpis > div');
  await expect(kpis.nth(0).locator('dd')).toHaveText('5');
  await expect(kpis.nth(1).locator('dd')).toHaveText('—');
  await expect(kpis.nth(1).locator('small')).toHaveText('Победы · 1 из 5');
  await expect(kpis.nth(2).locator('dd')).toContainText('◆ —');
  await expect(kpis.nth(3).locator('dd')).toHaveText('—');
  const rows = block.locator('.ps-table tbody tr');
  await expect(rows).toHaveCount(5);
  for (const [index, title] of ['Дебют', 'Миттельшпиль', 'Эндшпиль', 'Вся партия'].entries()) {
    await expect(rows.nth(index).locator('th')).toHaveText(title);
  }
  await expect(rows.nth(4).locator('th')).toHaveText('phase-0');
  await expect(rows.nth(4).locator('.ps-accuracy-value')).toHaveText('—');
  await expect(block.locator('.ps-records > div').filter({ hasText: 'Побед подряд' }).locator('dd'))
    .toHaveText('—');
  await expect(block.locator('.ps-foot')).toContainText('Полностью разобрано партий 0 из 5');
  await expect(block.getByRole('button', { name: /Разобрать оставшиеся/ })).toHaveCount(0);
  await expect(block.locator('.ps-note')).toHaveCount(0);
  expect(pageErrors).toEqual([]);
});


test('profile statistics disables analyze while the filter is updating', async ({ page }) => {
  const pending = [
    { mode: 'maia3', number: 12 },
    { mode: 'pvp', number: 7 },
  ];
  let releaseMaia;
  const maiaGate = new Promise((resolve) => { releaseMaia = resolve; });
  await setupProfile(page, async (route, url) => {
    if (url.pathname === '/api/profile/statistics') {
      if (url.searchParams.get('mode') === 'maia3') {
        await maiaGate;
        return route.fulfill({ json: stats({ games: 7, pending: [] }) });
      }
      return route.fulfill({ json: stats({ games: 12, pending }) });
    }
    return route.fulfill({ json: { analyzed: true } });
  });

  await page.goto('/profile');
  const block = page.locator('.profile-stats');
  const runButton = block.getByRole('button', { name: 'Разобрать оставшиеся · 2' });
  await expect(runButton).toBeEnabled();
  await block.getByRole('button', { name: 'Maia', exact: true }).click();
  await expect(block.locator('.ps-content')).toHaveClass(/is-updating/);
  await expect(runButton).toBeDisabled();
  releaseMaia();
  await expect(block.getByRole('button', { name: /Разобрать оставшиеся/ })).toHaveCount(0);
  await expect.poll(() => isBusy(block)).toBe(false);
});
