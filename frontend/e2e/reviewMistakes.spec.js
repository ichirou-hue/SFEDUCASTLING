import { test, expect } from '@playwright/test';

const user = {
  id: 41,
  login: 'rook',
  nickname: 'Ладья',
  role: 'learner',
  elo: 1200,
  onboarding_completed: true,
};

const moves = ['f2f3', 'e7e5', 'g2g4', 'd8h4'];

const archived = {
  id: 7001,
  played_at: '2026-12-03T12:00:00Z',
  result: '0-1',
  player_color: 'w',
  engine: 'pvp',
  opponent: 'Соперник',
  white: 'Тестовый игрок',
  black: 'Соперник',
  moves,
};

const secondArchived = {
  ...archived,
  id: 7003,
  played_at: '2026-12-05T12:00:00Z',
  opponent: 'Другой',
};

const botArchived = {
  ...archived,
  id: 7002,
  played_at: '2026-12-04T12:00:00Z',
  result: '1-0',
  engine: 'maia3',
  elo: 1200,
  opponent: null,
  black: 'Maia 1200',
};

const plies = moves.map((_, index) => ({
  ply: index + 1,
  move_no: Math.floor(index / 2) + 1,
  eval_cp: index % 2 ? -300 : 300,
  classification: index === 2 ? 'blunder' : 'good',
  best_move: null,
  mate: null,
  decided: false,
}));
const sideReport = {
  accuracy: 91,
  counts: { brilliant: 0, best: 0, excellent: 0, good: 3, inaccuracy: 0, mistake: 0, blunder: 1 },
  plies,
};

const mistakeEntry = {
  id: 51,
  game_id: 7001,
  player_color: 'w',
  ply: 3,
  played_move_uci: 'g2g4',
  played_move_san: 'g4',
  classification: 'blunder',
  status: 'new',
  topic_slug: 'king-safety',
  fen_before: 'rnbqkbnr/pppp1ppp/8/4p3/8/5P2/PPPPP1PP/RNBQKBNR w KQkq - 0 2',
  eval_before_cp: 20,
  eval_after_cp: -500,
  created_at: '2026-12-03T12:00:00Z',
  attempts: [],
};

async function getScrollPosition(page) {
  return page.evaluate(() => {
    const pageRoot = document.querySelector('.game-mistakes-page');
    if (pageRoot && pageRoot.scrollHeight > pageRoot.clientHeight + 1) return pageRoot.scrollTop;
    return window.scrollY;
  });
}

async function scrollPageToBottom(page) {
  await page.evaluate(() => {
    const pageRoot = document.querySelector('.game-mistakes-page');
    if (pageRoot && pageRoot.scrollHeight > pageRoot.clientHeight + 1) {
      pageRoot.scrollTop = pageRoot.scrollHeight;
    } else {
      window.scrollTo(0, document.documentElement.scrollHeight);
    }
  });
}

function mistakeCard(id, overrides = {}) {
  return {
    id,
    ply: 3,
    player_color: 'w',
    played_move_uci: 'g2g4',
    played_move_san: 'g4',
    classification: 'blunder',
    status: 'new',
    topic_slug: 'king-safety',
    created_at: '2026-12-03T12:00:00Z',
    ...overrides,
  };
}

const emptyRecovery = {
  saved_mistakes: 0,
  solved_mistakes: 0,
  blunders: 0,
  remaining_mistakes: 0,
  server_games: 1,
  unscored_games: 0,
  job: null,
};

async function setup(page, options = {}) {
  const requests = [];
  const state = { mistakesCalls: 0 };
  const {
    localHistory,
    localHistoryError = false,
    mistakes,
    mistakesRefetchDelay = 0,
    recovery,
    mistakeDetail = mistakeEntry,
    gameDetail,
    reviewReport = sideReport,
    weekPlan,
  } = options;

  await page.addInitScript((profile) => {
    localStorage.setItem('gigachess_access', 'mock-access-token');
    localStorage.setItem('gigachess_user', JSON.stringify(profile));
    localStorage.setItem('gigachess_last_ui_activity', String(Date.now()));
  }, user);

  await page.route('**/api/**', async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const pathname = url.pathname;
    const method = request.method();
    requests.push({ method, pathname, search: url.search });

    if (pathname === '/api/auth/me') return route.fulfill({ json: { user } });
    if (pathname === '/api/auth/activity') return route.fulfill({ json: { ok: true } });
    if (pathname === '/api/game/local-history') {
      if (localHistoryError) return route.fulfill({ status: 500, json: { detail: 'history down' } });
      const value = typeof localHistory === 'function' ? localHistory(url) : localHistory;
      return route.fulfill({ json: value ?? { items: [archived], next_cursor: null } });
    }
    if (pathname === '/api/game/mistakes' && method === 'GET') {
      state.mistakesCalls += 1;
      const value = typeof mistakes === 'function' ? mistakes(url, state.mistakesCalls) : mistakes;
      if (mistakesRefetchDelay && state.mistakesCalls > 1) {
        await new Promise((resolve) => setTimeout(resolve, mistakesRefetchDelay));
      }
      return route.fulfill({ json: value ?? { items: [], total: 0 } });
    }
    if (pathname === '/api/game/mistakes/recovery') {
      if (method === 'POST') return route.fulfill({ json: { message: 'Обработка архива запущена' } });
      const value = typeof recovery === 'function' ? recovery(url) : recovery;
      return route.fulfill({ json: value ?? emptyRecovery });
    }
    if (pathname === '/api/game/mistakes/import-local') {
      return route.fulfill({ json: { message: 'Импорт с устройства запущен' } });
    }
    if (pathname === `/api/game/mistakes/${mistakeDetail.id}` && method === 'GET') {
      return route.fulfill({ json: mistakeDetail });
    }
    if (pathname.startsWith('/api/game/mistakes/') && method === 'GET') {
      return route.fulfill({ status: 404, json: { detail: 'not found' } });
    }
    if (pathname === '/api/integrations/lichess/import' && method === 'POST') {
      return route.fulfill({ json: { imported: 1, skipped: 0 } });
    }
    if (pathname === '/api/game/review') {
      return route.fulfill({ json: { white: reviewReport, black: reviewReport } });
    }
    if (/^\/api\/review\/\d+\/opening$/.test(pathname)) {
      return route.fulfill({ json: { available: false } });
    }
    if (/^\/api\/game\/\d+$/.test(pathname) && method === 'GET') {
      const id = Number(pathname.split('/').pop());
      const row = gameDetail ?? { ...archived, id, moves: archived.moves.map((uci) => ({ uci })) };
      return route.fulfill({ json: row });
    }
    if (pathname === '/api/knowledge/openings/search') {
      return route.fulfill({ json: { openings: [{
        eco: 'C50', name: 'Italian Game', name_ru: 'Итальянская партия',
        line: ['e4', 'e5', 'Nf3', 'Nc6', 'Bc4'],
        fens: [
          'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1',
          'rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2',
          'rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2',
          'r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3',
          'r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3',
        ],
      }] } });
    }
    if (pathname === '/api/learning/week-plan') {
      return route.fulfill({ json: weekPlan ?? { plan: [] } });
    }
    return route.fulfill({ json: {} });
  });
  return { requests, state };
}

test('review and mistakes tabs are merged into one «Разбор партий» section', async ({ page }) => {
  await setup(page);
  await page.goto('/mistakes');

  await expect(page.getByRole('heading', { level: 1 })).toContainText('Разбор партий');
  const nav = page.locator('.top-nav');
  await expect(nav.locator('a[href="/mistakes"]')).toContainText('Разбор партий');
  await expect(nav.locator('a[href="/review"]')).toHaveCount(0);

  const tabs = page.locator('.game-mistakes-tabs');
  await expect(tabs.getByRole('link', { name: 'Мои ошибки' })).toHaveAttribute('aria-current', 'page');
  await expect(tabs.getByRole('link', { name: 'История партий' })).not.toHaveAttribute('aria-current', 'page');
  await expect(page.locator('.game-mistakes-kpis')).toBeVisible();

  await tabs.getByRole('link', { name: 'История партий' }).click();
  await expect(page).toHaveURL(/\/mistakes\?tab=history$/);
  await expect(tabs.getByRole('link', { name: 'История партий' })).toHaveAttribute('aria-current', 'page');
  await expect(page.getByRole('heading', { name: 'История партий' })).toBeVisible();
  const row = page.locator('.review-game-row').filter({ hasText: 'PvP · Соперник' });
  await expect(row).toBeVisible();
  await expect(page.locator('.game-mistakes-kpis')).toHaveCount(0);

  await tabs.getByRole('link', { name: 'Мои ошибки' }).click();
  await expect(page).toHaveURL(/\/mistakes$/);
  await expect(page.locator('.game-mistakes-kpis')).toBeVisible();
});

test('old /review route opens the game history tab', async ({ page }) => {
  const { requests } = await setup(page);
  await page.goto('/review');
  await expect(page).toHaveURL(/\/mistakes\?tab=history$/);
  await expect(page.locator('.game-mistakes-tabs').getByRole('link', { name: 'История партий' }))
    .toHaveAttribute('aria-current', 'page');
  await expect(page.locator('.review-game-row').filter({ hasText: 'PvP · Соперник' })).toBeVisible();
  expect(requests.filter((r) => r.pathname.startsWith('/api/game/mistakes'))).toEqual([]);
});

test('mistakes tab shows KPIs and recovery controls', async ({ page }) => {
  const { requests } = await setup(page, {
    mistakes: { items: [mistakeCard(1)], total: 1 },
    recovery: {
      saved_mistakes: 5,
      solved_mistakes: 2,
      blunders: 3,
      remaining_mistakes: 3,
      server_games: 4,
      unscored_games: 1,
      job: null,
    },
  });
  await page.goto('/mistakes');

  await expect(page.locator('.game-mistakes-kpis')).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Сохранённые позиции' })).toBeVisible();
  const kpi = (name) => page.locator('.gm-kpi').filter({ hasText: name });
  await expect(kpi('Всего ошибок').locator('strong')).toHaveText('5');
  await expect(kpi('Зевки').locator('strong')).toHaveText('3');
  await expect(kpi('Ждут исправления').locator('strong')).toHaveText('3');
  await expect(kpi('Исправлено').locator('strong')).toHaveText('2');

  const recovery = page.locator('.game-mistakes-recovery');
  await expect(recovery).toContainText('4 партий на сервере');
  await expect(recovery).toContainText('1 без оценки Stockfish');
  const serverButton = recovery.getByRole('button', { name: 'Проверить серверный архив' });
  await expect(serverButton).toBeEnabled();
  await expect(recovery.getByRole('button', { name: /Импортировать с устройства/ })).toBeDisabled();
  await serverButton.click();
  await expect(page.locator('.game-mistakes-notice')).toHaveText('Обработка архива запущена');
  expect(requests.some((r) => r.pathname === '/api/game/mistakes/recovery' && r.method === 'POST')).toBe(true);
  await expect(page.locator('.game-mistakes-card')).toHaveCount(1);
});

test('mistakes filters and pagination request the expected pages', async ({ page }) => {
  const pageItems = (offset, status) => {
    const total = status ? 3 : 25;
    const count = status ? 3 : Math.max(0, Math.min(18, total - offset));
    return {
      items: Array.from({ length: count }, (_, i) => mistakeCard(offset + i + 1, { status: status || 'new' })),
      total,
    };
  };
  const { requests } = await setup(page, {
    mistakes: (url) => pageItems(
      Number(url.searchParams.get('offset') || 0),
      url.searchParams.get('status'),
    ),
  });
  await page.goto('/mistakes');

  await expect(page.locator('.game-mistakes-card')).toHaveCount(18);
  const pager = page.locator('.game-mistakes-pagination');
  await expect(pager).toContainText('1 / 2');
  await expect(pager.getByRole('button', { name: '← Назад' })).toBeDisabled();

  const filter = page.locator('.gm-filter');
  await filter.getByRole('button', { name: 'Не разобрано' }).click();
  await expect(page.locator('.game-mistakes-card')).toHaveCount(3);
  await expect(filter.getByRole('button', { name: 'Не разобрано' })).toHaveClass(/is-active/);
  expect(
    requests.some((r) => r.pathname === '/api/game/mistakes' && r.search.includes('status=new')
      && r.search.includes('offset=0')),
  ).toBe(true);

  await filter.getByRole('button', { name: 'Все' }).click();
  await expect(page.locator('.game-mistakes-card')).toHaveCount(18);
  await expect(page.locator('.game-mistakes-pagination')).toContainText('1 / 2');
  await page.locator('.game-mistakes-pagination')
    .getByRole('button', { name: 'Далее →' })
    .click({ timeout: 5000 });
  await expect(page.locator('.game-mistakes-pagination')).toContainText('2 / 2');
  await expect(page.locator('.game-mistakes-card')).toHaveCount(7);
  await expect(page.locator('.game-mistakes-pagination').getByRole('button', { name: 'Далее →' })).toBeDisabled();
  expect(requests.some((r) => r.pathname === '/api/game/mistakes' && r.search.includes('offset=18'))).toBe(true);
});

test('mistakes page uses the shared training scene background', async ({ page }) => {
  await setup(page);
  await page.goto('/mistakes');
  const background = await page.locator('.game-mistakes-page').evaluate((element) => {
    const style = getComputedStyle(element);
    return {
      image: style.backgroundImage,
      before: getComputedStyle(element, '::before').content,
    };
  });
  expect(background.image).toContain('training-rook.webp');
  expect(background.image).toContain('linear-gradient');
  expect(background.image).not.toContain('radial-gradient');
  expect(background.before).toBe('none');
});

test('switching mistakes filter keeps scroll position and page content', async ({ page }) => {
  const itemsFor = (url) => {
    const offset = Number(url.searchParams.get('offset') || 0);
    const status = url.searchParams.get('status') || 'new';
    return {
      items: Array.from(
        { length: Math.max(0, Math.min(18, 25 - offset)) },
        (_, index) => mistakeCard(offset + index + 1, { status }),
      ),
      total: 25,
    };
  };
  await setup(page, { mistakes: itemsFor, mistakesRefetchDelay: 700 });
  await page.goto('/mistakes');
  await expect(page.locator('.game-mistakes-card')).toHaveCount(18);

  const filter = page.locator('.gm-filter');
  await filter.evaluate((element) => element.scrollIntoView({ block: 'center' }));
  const before = await getScrollPosition(page);
  expect(before).toBeGreaterThan(120);

  const filterButton = filter.getByRole('button', { name: 'Не разобрано' });
  const box = await filterButton.boundingBox();
  expect(box).not.toBeNull();
  await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2);
  const library = page.locator('.game-mistakes-library');
  await expect(library).toHaveAttribute('aria-busy', 'true');
  await expect(page.locator('.game-mistakes-card')).toHaveCount(18);
  await expect(page.locator('.game-mistakes-recovery')).toBeAttached();
  await expect(page.locator('.game-mistakes-loading')).toHaveCount(0);
  const during = await getScrollPosition(page);
  expect(Math.abs(during - before)).toBeLessThanOrEqual(2);

  await expect(library).not.toHaveAttribute('aria-busy', 'true');
  await expect(filter.getByRole('button', { name: 'Не разобрано' }))
    .toHaveAttribute('aria-pressed', 'true');
  const after = await getScrollPosition(page);
  expect(Math.abs(after - before)).toBeLessThanOrEqual(2);
});

test('loading next mistakes page keeps content mounted and does not jump to top', async ({ page }) => {
  const itemsFor = (url) => {
    const offset = Number(url.searchParams.get('offset') || 0);
    return {
      items: Array.from(
        { length: Math.max(0, Math.min(18, 25 - offset)) },
        (_, index) => mistakeCard(offset + index + 1),
      ),
      total: 25,
    };
  };
  await setup(page, { mistakes: itemsFor, mistakesRefetchDelay: 700 });
  await page.goto('/mistakes');
  await expect(page.locator('.game-mistakes-card')).toHaveCount(18);

  const pager = page.locator('.game-mistakes-pagination');
  // Measure pagination independently of the initial Manrope font swap.
  await page.evaluate(async () => { await document.fonts.ready; });
  await scrollPageToBottom(page);
  const before = await getScrollPosition(page);
  expect(before).toBeGreaterThan(400);

  await pager.getByRole('button', { name: 'Далее →' }).click();
  const library = page.locator('.game-mistakes-library');
  await expect(library).toHaveAttribute('aria-busy', 'true');
  await expect(page.locator('.game-mistakes-card')).toHaveCount(18);
  await expect(page.locator('.game-mistakes-loading')).toHaveCount(0);
  const during = await getScrollPosition(page);
  expect(Math.abs(during - before)).toBeLessThanOrEqual(2);

  await expect(library).not.toHaveAttribute('aria-busy', 'true');
  await expect(page.locator('.game-mistakes-card')).toHaveCount(7);
  await expect(pager).toContainText('2 / 2');
  const after = await getScrollPosition(page);
  expect(after).toBeGreaterThan(200);
});

test('empty mistakes library links to the history tab', async ({ page }) => {
  await setup(page, {
    mistakes: { items: [], total: 0 },
    recovery: { ...emptyRecovery, server_games: 0, unscored_games: 0 },
  });
  await page.goto('/mistakes');

  const empty = page.locator('.game-mistakes-empty');
  await expect(empty).toBeVisible();
  const link = empty.getByRole('link', { name: /Открыть историю партий/ });
  await expect(link).toHaveAttribute('href', '/mistakes?tab=history');
  await link.click();
  await expect(page).toHaveURL(/\/mistakes\?tab=history$/);
  await expect(page.locator('.game-mistakes-tabs').getByRole('link', { name: 'История партий' }))
    .toHaveAttribute('aria-current', 'page');
  await expect(page.locator('.review-game-row').filter({ hasText: 'PvP · Соперник' })).toBeVisible();
});

test('history tab does not fetch mistakes and returning to mistakes reloads them', async ({ page }) => {
  let calls = 0;
  const { requests } = await setup(page, {
    mistakes: (url) => {
      if (url.searchParams.get('game_id')) return { items: [], total: 0 };
      calls += 1;
      return {
        items: [mistakeCard(calls, { played_move_san: calls === 1 ? 'g4' : 'Nf3' })],
        total: 1,
      };
    },
  });
  await page.goto('/mistakes');
  await expect(page.locator('.game-mistakes-card')).toContainText('g4');

  const countMistakes = () => requests.filter(
    (r) => r.pathname === '/api/game/mistakes' && r.method === 'GET',
  ).length;
  const countRecovery = () => requests.filter(
    (r) => r.pathname === '/api/game/mistakes/recovery' && r.method === 'GET',
  ).length;
  const countHistory = () => requests.filter((r) => r.pathname === '/api/game/local-history').length;
  expect(countMistakes()).toBe(1);
  expect(countRecovery()).toBe(1);
  expect(countHistory()).toBe(0);

  await page.locator('.game-mistakes-tabs').getByRole('link', { name: 'История партий' }).click();
  await expect(page).toHaveURL(/\/mistakes\?tab=history$/);
  await expect(page.locator('.review-game-row')).toHaveCount(1);
  expect(countMistakes()).toBe(1);
  expect(countRecovery()).toBe(1);
  expect(countHistory()).toBe(1);

  await page.locator('.game-mistakes-tabs').getByRole('link', { name: 'Мои ошибки' }).click();
  await expect(page).toHaveURL(/\/mistakes$/);
  await expect(page.locator('.game-mistakes-card')).toContainText('Nf3');
  expect(countMistakes()).toBe(2);
  expect(countRecovery()).toBe(2);
  expect(countHistory()).toBe(1);
});

test('history tab switches filters, loads more games and imports', async ({ page }) => {
  const { requests } = await setup(page, {
    localHistory: (url) => {
      const kind = url.searchParams.get('kind');
      const cursor = url.searchParams.get('cursor');
      if (cursor === 'cursor-2') return { items: [secondArchived], next_cursor: null };
      if (kind === 'bot') return { items: [botArchived], next_cursor: null };
      if (kind === 'pvp') return { items: [archived], next_cursor: null };
      return { items: [archived], next_cursor: 'cursor-2' };
    },
  });
  await page.goto('/mistakes?tab=history');
  await expect(page.getByRole('heading', { name: 'История партий' })).toBeVisible();

  const tools = page.locator('.game-mistakes-history .archive-tools');
  await expect(tools).toBeVisible();
  await expect(tools.getByRole('button', { name: 'Все' })).toHaveAttribute('aria-pressed', 'true');
  expect(requests.some((r) => r.pathname === '/api/game/local-history'
    && r.search.includes('limit=20') && r.search.includes('kind=all'))).toBe(true);
  const rows = page.locator('.review-game-row');
  await expect(rows).toHaveCount(1);
  await expect(rows.first()).toContainText('PvP · Соперник');

  const loadMore = page.getByRole('button', { name: 'Показать ещё' });
  await expect(loadMore).toBeVisible();

  await tools.getByRole('button', { name: 'С Maia' }).click();
  await expect(tools.getByRole('button', { name: 'С Maia' })).toHaveAttribute('aria-pressed', 'true');
  await expect(rows).toHaveCount(1);
  await expect(rows.first()).toContainText('Maia 1200');
  expect(requests.some((r) => r.pathname === '/api/game/local-history' && r.search.includes('kind=bot')))
    .toBe(true);

  await tools.getByRole('button', { name: 'С людьми' }).click();
  await expect(rows.first()).toContainText('PvP · Соперник');
  expect(requests.some((r) => r.pathname === '/api/game/local-history' && r.search.includes('kind=pvp')))
    .toBe(true);

  await tools.getByText('Импорт партий').click();
  await tools.getByLabel('Имя на платформе').fill('testuser');
  const importButton = tools.getByRole('button', { name: 'Загрузить до 10 партий' });
  await expect(importButton).toBeEnabled();
  await importButton.click();
  await expect(tools.getByText('Добавлено 1. Пропущено 0.')).toBeVisible();
  expect(requests.some((r) => r.pathname === '/api/integrations/lichess/import' && r.method === 'POST'))
    .toBe(true);

  await expect(page.getByRole('button', { name: 'Показать ещё' })).toBeVisible();
  await page.getByRole('button', { name: 'Показать ещё' }).click({ timeout: 5000 });
  await expect(rows).toHaveCount(2);
  await expect(page.locator('.review-game-row').filter({ hasText: 'PvP · Другой' })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Показать ещё' })).toHaveCount(0);
  expect(requests.some((r) => r.pathname === '/api/game/local-history' && r.search.includes('cursor=cursor-2')))
    .toBe(true);
  expect(requests.filter((r) => r.pathname.startsWith('/api/game/mistakes'))).toEqual([]);
});

test('history tab shows empty state without requesting mistakes', async ({ page }) => {
  const { requests } = await setup(page, {
    localHistory: { items: [], next_cursor: null },
  });
  await page.goto('/mistakes?tab=history');
  const empty = page.locator('.review-empty');
  await expect(empty).toContainText('Завершённых партий пока нет');
  await expect(empty.getByRole('link', { name: /Сыграть с ботом/ })).toHaveAttribute('href', '/play');
  await expect(page.getByRole('button', { name: 'Показать ещё' })).toHaveCount(0);
  await expect(page.locator('.archive-tools')).toBeVisible();
  expect(requests.filter((r) => r.pathname.startsWith('/api/game/mistakes'))).toEqual([]);
});

test('history tab reports archive loading error', async ({ page }) => {
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  const { requests } = await setup(page, { localHistoryError: true });
  await page.goto('/mistakes?tab=history');
  await expect(page.getByRole('alert')).toHaveText('Не удалось загрузить архив.');
  await expect(page.locator('.review-empty')).toHaveCount(0);
  expect(errors).toEqual([]);
  expect(requests.filter((r) => r.pathname.startsWith('/api/game/mistakes'))).toEqual([]);
});

test('server game review keeps history back link and mistake links', async ({ page }) => {
  await setup(page, {
    mistakes: (url) => url.searchParams.get('game_id')
      ? { items: [mistakeEntry], total: 1 }
      : { items: [], total: 0 },
  });
  await page.goto('/review/game/server-7001');
  await expect(page).toHaveURL(/\/review\/game\/server-7001$/);
  await expect(page.getByText('РАЗБОР ПАРТИИ', { exact: true })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Поражение' })).toBeVisible();
  await expect(page.getByText('Тестовый игрок — Соперник')).toBeVisible();

  const back = page.locator('a.review-back');
  await expect(back).toHaveText('К истории партий');
  await expect(back).toHaveAttribute('href', '/mistakes?tab=history');

  await expect(page.locator('.review-stage')).toContainText('Разбор готов');
  await expect(page.locator('.review-saved-ready')).toContainText('Сохранено в «Мои ошибки»');
  await expect(page.locator('.review-saved-ready').getByRole('link', { name: 'К списку ошибок' }))
    .toHaveAttribute('href', '/mistakes');

  await page.locator('.review-move').nth(2).click();
  await expect(page.locator('.review-practice').getByRole('link', { name: 'Разобрать позицию' }))
    .toHaveAttribute('href', '/mistakes/51');

  await back.click();
  await expect(page).toHaveURL(/\/mistakes\?tab=history$/);
  await expect(page.locator('.game-mistakes-tabs').getByRole('link', { name: 'История партий' }))
    .toHaveAttribute('aria-current', 'page');
  await expect(page.locator('.review-game-row').filter({ hasText: 'PvP · Соперник' })).toBeVisible();
});

test('mistake detail opens from /mistakes/:id and links to the source game', async ({ page }) => {
  await setup(page, { mistakes: { items: [mistakeCard(51)], total: 1 } });
  await page.goto('/mistakes');
  const card = page.locator('.game-mistakes-card');
  await expect(card).toHaveCount(1);
  await expect(card).toHaveAttribute('href', '/mistakes/51');
  await card.click();
  await expect(page).toHaveURL(/\/mistakes\/51$/);

  await expect(page.locator('.game-mistakes-tabs')).toHaveCount(0);
  await expect(page.getByRole('heading', { name: 'Зевок в партии' })).toBeVisible();
  const played = page.locator('.game-mistakes-board line[stroke="#c42e28"]');
  await expect(played).toHaveAttribute('marker-end', /arrowhead/);
  await expect(page.locator('.game-mistakes-board svg').filter({ has: page.locator('line[marker-end]') })).toBeVisible();
  const [file, rank, targetFile, targetRank] = await played.evaluate(line =>
    ['x1', 'y1', 'x2', 'y2'].map(key => Number(line.getAttribute(key)) / line.closest('svg').getBoundingClientRect().width * 8));
  expect(file).toBeCloseTo(6.5, 1);
  expect(rank).toBeCloseTo(6.5, 1);
  expect(targetFile).toBeCloseTo(file, 1);
  expect(targetRank).toBeLessThan(5);
  await expect(page.locator('.gm-detail-move')).toContainText('g4');
  await expect(page.locator('.gm-detail-move')).toContainText('Не разобрано');
  const source = page.getByRole('link', { name: /Посмотреть исходную партию/ });
  await expect(source).toHaveAttribute('href', '/review/game/server-7001');
  await source.click();
  await expect(page).toHaveURL(/\/review\/game\/server-7001$/);
  await expect(page.getByText('РАЗБОР ПАРТИИ', { exact: true })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Поражение' })).toBeVisible();

  await page.goto('/mistakes/51');
  const all = page.getByRole('link', { name: '← К списку ошибок' });
  await expect(all).toHaveAttribute('href', '/mistakes');
  await all.click();
  await expect(page).toHaveURL(/\/mistakes$/);
  await expect(page.locator('.game-mistakes-tabs').getByRole('link', { name: 'Мои ошибки' }))
    .toHaveAttribute('aria-current', 'page');
});

test('top bar exposes a single Разбор партий tab and is active on mistakes routes', async ({ page }) => {
  await setup(page);
  for (const path of ['/mistakes', '/mistakes?tab=history', '/mistakes/51']) {
    await page.goto(path);
    const nav = page.locator('.top-nav');
    await expect(nav.locator('a[href="/review"]')).toHaveCount(0);
    const link = nav.locator('a[href="/mistakes"]');
    await expect(link).toHaveCount(1);
    await expect(link).toContainText('Разбор партий');
    await expect(link).toHaveClass(/top-nav-link--active/);
    await expect(link).toHaveAttribute('aria-current', 'page');
  }
});

test('top bar marks Разбор партий active on game review detail', async ({ page }) => {
  await setup(page);
  await page.goto('/review/game/server-7001');
  await expect(page.getByRole('heading', { name: 'Поражение' })).toBeVisible();
  const link = page.locator('.top-nav a[href="/mistakes"]');
  await expect(link).toHaveClass(/top-nav-link--active/);
  await expect(link).toHaveAttribute('aria-current', 'page');
});

test('mobile bottom navigation exposes the single Разбор entry', async ({ page }, testInfo) => {
  await setup(page);
  await page.goto('/mistakes?tab=history');
  await expect(page.locator('.top-nav a[href="/review"]')).toHaveCount(0);
  const link = page.locator('.top-nav a[href="/mistakes"]');
  await expect(link).toBeVisible();
  await expect(link).toBeInViewport();

  const layout = await page.evaluate(() => {
    const nav = document.querySelector('.top-nav');
    const rect = nav.getBoundingClientRect();
    return {
      position: getComputedStyle(nav).position,
      navBottom: rect.bottom,
      viewportHeight: window.innerHeight,
      viewportWidth: document.documentElement.clientWidth,
      scrollWidth: document.documentElement.scrollWidth,
      desktopLabelDisplay: getComputedStyle(document.querySelector('.top-nav-label')).display,
      mobileLabelDisplay: getComputedStyle(document.querySelector('.top-nav-label-mobile')).display,
    };
  });
  expect(layout.scrollWidth).toBeLessThanOrEqual(layout.viewportWidth + 1);
  if (testInfo.project.name === 'mobile') {
    expect(layout.position).toBe('fixed');
    expect(layout.navBottom).toBeLessThanOrEqual(layout.viewportHeight + 1);
    expect(layout.desktopLabelDisplay).toBe('none');
    expect(layout.mobileLabelDisplay).not.toBe('none');
    await expect(link.locator('.top-nav-label-mobile')).toHaveText('Разбор');
  } else {
    expect(layout.mobileLabelDisplay).toBe('none');
    expect(layout.desktopLabelDisplay).not.toBe('none');
  }

  await link.click();
  await expect(page).toHaveURL(/\/mistakes$/);
  await expect(link).toHaveAttribute('aria-current', 'page');
});

test('bottom pagination and load-more controls are reachable by tap and not covered by nav', async ({ page }, testInfo) => {
  const isMobile = testInfo.project.name === 'mobile';
  if (isMobile) expect(page.viewportSize()).toEqual({ width: 412, height: 839 });
  await setup(page, {
    mistakes: (url) => {
      const offset = Number(url.searchParams.get('offset') || 0);
      const total = 25;
      const count = Math.max(0, Math.min(18, total - offset));
      return {
        items: Array.from({ length: count }, (_, i) => mistakeCard(offset + i + 1)),
        total,
      };
    },
    localHistory: (url) => url.searchParams.get('cursor') === 'cursor-2'
      ? { items: [secondArchived], next_cursor: null }
      : { items: [archived], next_cursor: 'cursor-2' },
  });

  const measureAtBottom = async (locator) => {
    await locator.scrollIntoViewIfNeeded();
    await page.evaluate(() => window.scrollTo(0, document.documentElement.scrollHeight));
    return locator.evaluate((element) => {
      const box = element.getBoundingClientRect();
      const navElement = document.querySelector('.top-nav');
      const nav = navElement.getBoundingClientRect();
      const hit = document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2);
      return {
        buttonBottom: box.bottom,
        buttonTop: box.top,
        buttonLeft: box.left,
        buttonRight: box.right,
        navTop: nav.top,
        navPosition: getComputedStyle(navElement).position,
        viewportHeight: window.innerHeight,
        viewportWidth: window.innerWidth,
        hitIsButton: Boolean(hit && (hit === element || element.contains(hit))),
        hitDescription: hit ? `${hit.tagName}.${hit.className}` : 'none',
      };
    });
  };

  const assertReachable = (geometry, label) => {
    expect(geometry.buttonLeft).toBeGreaterThanOrEqual(-1);
    expect(geometry.buttonRight).toBeLessThanOrEqual(geometry.viewportWidth + 1);
    expect(geometry.buttonTop).toBeGreaterThanOrEqual(0);
    expect(geometry.buttonBottom).toBeLessThanOrEqual(geometry.viewportHeight + 1);
    if (isMobile) {
      expect(geometry.navPosition).toBe('fixed');
      expect(
        geometry.buttonBottom,
        `${label} bottom ${geometry.buttonBottom}px is under fixed nav top ${geometry.navTop}px`,
      ).toBeLessThanOrEqual(geometry.navTop + 0.5);
    }
    expect(
      geometry.hitIsButton,
      `${label} center is covered by ${geometry.hitDescription}`,
    ).toBe(true);
  };

  const activate = async (locator) => {
    if (isMobile) await locator.tap();
    else await locator.click();
  };

  await page.goto('/mistakes');
  const nextPage = page.locator('.game-mistakes-pagination').getByRole('button', { name: 'Далее →' });
  await expect(nextPage).toBeVisible();
  assertReachable(await measureAtBottom(nextPage), 'pagination button');
  await activate(nextPage);
  await expect(page.locator('.game-mistakes-pagination')).toContainText('2 / 2');
  await expect(page.locator('.game-mistakes-card')).toHaveCount(7);

  await page.goto('/mistakes?tab=history');
  const loadMore = page.getByRole('button', { name: 'Показать ещё' });
  await expect(loadMore).toBeVisible();
  assertReachable(await measureAtBottom(loadMore), 'load-more button');
  await activate(loadMore);
  await expect(page.locator('.review-game-row')).toHaveCount(2);
  await expect(page.getByRole('button', { name: 'Показать ещё' })).toHaveCount(0);
});

test('tabs and archive fit the viewport and are keyboard accessible', async ({ page }) => {
  await setup(page);
  await page.goto('/mistakes');
  const initialOverflow = await page.evaluate(() => ({
    scrollWidth: document.documentElement.scrollWidth,
    clientWidth: document.documentElement.clientWidth,
  }));
  expect(initialOverflow.scrollWidth).toBeLessThanOrEqual(initialOverflow.clientWidth + 1);
  const tabs = page.locator('.game-mistakes-tabs');
  await expect(tabs).toBeVisible();
  await expect(page.getByRole('navigation', { name: 'Разделы разбора' })).toBeVisible();
  const first = tabs.getByRole('link', { name: 'Мои ошибки' });
  const second = tabs.getByRole('link', { name: 'История партий' });
  const [firstBox, secondBox] = await Promise.all([first.boundingBox(), second.boundingBox()]);
  expect(Math.abs(firstBox.y - secondBox.y)).toBeLessThan(2);
  const viewportWidth = await page.evaluate(() => document.documentElement.clientWidth);
  const tabsBox = await tabs.boundingBox();
  expect(tabsBox.x).toBeGreaterThanOrEqual(-1);
  expect(tabsBox.x + tabsBox.width).toBeLessThanOrEqual(viewportWidth + 1);

  await first.focus();
  await page.keyboard.press('Tab');
  await expect(second).toBeFocused();
  await page.keyboard.press('Enter');
  await expect(page).toHaveURL(/\/mistakes\?tab=history$/);
  await expect(second).toHaveAttribute('aria-current', 'page');
  await expect(first).not.toHaveAttribute('aria-current', 'page');
  await expect(page.getByRole('heading', { level: 1 })).toContainText('Разбор партий');
  await expect(page.getByRole('heading', { name: 'История партий' })).toBeVisible();

  await expect(page.locator('.review-game-row').first()).toBeVisible();
  const metrics = await page.evaluate(() => {
    const rowRect = document.querySelector('.review-game-row').getBoundingClientRect();
    const toolsRect = document.querySelector('.archive-tools').getBoundingClientRect();
    return {
      scrollWidth: document.documentElement.scrollWidth,
      clientWidth: document.documentElement.clientWidth,
      rowLeft: rowRect.left,
      rowRight: rowRect.right,
      toolsLeft: toolsRect.left,
      toolsRight: toolsRect.right,
      viewportWidth: window.innerWidth,
    };
  });
  expect(metrics.scrollWidth).toBeLessThanOrEqual(metrics.clientWidth + 1);
  expect(metrics.rowLeft).toBeGreaterThanOrEqual(-1);
  expect(metrics.rowRight).toBeLessThanOrEqual(metrics.viewportWidth + 1);
  expect(metrics.toolsLeft).toBeGreaterThanOrEqual(-1);
  expect(metrics.toolsRight).toBeLessThanOrEqual(metrics.viewportWidth + 1);

  await page.locator('.archive-tools summary').click();
  const afterOpen = await page.evaluate(() => ({
    scrollWidth: document.documentElement.scrollWidth,
    clientWidth: document.documentElement.clientWidth,
  }));
  expect(afterOpen.scrollWidth).toBeLessThanOrEqual(afterOpen.clientWidth + 1);
});

test('profile «Мои партии против бота» button opens the history tab', async ({ page }) => {
  const { requests } = await setup(page);
  await page.goto('/profile');
  const button = page.getByRole('button', { name: 'Мои партии против бота' });
  await expect(button).toBeVisible();
  await button.click();
  await expect(page).toHaveURL(/\/mistakes\?tab=history$/);
  await expect(page.locator('.game-mistakes-tabs').getByRole('link', { name: 'История партий' }))
    .toHaveAttribute('aria-current', 'page');
  await expect(page.getByRole('heading', { name: 'История партий' })).toBeVisible();
  await expect(page.locator('.review-game-row').filter({ hasText: 'PvP · Соперник' })).toBeVisible();
  expect(requests.filter((r) => r.pathname.startsWith('/api/game/mistakes'))).toEqual([]);
});

test('weekly plan review link redirects to the history tab', async ({ page }) => {
  const { requests } = await setup(page, {
    weekPlan: {
      plan: [{
        code: 'phase_opening',
        title: 'Повторить дебют',
        action: 'Открыть разбор',
        why: 'На основе партий',
      }],
    },
  });
  await page.goto('/rewards');
  const action = page.locator('.week-plan-card__action');
  await expect(action).toBeVisible();
  await expect(action).toHaveAttribute('href', '/review');
  await action.click();
  await expect(page).toHaveURL(/\/mistakes\?tab=history$/);
  await expect(page.locator('.game-mistakes-tabs').getByRole('link', { name: 'История партий' }))
    .toHaveAttribute('aria-current', 'page');
  await expect(page.locator('.review-game-row').filter({ hasText: 'PvP · Соперник' })).toBeVisible();
  expect(requests.filter((r) => r.pathname === '/api/game/mistakes')).toEqual([]);
});

test('weekly plan opens the ECO search and closes without changing the game', async ({ page }) => {
  const { requests } = await setup(page, {
    weekPlan: { plan: [{ code: 'opening_C50', title: 'Итальянская партия', action: 'Повторить линию' }] },
  });
  await page.goto('/rewards');
  await page.locator('.week-plan-card__action').click();
  await expect(page.getByRole('searchbox', { name: 'Поиск дебюта' })).toHaveValue('C50');
  await expect.poll(() => requests.some(r => r.pathname === '/api/knowledge/openings/search'
    && new URLSearchParams(r.search).get('q') === 'C50')).toBe(true);
  await page.locator('.opening-explorer-result').filter({ hasText: 'Итальянская партия' }).click();
  await expect(page.getByRole('button', { name: '← Назад', exact: true })).toBeEnabled();
  await page.getByRole('button', { name: 'Закрыть разбор дебютов' }).click();
  await expect(page).toHaveURL(/\/play$/);
});

test('weekly plan requests puzzles for the selected topic', async ({ page }) => {
  const { requests } = await setup(page, {
    weekPlan: { plan: [{ code: 'topic_king-safety', title: 'Мат', action: 'Решать' }] },
  });
  await page.goto('/rewards');
  await page.locator('.week-plan-card__action').click();
  await expect.poll(() => requests.some(r => r.pathname === '/api/learning/puzzles'
    && new URLSearchParams(r.search).get('topic') === 'king-safety')).toBe(true);
});

test('mistake status and page survive a visit to the source game', async ({ page }) => {
  await setup(page, { mistakes: { items: [mistakeCard(51)], total: 25 } });
  await page.goto('/mistakes');
  await page.locator('.gm-filter').getByText('Не разобрано').click();
  await page.getByRole('button', { name: /Далее/ }).click();
  await page.locator('.game-mistakes-card').click();
  await page.locator('.gm-detail-link').click();
  await page.locator('.review-back').click();
  await expect(page).toHaveURL(/\/mistakes\?status=new&page=2$/);
  await expect(page.locator('.gm-filter').getByText('Не разобрано')).toHaveAttribute('aria-pressed', 'true');
});

test('history filter survives a game opened in a separate tab', async ({ page }) => {
  await setup(page);
  await page.goto('/mistakes?tab=history');
  await page.locator('.archive-tools').getByText('С людьми').click();
  const link = page.locator('.review-game-row');
  await expect(link).toHaveAttribute('href', '/review/game/server-7001?kind=pvp');
  await page.goto(await link.getAttribute('href'));
  await page.locator('.review-back').click();
  await expect(page.locator('.archive-tools').getByText('С людьми')).toHaveAttribute('aria-pressed', 'true');
});
