import { test, expect } from '@playwright/test';

const user = {
  id: 41,
  login: 'test-player',
  nickname: 'Тестовый игрок',
  elo: 1200,
  role: 'learner',
  onboarding_completed: true,
};

const START_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
const EMPTY_RESULTS = Array(10).fill(null);

function playersPair({
  hostId = 41,
  guestId = 52,
  hostName = 'Тестовый игрок',
  guestName = 'Соперник',
  hostScore = 0,
  guestScore = 0,
  hostResults = EMPTY_RESULTS,
  guestResults = EMPTY_RESULTS,
  hostIndex = 0,
  guestIndex = 0,
} = {}) {
  return {
    host: {
      user_id: hostId, display_name: hostName, elo: 1200, connected: true,
      score: hostScore, index: hostIndex, finished: false, results: [...hostResults],
    },
    guest: {
      user_id: guestId, display_name: guestName, elo: 1200, connected: true,
      score: guestScore, index: guestIndex, finished: false, results: [...guestResults],
    },
  };
}

function waitingSnapshot({ code = 'D7K2M', format = 'series', youRole = 'host', hostId = 41 } = {}) {
  const players = format === 'series'
    ? {
      host: { user_id: hostId, display_name: 'Тестовый игрок', elo: 1200, connected: true, score: 0, index: 0, finished: false, results: [...EMPTY_RESULTS] },
      guest: { user_id: null, display_name: '', elo: null, connected: false, score: 0, index: 0, finished: false, results: [...EMPTY_RESULTS] },
    }
    : {
      host: { user_id: hostId, display_name: 'Тестовый игрок', elo: 1200, connected: true, score: 0 },
      guest: { user_id: null, display_name: '', elo: null, connected: false, score: 0 },
    };
  return {
    game_id: code, format, phase: 'waiting', revision: 0, host_id: hostId, you_role: youRole,
    open_seat: 'guest', waiting_opponent: true, players,
    series: format === 'series'
      ? { length: 10, duration_seconds: 600, remaining: 600, timer_running: false, puzzle_index: 0, finished: false }
      : null,
    round: null, puzzle: null, result: null, rematch_offered_by: null, rematch_id: null,
  };
}

function seriesPlaying(overrides = {}) {
  return {
    ...waitingSnapshot({ youRole: 'host' }),
    phase: 'playing', revision: 1, waiting_opponent: false, open_seat: null,
    players: playersPair(),
    series: { length: 10, duration_seconds: 600, remaining: 595, timer_running: true, puzzle_index: 0, finished: false },
    puzzle: { id: 'S1', fen: START_FEN, rating: 800, themes: ['mateIn1'] },
    ...overrides,
  };
}

function penaltyPlaying(overrides = {}) {
  return {
    game_id: 'Q7K2M', format: 'penalty', phase: 'playing', revision: 1, host_id: 41, you_role: 'host',
    open_seat: null, waiting_opponent: false,
    players: {
      host: { user_id: 41, display_name: 'Тестовый игрок', elo: 1200, connected: true, score: 0 },
      guest: { user_id: 52, display_name: 'Соперник', elo: 1200, connected: true, score: 0 },
    },
    series: null,
    round: {
      number: 1, regular_rounds: 5, sudden_death: false, first_mover: 'host', active_role: 'host',
      outcomes: { host: null, guest: null }, attempt_remaining: 58, attempt_running: true, history: [],
    },
    puzzle: { id: 'P1', fen: START_FEN, rating: 1500, themes: ['mateIn1'] },
    result: null, rematch_offered_by: null, rematch_id: null,
    ...overrides,
  };
}

async function setUpPage(page, { signedIn = true } = {}) {
  if (signedIn) {
    await page.addInitScript((profile) => {
      localStorage.setItem('gigachess_access', 'mock-access-token');
      localStorage.setItem('gigachess_user', JSON.stringify(profile));
      localStorage.setItem('gigachess_last_ui_activity', String(Date.now()));
    }, user);
  }
  await page.route('**/api/**', (route) => route.fulfill({ json: {} }));
  await page.route('**/api/auth/me', (route) => route.fulfill({ json: { user: signedIn ? user : null } }));
  await page.route('**/api/auth/activity', (route) => route.fulfill({ json: { ok: true } }));
  await page.route('**/api/eval', (route) => route.fulfill({ json: {} }));
  await page.route('**/api/game/maia-achievements', (route) => route.fulfill({ json: {} }));
  await page.route('**/api/pvp/lobby', (route) => route.fulfill({ json: { rooms: [] } }));
}

function createDuelMock(page, options = {}) {
  const api = {
    state: options.state || null,
    joinStates: options.joinStates || {},
    createResponse: options.createResponse || { game_id: 'D7K2M', format: 'series' },
    quickResponse: options.quickResponse || { game_id: 'Q9K2M', format: 'series', joined: false },
    rooms: options.rooms || {},
    sockets: [],
    socketsMeta: [],
    calls: { create: [], quick: [], join: [], delete: [], lobby: [], moves: [], requests: [] },
    closeFirstWith: options.closeFirstWith || null,
    forbiddenDetail: options.forbiddenDetail || 'Нужно согласие родителя',
    lobbyStatus: options.lobbyStatus || null,
    createStatus: options.createStatus || null,
    send(event) {
      const socket = api.sockets[api.sockets.length - 1];
      if (socket) socket.send(JSON.stringify(event));
    },
  };
  page.on('request', (request) => {
    if (request.url().includes('/api/pvp/puzzle-duels')) api.calls.requests.push(request.url());
  });
  page.route(/\/api\/pvp\/puzzle-duels\/lobby\?format=/, (route) => {
    const format = new URL(route.request().url()).searchParams.get('format');
    api.calls.lobby.push(format);
    if (api.lobbyStatus) return route.fulfill({ status: api.lobbyStatus, json: { detail: api.forbiddenDetail } });
    return route.fulfill({ json: { rooms: api.rooms[format] || [] } });
  });
  page.route(/\/api\/pvp\/puzzle-duels\/rooms$/, (route) => {
    const body = route.request().postDataJSON();
    api.calls.create.push(body);
    if (api.createStatus) return route.fulfill({ status: api.createStatus, json: { detail: api.forbiddenDetail } });
    return route.fulfill({
      json: {
        ...api.createResponse,
        room_code: api.createResponse.game_id,
        format: body.format,
        host_id: 41,
      },
    });
  });
  page.route(/\/api\/pvp\/puzzle-duels\/quick$/, (route) => {
    const body = route.request().postDataJSON();
    api.calls.quick.push(body);
    return route.fulfill({
      json: {
        ...api.quickResponse,
        room_code: api.quickResponse.game_id,
        format: body.format,
      },
    });
  });
  page.route(/\/api\/pvp\/puzzle-duels\/rooms\/[A-Z0-9]+\/join$/, (route) => {
    const match = route.request().url().match(/\/rooms\/([A-Z0-9]+)\/join$/);
    const code = match ? match[1] : '';
    api.calls.join.push(code);
    return route.fulfill({ json: api.joinStates[code] || api.state });
  });
  page.route(/\/api\/pvp\/puzzle-duels\/rooms\/[A-Z0-9]+$/, (route) => {
    if (route.request().method() === 'DELETE') {
      api.calls.delete.push(route.request().url().split('/').pop());
      return route.fulfill({ status: 204, body: '' });
    }
    return route.fulfill({ json: api.state });
  });
  page.routeWebSocket('**/ws/pvp/puzzle-duels/**', (socket) => {
    api.sockets.push(socket);
    api.socketsMeta.push({
      url: socket.url(),
      protocols: typeof socket.protocols === 'function' ? socket.protocols() : [],
    });
    socket.onMessage((raw) => {
      try { api.calls.moves.push(JSON.parse(raw)); } catch { /* ignore malformed */ }
    });
    if (api.closeFirstWith && api.sockets.length === 1) {
      const { code, reason } = api.closeFirstWith;
      socket.send(JSON.stringify({ type: 'state', data: api.state }));
      void socket.close({ code, reason });
      return;
    }
    const state = options.socketState ? options.socketState(socket.url().split('/').pop(), api) : api.state;
    if (state) socket.send(JSON.stringify({ type: 'state', data: state }));
  });
  return api;
}

async function expectNoHorizontalScroll(page) {
  const viewport = await page.evaluate(() => ({
    width: document.documentElement.scrollWidth,
    client: document.documentElement.clientWidth,
  }));
  expect(viewport.width).toBeLessThanOrEqual(viewport.client);
}

// Regression: the inactive "Дуэль задач" tab used to have tabIndex=-1 with no
// arrow-key handler, so a keyboard-only user could not open the duel tab.
test('qa: duel tab is reachable from the keyboard', async ({ page }) => {
  await setUpPage(page);
  createDuelMock(page, { state: waitingSnapshot() });
  await page.goto('/play?mode=human');
  const partyTab = page.getByRole('tab', { name: 'Партия' });
  const duelTab = page.getByRole('tab', { name: 'Дуэль задач' });
  await expect(partyTab).toHaveAttribute('aria-selected', 'true');

  await partyTab.focus();
  await page.keyboard.press('ArrowRight');
  let focusedText = await page.evaluate(() => document.activeElement?.textContent?.trim() || '');
  if (!focusedText.includes('Дуэль задач')) {
    await partyTab.focus();
    for (let i = 0; i < 3; i += 1) {
      await page.keyboard.press('Tab');
      focusedText = await page.evaluate(() => document.activeElement?.textContent?.trim() || '');
      if (focusedText.includes('Дуэль задач')) break;
    }
  }
  expect(focusedText).toContain('Дуэль задач');
  await page.keyboard.press('Enter');
  await expect(page).toHaveURL(/\/play\?mode=human&duel=series$/);
  await expect(duelTab).toHaveAttribute('aria-selected', 'true');
  await expect(page.getByRole('heading', { name: /Дуэль задач/ })).toBeVisible();
});

// Regression: maxLength=5 used to truncate a pasted invite URL to "HTTPS"
// before normalizeDuelCode() (which parses "#DUEL/<code>") could see it.
test('qa: pasting an invite link into the code field extracts the code', async ({ page }) => {
  await setUpPage(page);
  const api = createDuelMock(page, {
    state: waitingSnapshot(),
    joinStates: { D7K2M: waitingSnapshot() },
  });
  await page.goto('/play?mode=human&duel=series');
  const input = page.locator('#duel-code');
  await input.focus();
  await page.keyboard.insertText('https://gigachess.ru/play?mode=human&duel=series#duel/D7K2M');
  await expect(input).toHaveValue('D7K2M');
  await page.getByRole('button', { name: 'Войти по коду' }).click();
  await expect.poll(() => api.calls.join.length).toBe(1);
  expect(api.calls.join[0]).toBe('D7K2M');
  await expect(page).toHaveURL(/\/play\?mode=human&duel=series#duel\/D7K2M$/);
  await expect(page.getByLabel('Код комнаты D7K2M')).toBeVisible();
});

test('qa: entering a code manually and pressing Enter joins the room', async ({ page }) => {
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await setUpPage(page);
  const api = createDuelMock(page, {
    state: waitingSnapshot(),
    joinStates: { D7K2M: waitingSnapshot() },
  });
  await page.goto('/play?mode=human&duel=series');
  const input = page.locator('#duel-code');
  await input.fill('d7k2m');
  await expect(input).toHaveValue('D7K2M');
  await input.press('Enter');
  await expect.poll(() => api.calls.join.length).toBe(1);
  expect(api.calls.join[0]).toBe('D7K2M');
  await expect(page).toHaveURL(/#duel\/D7K2M$/);
  await expect(page.getByLabel('Код комнаты D7K2M')).toBeVisible();
  await expectNoHorizontalScroll(page);
  expect(errors).toEqual([]);
});

test('qa: guest sees duel rules and every action opens the auth dialog without requests', async ({ page }) => {
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await setUpPage(page, { signedIn: false });
  const api = createDuelMock(page, { state: waitingSnapshot() });

  await page.goto('/play?mode=human&duel=series');
  await expect(page.getByRole('radiogroup', { name: 'Формат дуэли' }).getByRole('radio')).toHaveCount(2);
  const rules = page.getByRole('button', { name: 'Правила форматов' });
  await rules.click();
  await expect(page.getByText('Оба игрока получают одни и те же 10 задач')).toBeVisible();
  await expect(page.getByText('У каждого игрока 60 секунд на решение')).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(rules).toBeFocused();
  await expect(page.getByText(/Для дуэли/)).toBeVisible();

  await page.getByRole('button', { name: 'Создать комнату' }).click();
  await expect(page.getByRole('dialog')).toBeVisible();
  await page.getByRole('button', { name: 'Закрыть' }).click();
  await expect(page.getByRole('dialog')).toHaveCount(0);

  await page.getByRole('button', { name: 'Быстрый подбор' }).click();
  await expect(page.getByRole('dialog')).toBeVisible();
  await page.getByRole('button', { name: 'Закрыть' }).click();

  await page.locator('#duel-code').fill('D7K2M');
  await page.getByRole('button', { name: 'Войти по коду' }).click();
  await expect(page.getByRole('dialog')).toBeVisible();

  expect(api.calls.requests).toEqual([]);
  expect(api.calls.create).toEqual([]);
  expect(api.calls.quick).toEqual([]);
  expect(api.calls.join).toEqual([]);
  expect(api.sockets).toEqual([]);
  await expectNoHorizontalScroll(page);
  expect(errors).toEqual([]);
});

test('qa: server error is shown, unlocks the board and clears on the next result', async ({ page }) => {
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await setUpPage(page);
  const state = seriesPlaying();
  const solvedState = seriesPlaying({
    revision: 4,
    players: playersPair({ hostScore: 1, hostResults: [true, ...EMPTY_RESULTS.slice(1)], hostIndex: 1 }),
    series: { length: 10, duration_seconds: 600, remaining: 588, timer_running: true, puzzle_index: 1, finished: false },
    puzzle: { id: 'S2', fen: START_FEN, rating: 900, themes: ['fork'] },
  });
  const api = createDuelMock(page, { state, joinStates: { D7K2M: state } });

  await page.goto('/play?mode=human&duel=series#duel/D7K2M');
  await expect(page.getByText('Задача 1 из 10')).toBeVisible();
  await page.locator('.duel-board-wrap [data-square="e2"]').click();
  await page.locator('.duel-board-wrap [data-square="e4"]').click();
  await expect.poll(() => api.calls.moves.length).toBe(1);

  api.send({ type: 'error', status: 409, code: 'stale_puzzle', message: 'Задача уже сменилась', data: state });
  await expect(page.getByRole('alert')).toContainText('Задача уже сменилась');
  await expect(page.getByText('Задача 1 из 10')).toBeVisible();

  // movePending was reset by the error, so the next attempt can be sent.
  await page.locator('.duel-board-wrap [data-square="e2"]').click();
  await page.locator('.duel-board-wrap [data-square="e4"]').click();
  await expect.poll(() => api.calls.moves.length).toBe(2);
  expect(api.calls.moves[1]).toEqual({ action: 'move', puzzle_id: 'S1', move: 'e2e4' });

  api.send({ type: 'answer_result', user_id: 41, puzzle_id: 'S1', correct: true, reason: 'solved', data: solvedState });
  await expect(page.getByText('Задача 2 из 10')).toBeVisible();
  await expect(page.getByRole('alert')).toHaveCount(0);
  await expectNoHorizontalScroll(page);
  expect(errors).toEqual([]);
});

test('qa: websocket URL carries no access token and uses the duel endpoint', async ({ page }) => {
  await setUpPage(page);
  const api = createDuelMock(page, {
    state: waitingSnapshot(),
    joinStates: { D7K2M: waitingSnapshot() },
  });
  await page.goto('/play?mode=human&duel=series#duel/D7K2M');
  await expect(page.getByLabel('Код комнаты D7K2M')).toBeVisible();
  expect(api.socketsMeta.length).toBe(1);
  const socket = api.socketsMeta[0];
  expect(socket.url).toMatch(/\/ws\/pvp\/puzzle-duels\/D7K2M$/);
  expect(socket.url).not.toContain('mock-access-token');
  expect(socket.url).not.toContain('access.');
  expect(socket.protocols).toEqual(['gigachess', 'access.mock-access-token']);
  expect(api.calls.requests.length).toBeGreaterThan(0);
  expect(api.calls.requests.every((url) => !url.includes('mock-access-token'))).toBe(true);
});

test('qa: promotion dialog sends the chosen piece', async ({ page }) => {
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await setUpPage(page);
  const promotionFen = '4k3/P7/8/8/8/8/8/4K3 w - - 0 1';
  const state = seriesPlaying({
    puzzle: { id: 'S1', fen: promotionFen, rating: 800, themes: ['promotion'] },
  });
  const api = createDuelMock(page, { state, joinStates: { D7K2M: state } });

  await page.goto('/play?mode=human&duel=series#duel/D7K2M');
  await expect(page.locator('.duel-board-wrap [data-square="a7"]')).toBeVisible();
  await page.locator('.duel-board-wrap [data-square="a7"]').click();
  await page.locator('.duel-board-wrap [data-square="a8"]').click();
  await expect(page.getByRole('group', { name: 'Выберите фигуру для превращения' })).toBeVisible();
  expect(api.calls.moves).toEqual([]);
  await page.getByRole('button', { name: 'Ферзь' }).click();
  await expect.poll(() => api.calls.moves.length).toBe(1);
  expect(api.calls.moves[0]).toEqual({ action: 'move', puzzle_id: 'S1', move: 'a7a8q' });
  await expectNoHorizontalScroll(page);
  expect(errors).toEqual([]);
});

test('qa: open duel rooms list follows the selected format and joins by button', async ({ page }) => {
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await setUpPage(page);
  const guestPlayers = {
    host: { user_id: 52, display_name: 'Мария', elo: 1520, connected: true, score: 0, index: 0, finished: false, results: [...EMPTY_RESULTS] },
    guest: { user_id: 41, display_name: user.nickname, elo: 1200, connected: true, score: 0, index: 0, finished: false, results: [...EMPTY_RESULTS] },
  };
  const penaltyGuestPlayers = {
    host: { user_id: 52, display_name: 'Пётр', elo: 1620, connected: true, score: 0 },
    guest: { user_id: 41, display_name: user.nickname, elo: 1200, connected: true, score: 0 },
  };
  const penaltyState = penaltyPlaying({
    game_id: 'Q8K3M', you_role: 'guest', host_id: 52, players: penaltyGuestPlayers,
    round: {
      number: 1, regular_rounds: 5, sudden_death: false, first_mover: 'host', active_role: 'host',
      outcomes: { host: null, guest: null }, attempt_remaining: 57, attempt_running: true, history: [],
    },
    puzzle: null,
  });
  const api = createDuelMock(page, {
    state: penaltyState,
    rooms: {
      series: [{ game_id: 'D7K2M', format: 'series', host_name: 'Мария', host_elo: 1520, waiting_seconds: 125 }],
      penalty: [{ game_id: 'Q8K3M', format: 'penalty', host_name: 'Пётр', host_elo: 1620, waiting_seconds: 65 }],
    },
    joinStates: { Q8K3M: penaltyState },
    socketState: () => penaltyState,
  });

  await page.goto('/play?mode=human&duel=series');
  await page.locator('.duel-lobby-views').getByRole('tab', { name: /Комнаты/ }).click();
  const seriesRow = page.locator('.duel-room-row').filter({ hasText: 'D7K2M' });
  await expect(seriesRow).toBeVisible();
  await expect(seriesRow).toContainText('Мария');
  await expect(seriesRow).toContainText('1520 ELO');
  await expect(seriesRow).toContainText('ждёт 2 мин');
  await expect(page.locator('.duel-room-row').filter({ hasText: 'Q8K3M' })).toHaveCount(0);

  await page.getByRole('radio', { name: /Пенальти по очереди/ }).click();
  await expect(page).toHaveURL(/\/play\?mode=human&duel=penalty$/);
  const penaltyRow = page.locator('.duel-room-row').filter({ hasText: 'Q8K3M' });
  await expect(penaltyRow).toBeVisible();
  await expect(penaltyRow).toContainText('ждёт 1 мин');
  await expect.poll(() => api.calls.lobby.includes('penalty')).toBe(true);

  await penaltyRow.getByRole('button', { name: 'Присоединиться' }).click();
  await expect.poll(() => api.calls.join.length).toBe(1);
  expect(api.calls.join[0]).toBe('Q8K3M');
  await expect(page).toHaveURL(/\/play\?mode=human&duel=penalty#duel\/Q8K3M$/);
  await expect(page.getByLabel('Позиция соперника скрыта')).toBeVisible();
  await expect(page.getByText('Ход соперника: Пётр')).toBeVisible();
  await expectNoHorizontalScroll(page);
  expect(errors).toEqual([]);
});

test('qa: 4401 close reason is shown and retry reconnects the duel socket', async ({ page }) => {
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await setUpPage(page);
  const state = seriesPlaying();
  const api = createDuelMock(page, {
    state,
    joinStates: { D7K2M: state },
    closeFirstWith: { code: 4401, reason: 'Нужно согласие родителя' },
  });

  await page.goto('/play?mode=human&duel=series#duel/D7K2M');
  await expect(page.getByRole('alert')).toContainText('Нужно согласие родителя');
  await expect(page.getByRole('button', { name: 'Подключиться снова' })).toBeVisible();
  expect(api.calls.join).toEqual(['D7K2M']);

  await page.getByRole('button', { name: 'Подключиться снова' }).click();
  await expect.poll(() => api.calls.join.length).toBe(2);
  await expect.poll(() => api.sockets.length).toBe(2);
  await expect(page.getByRole('alert')).toHaveCount(0);
  await expect(page.locator('.duel-board-wrap [data-square="e2"]')).toBeVisible();
  await expectNoHorizontalScroll(page);
  expect(errors).toEqual([]);
});

test('qa: restricted 403 errors are displayed in the lobby and on create', async ({ page }) => {
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await setUpPage(page);
  const api = createDuelMock(page, {
    state: waitingSnapshot(),
    lobbyStatus: 403,
    createStatus: 403,
  });
  await page.goto('/play?mode=human&duel=series');
  const lobbyError = page.locator('.duel-inline-error');
  await expect(lobbyError).toBeVisible();
  await expect(lobbyError).toContainText('Нужно согласие родителя');

  await page.getByRole('button', { name: 'Создать комнату' }).click();
  const actionError = page.locator('.duel-error');
  await expect(actionError).toBeVisible();
  await expect(actionError).toContainText('Нужно согласие родителя');
  expect(api.sockets).toEqual([]);
  expect(errors).toEqual([]);
});

test('qa: room_closed event returns the host to the duel lobby with a notice', async ({ page }) => {
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await setUpPage(page);
  const state = waitingSnapshot();
  const api = createDuelMock(page, { state, joinStates: { D7K2M: state } });
  await page.goto('/play?mode=human&duel=series#duel/D7K2M');
  await expect(page.getByLabel('Код комнаты D7K2M')).toBeVisible();

  api.send({ type: 'room_closed', reason: 'cancelled' });
  await expect(page).toHaveURL(/\/play\?mode=human&duel=series$/);
  await expect(page.getByRole('heading', { name: 'Формат дуэли' })).toBeVisible();
  await expect(page.getByText('Комната закрыта создателем.')).toBeVisible();
  expect(errors).toEqual([]);
});

test('qa: host leaving a waiting duel cancels the room', async ({ page }) => {
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await setUpPage(page);
  const state = waitingSnapshot();
  const api = createDuelMock(page, { state, joinStates: { D7K2M: state } });
  await page.goto('/play?mode=human&duel=series#duel/D7K2M');
  await expect(page.getByLabel('Код комнаты D7K2M')).toBeVisible();
  await page.getByRole('button', { name: /Выйти в лобби/ }).click();
  await expect.poll(() => api.calls.delete.length).toBe(1);
  expect(api.calls.delete[0]).toBe('D7K2M');
  await expect(page).toHaveURL(/\/play\?mode=human&duel=series$/);
  await expect(page.getByRole('heading', { name: 'Формат дуэли' })).toBeVisible();
  await expect(page.getByText('Комната отменена.')).toBeVisible();
  expect(errors).toEqual([]);
});

test('qa: error arriving after game_over does not leave an alert on the result screen', async ({ page }) => {
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await setUpPage(page);
  const state = seriesPlaying();
  const overState = seriesPlaying({
    phase: 'over',
    revision: 5,
    puzzle: null,
    players: playersPair({ hostScore: 1, guestScore: 0 }),
    series: { length: 10, duration_seconds: 600, remaining: 500, timer_running: false, puzzle_index: 10, finished: true },
    result: { winner_role: 'host', winner_user_id: 41, reason: 'time', score: { host: 1, guest: 0 }, by_user_id: null },
  });
  const api = createDuelMock(page, { state, joinStates: { D7K2M: state } });
  await page.goto('/play?mode=human&duel=series#duel/D7K2M');
  await expect(page.locator('.duel-board-wrap [data-square="e2"]')).toBeVisible();

  api.send({ type: 'game_over', result: overState.result, data: overState });
  const result = page.getByRole('status', { name: 'Итог дуэли' });
  await expect(result.getByRole('heading', { name: 'Победа!' })).toBeVisible();
  await expect(result).toContainText('Время серии вышло');

  api.send({ type: 'error', status: 409, code: 'match_over', message: 'Матч уже завершён', data: overState });
  await result.getByRole('button', { name: 'Реванш' }).click();
  api.send({
    type: 'rematch_offered',
    by: 41,
    data: { ...overState, revision: 6, rematch_offered_by: 41 },
  });
  await expect(page.getByRole('button', { name: 'Ждём ответа…' })).toBeVisible();
  await expect(page.getByRole('alert')).toHaveCount(0);
  expect(errors).toEqual([]);
});

test('qa: result screen decline and accept rematch buttons send ws actions', async ({ page }) => {
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await setUpPage(page);
  const finished = seriesPlaying({
    phase: 'over',
    revision: 9,
    puzzle: null,
    series: { length: 10, duration_seconds: 600, remaining: 120, timer_running: false, puzzle_index: 10, finished: true },
    players: playersPair({ hostScore: 10, guestScore: 8 }),
    result: { winner_role: 'host', winner_user_id: 41, reason: 'series_complete', score: { host: 10, guest: 8 }, by_user_id: null },
  });
  const api = createDuelMock(page, { state: finished, joinStates: { D7K2M: finished } });
  await page.goto('/play?mode=human&duel=series#duel/D7K2M');
  const result = page.getByRole('status', { name: 'Итог дуэли' });
  await expect(result.getByRole('heading', { name: 'Победа!' })).toBeVisible();

  api.send({ type: 'rematch_offered', by: 52, data: { ...finished, revision: 10, rematch_offered_by: 52 } });
  await expect(result.getByRole('button', { name: 'Принять реванш' })).toBeVisible();
  await result.getByRole('button', { name: 'Отклонить' }).click();
  await expect.poll(() => api.calls.moves.length).toBe(1);
  expect(api.calls.moves[0]).toEqual({ action: 'rematch_decline' });

  api.send({ type: 'rematch_declined', by: 52, data: { ...finished, revision: 11, rematch_offered_by: null } });
  await expect(page.getByText('Соперник отклонил реванш.')).toBeVisible();
  api.send({ type: 'rematch_offered', by: 52, data: { ...finished, revision: 12, rematch_offered_by: 52 } });
  await result.getByRole('button', { name: 'Принять реванш' }).click();
  await expect.poll(() => api.calls.moves.length).toBe(2);
  expect(api.calls.moves[1]).toEqual({ action: 'rematch' });
  expect(errors).toEqual([]);
});

test('late series response cannot replace penalty rooms', async ({ page }) => {
  await setUpPage(page);
  createDuelMock(page, { rooms: { penalty: [
    { game_id: 'P0001', host_name: 'Лев', waiting_seconds: 5, format: 'penalty' },
  ] } });
  let release;
  const gate = new Promise(resolve => { release = resolve; });
  await page.route('**/puzzle-duels/lobby?format=series', async route => {
    await gate;
    await route.fulfill({ json: { rooms: [{ game_id: 'S0001', host_name: 'Анна' }] } });
  });
  const first = page.waitForRequest('**/puzzle-duels/lobby?format=series');
  await page.goto('/play?mode=human&duel=series');
  await first;
  await page.getByRole('tab', { name: /Комнаты/ }).click();
  await page.getByRole('radio', { name: /Пенальти/ }).click();
  const row = page.locator('.duel-room-row');
  await expect(row).toContainText('только что');
  const late = page.waitForResponse('**/puzzle-duels/lobby?format=series');
  release();
  await (await late).finished();
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  await expect(row).toContainText('P0001');
});

test('finishing a series shows actual score and no playable board', async ({ page }) => {
  await setUpPage(page);
  const state = seriesPlaying({
    puzzle: null, players: playersPair({ hostScore: 4, hostIndex: 10 }),
    series: { length: 10, finished: true, puzzle_index: 10, timer_running: true, remaining: 45 },
  });
  createDuelMock(page, { state, joinStates: { D7K2M: state } });
  await page.goto('/play?mode=human&duel=series#duel/D7K2M');
  await expect(page.getByText('Решено 4 из 10', { exact: false })).toBeVisible();
  await expect(page.locator('.duel-board-wrap')).toHaveCount(0);
});
