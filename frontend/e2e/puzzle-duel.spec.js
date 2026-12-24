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

function playersPair({ hostScore = 0, guestScore = 0, hostResults = EMPTY_RESULTS, guestResults = EMPTY_RESULTS, hostIndex = 0, guestIndex = 0 } = {}) {
  return {
    host: {
      user_id: 41, display_name: 'Тестовый игрок', elo: 1200, connected: true,
      score: hostScore, index: hostIndex, finished: false, results: [...hostResults],
    },
    guest: {
      user_id: 52, display_name: 'Соперник', elo: 1200, connected: true,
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
  await page.route('**/api/auth/me', (route) => route.fulfill({ json: { user } }));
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
    calls: { create: [], quick: [], join: [], delete: [], moves: [], sockets: [] },
    closeFirstWith: options.closeFirstWith || null,
    send(event) {
      const socket = api.sockets[api.sockets.length - 1];
      if (socket) socket.send(JSON.stringify(event));
    },
  };
  api.joinRoute = (route) => {
    const match = route.request().url().match(/\/rooms\/([A-Z0-9]+)\/join$/);
    const code = match ? match[1] : '';
    api.calls.join.push(code);
    const snapshot = api.joinStates[code] || api.state;
    return route.fulfill({ json: snapshot });
  };
  page.route(/\/api\/pvp\/puzzle-duels\/lobby\?format=/, (route) => {
    const format = new URL(route.request().url()).searchParams.get('format');
    return route.fulfill({ json: { rooms: api.rooms[format] || [] } });
  });
  page.route(/\/api\/pvp\/puzzle-duels\/rooms$/, (route) => {
    const body = route.request().postDataJSON();
    api.calls.create.push(body);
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
  page.route(/\/api\/pvp\/puzzle-duels\/rooms\/[A-Z0-9]+\/join$/, api.joinRoute);
  page.route(/\/api\/pvp\/puzzle-duels\/rooms\/[A-Z0-9]+$/, (route) => {
    if (route.request().method() === 'DELETE') {
      api.calls.delete.push(route.request().url().split('/').pop());
      return route.fulfill({ status: 204, body: '' });
    }
    return route.fulfill({ json: api.state });
  });
  page.routeWebSocket('**/ws/pvp/puzzle-duels/**', (socket) => {
    api.sockets.push(socket);
    api.calls.sockets.push(socket.url());
    socket.onMessage((raw) => {
      try { api.calls.moves.push(JSON.parse(raw)); } catch { /* ignore */ }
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

test('play page has party and duel tabs; duel subtree keeps format in the URL', async ({ page }, testInfo) => {
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await setUpPage(page);
  const api = createDuelMock(page, { state: waitingSnapshot() });

  await page.goto('/play?mode=human');
  await expect(page.getByRole('heading', { name: /Партия с другом/ })).toBeVisible();
  await expect(page.locator('.pvp-topline .play-mode-picker__options button')).toHaveCount(3);
  const partyTab = page.getByRole('tab', { name: 'Партия' });
  const duelTab = page.getByRole('tab', { name: 'Дуэль задач' });
  await expect(partyTab).toHaveAttribute('aria-selected', 'true');
  await expect(duelTab).toHaveAttribute('aria-selected', 'false');

  await partyTab.focus();
  await page.keyboard.press('ArrowRight');
  await expect(duelTab).toBeFocused();
  await expect(duelTab).toHaveAttribute('aria-selected', 'true');
  await expect(page).toHaveURL(/\/play\?mode=human&duel=series$/);
  await page.keyboard.press('ArrowLeft');
  await expect(partyTab).toBeFocused();
  await expect(page).toHaveURL(/\/play\?mode=human$/);

  await duelTab.click();
  await expect(page).toHaveURL(/\/play\?mode=human&duel=series$/);
  await expect(page.getByRole('heading', { name: /Дуэль задач/ })).toBeVisible();
  await expect(duelTab).toHaveAttribute('aria-selected', 'true');
  await expect(page.getByRole('button', { name: 'С роботом' })).toBeVisible();
  await expect(page.getByRole('button', { name: 'PvP' })).toHaveAttribute('aria-pressed', 'true');
  await expect(page.getByRole('radiogroup', { name: 'Формат дуэли' }).getByRole('radio')).toHaveCount(2);
  await expect(page.getByRole('radio', { name: /Серия по нарастающей/ })).toHaveAttribute('aria-checked', 'true');
  await expect(page.getByRole('radio', { name: /Пенальти по очереди/ })).toHaveAttribute('aria-checked', 'false');
  await expectNoHorizontalScroll(page);

  await page.getByRole('radio', { name: /Пенальти по очереди/ }).click();
  await expect(page).toHaveURL(/\/play\?mode=human&duel=penalty$/);
  await expect(page.getByRole('radio', { name: /Пенальти по очереди/ })).toHaveAttribute('aria-checked', 'true');

  await page.reload();
  await expect(page.getByRole('heading', { name: /Дуэль задач/ })).toBeVisible();
  await expect(page.getByRole('radio', { name: /Пенальти по очереди/ })).toHaveAttribute('aria-checked', 'true');

  await page.getByRole('tab', { name: 'Партия' }).click();
  await expect(page).toHaveURL(/\/play\?mode=human$/);
  await expect(page.getByRole('heading', { name: /Партия с другом/ })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Создать комнату' })).toBeVisible();
  await expectNoHorizontalScroll(page);
  expect(api.calls.create).toEqual([]);
  expect(api.calls.quick).toEqual([]);
  if (testInfo.project.name === 'desktop') {
    const tabs = await page.locator('.pvp-mode-tabs').boundingBox();
    const picker = await page.locator('.pvp-topline .play-mode-picker__options').boundingBox();
    const center = await page.evaluate(() => document.documentElement.clientWidth / 2);
    const stacked = tabs.y >= picker.y + picker.height;
    if (stacked) {
      for (const box of [tabs, picker]) expect(Math.abs(box.x + box.width / 2 - center)).toBeLessThan(2);
    } else {
      expect(tabs.x).toBeGreaterThanOrEqual(picker.x + picker.width);
      expect(Math.abs((picker.x + tabs.x + tabs.width) / 2 - center)).toBeLessThan(4);
    }
  }
  expect(errors).toEqual([]);
});

test('switching to the duel tab keeps the chess room and its socket', async ({ page }) => {
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await setUpPage(page);
  createDuelMock(page, { state: waitingSnapshot() });
  const chessState = waitingSnapshot({ code: 'ABCDE' });
  chessState.players.host.display_name = user.nickname;
  chessState.players.guest.user_id = null;
  await page.route(/\/api\/pvp\/rooms$/, (route) => route.fulfill({
    json: { game_id: 'ABCDE', room_code: 'ABCDE', color: 'white', time_control: 180, increment: 2 },
  }));
  await page.route('**/api/pvp/rooms/ABCDE', (route) => route.fulfill({ json: {
    game_id: 'ABCDE', fen: START_FEN, turn: 'white', is_check: false, white_time: 180, black_time: 180,
    game_over: false, result: null, reason: null, waiting_opponent: true, open_seat: 'black',
    white_player: { user_id: 41, display_name: user.nickname, elo: 1200, connected: true },
    black_player: { user_id: null, display_name: '', elo: null, connected: false },
    time_control: 180, increment: 2, host_id: 41, moves: [], last_move: null,
    clock_running: false, draw_offered_by: null, rematch_id: null, revision: 1,
  } }));
  const chessConnections = [];
  await page.routeWebSocket(/\/ws\/pvp\/[A-Z0-9]{5}$/, (socket) => {
    chessConnections.push(socket.url());
    socket.send(JSON.stringify({ type: 'game_state', data: {
      game_id: 'ABCDE', fen: START_FEN, turn: 'white', is_check: false, white_time: 180, black_time: 180,
      game_over: false, result: null, reason: null, waiting_opponent: true, open_seat: 'black',
      white_player: { user_id: 41, display_name: user.nickname, elo: 1200, connected: true },
      black_player: { user_id: null, display_name: '', elo: null, connected: false },
      time_control: 180, increment: 2, host_id: 41, moves: [], last_move: null,
      clock_running: false, draw_offered_by: null, rematch_id: null, revision: 1,
    } }));
  });

  await page.goto('/play?mode=human');
  await page.getByRole('button', { name: 'Создать комнату' }).click();
  await expect(page).toHaveURL(/\/play\?mode=human#pvp\/ABCDE$/);
  await expect(page.getByLabel('Код комнаты ABCDE')).toBeVisible();

  await page.getByRole('tab', { name: 'Дуэль задач' }).click();
  await expect(page).toHaveURL(/\/play\?mode=human&duel=series$/);
  await expect(page.getByRole('heading', { name: /Дуэль задач/ })).toBeVisible();
  await expect(page.getByRole('radio', { name: /Серия по нарастающей/ })).toBeVisible();

  await page.getByRole('tab', { name: 'Партия' }).click();
  await expect(page).toHaveURL(/\/play\?mode=human#pvp\/ABCDE$/);
  await expect(page.getByLabel('Код комнаты ABCDE')).toBeVisible();
  await expect(page.locator('.pvp-panel[data-connected=true]')).toBeVisible();
  expect(chessConnections.length).toBe(1);
  expect(errors).toEqual([]);
});

test('duel lobby creates rooms, shows invite controls and cancels', async ({ page }, testInfo) => {
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await setUpPage(page);
  const api = createDuelMock(page, {
    state: waitingSnapshot(),
    joinStates: { D7K2M: waitingSnapshot(), Q9K2M: waitingSnapshot({ code: 'Q9K2M', format: 'penalty' }) },
    quickResponse: { game_id: 'Q9K2M', format: 'penalty', joined: false },
  });

  await page.goto('/play?mode=human&duel=series');
  await expect(page.getByRole('heading', { name: 'Формат дуэли' })).toBeVisible();
  await page.getByRole('button', { name: 'Создать комнату' }).click();

  await expect(page).toHaveURL(/\/play\?mode=human&duel=series#duel\/D7K2M$/);
  expect(api.calls.create).toEqual([{ format: 'series' }]);
  expect(api.calls.join).toContain('D7K2M');
  await expect(page.getByLabel('Код комнаты D7K2M')).toBeVisible();
  await expect(page.locator('.duel-code-cell')).toHaveCount(5);
  if (testInfo.project.name === 'desktop') {
    await expect(page.locator('.duel-invite svg')).toBeVisible();
  } else {
    await expect(page.locator('.duel-waiting')).toBeVisible();
    await page.getByRole('button', { name: 'Показать QR-код' }).click();
    const qrDialog = page.getByRole('dialog', { name: 'QR-код для входа в дуэль' });
    await expect(qrDialog).toBeVisible();
    await expect(qrDialog.locator('svg')).toBeVisible();
    await qrDialog.getByRole('button', { name: 'Закрыть' }).click();
  }
  await expect(page.locator('#duel-invite-link')).toHaveValue(/\/play\?mode=human&duel=series#duel\/D7K2M$/);
  await expect(page.getByRole('button', { name: 'Скопировать код' })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Скопировать ссылку' })).toBeVisible();
  await expect(page.getByRole('status').filter({ hasText: 'Отправьте другу код или ссылку' })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Ожидаем соперника' })).toBeVisible();
  await expectNoHorizontalScroll(page);

  await page.getByRole('button', { name: 'Отменить комнату' }).click();
  await expect(page).toHaveURL(/\/play\?mode=human&duel=series$/);
  expect(api.calls.delete).toEqual(['D7K2M']);
  await expect(page.getByRole('heading', { name: 'Формат дуэли' })).toBeVisible();
  await expect(page.getByText('Комната отменена.')).toBeVisible();
  const noticeInView = await page.evaluate(() => {
    const notice = document.querySelector('.duel-notice')?.getBoundingClientRect();
    return Boolean(
      notice && notice.top >= 0 && notice.bottom <= window.innerHeight
      && notice.left >= 0 && notice.right <= window.innerWidth,
    );
  });
  expect(noticeInView).toBe(true);

  await page.locator('#duel-code').fill('https://gigachess.ru/play?mode=human&duel=series#duel/abcde');
  await expect(page.locator('#duel-code')).toHaveValue('ABCDE');
  await expect(page.getByRole('button', { name: 'Войти по коду' })).toBeEnabled();
  await page.locator('#duel-code').fill('');

  await page.getByRole('radio', { name: /Серия по нарастающей/ }).focus();
  await page.keyboard.press('ArrowRight');
  await expect(page.getByRole('radio', { name: /Пенальти по очереди/ })).toBeFocused();
  await expect(page.getByRole('radio', { name: /Пенальти по очереди/ })).toHaveAttribute('aria-checked', 'true');
  await expect(page).toHaveURL(/\/play\?mode=human&duel=penalty$/);
  await page.getByRole('button', { name: 'Быстрый подбор' }).click();
  await expect(page).toHaveURL(/\/play\?mode=human&duel=penalty#duel\/Q9K2M$/);
  expect(api.calls.quick).toEqual([{ format: 'penalty' }]);
  await expect(page.getByLabel('Код комнаты Q9K2M')).toBeVisible();
  await expect(page.getByText('Пенальти по очереди')).toBeVisible();
  await expectNoHorizontalScroll(page);
  expect(errors).toEqual([]);
});

test('penalty game hides the opponent puzzle and follows turns and results', async ({ page }) => {
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await setUpPage(page);
  const guestPlayers = (guestScore = 0) => ({
    host: { user_id: 52, display_name: 'Соперник', elo: 1200, connected: true, score: 0 },
    guest: { user_id: 41, display_name: 'Тестовый игрок', elo: 1200, connected: true, score: guestScore },
  });
  const guestTurnState = penaltyPlaying({
    you_role: 'guest',
    players: guestPlayers(),
    round: {
      number: 1, regular_rounds: 5, sudden_death: false, first_mover: 'host', active_role: 'host',
      outcomes: { host: null, guest: null }, attempt_remaining: 58, attempt_running: true, history: [],
    },
    puzzle: null,
  });
  const myTurnState = penaltyPlaying({
    you_role: 'guest',
    players: guestPlayers(),
    round: {
      number: 1, regular_rounds: 5, sudden_death: false, first_mover: 'host', active_role: 'guest',
      outcomes: { host: false, guest: null }, attempt_remaining: 60, attempt_running: true, history: [],
    },
    puzzle: { id: 'P1', fen: START_FEN, rating: 1500, themes: ['mateIn1'] },
  });
  const api = createDuelMock(page, {
    state: guestTurnState,
    joinStates: { Q7K2M: guestTurnState },
  });

  await page.goto('/play?mode=human&duel=penalty#duel/Q7K2M');
  await expect(page.getByRole('heading', { name: /Дуэль задач/ })).toBeVisible();
  await expect(page.getByRole('tab', { name: 'Дуэль задач' })).toHaveAttribute('aria-selected', 'true');
  await expect(page.getByLabel('Позиция соперника скрыта')).toBeVisible();
  await expect(page.getByText('Позиция скрыта до вашего хода')).toBeVisible();
  await expect(page.locator('.duel-board-wrap')).toHaveCount(0);
  await expect(page.getByRole('status').filter({ hasText: 'Ход соперника' })).toBeVisible();
  await expectNoHorizontalScroll(page);

  api.send({ type: 'turn_started', round: 1, user_id: 41, data: myTurnState });
  await expect(page.locator('.duel-board-wrap [data-square="e2"]')).toBeVisible();
  await expect(page.getByRole('status').filter({ hasText: 'Ваш ход' })).toBeVisible();
  await page.locator('.duel-board-wrap [data-square="e2"]').click();
  await page.locator('.duel-board-wrap [data-square="e4"]').click();
  await expect.poll(() => api.calls.moves.length).toBe(1);
  expect(api.calls.moves[0]).toEqual({ action: 'move', puzzle_id: 'P1', move: 'e2e4' });

  const solvedState = penaltyPlaying({
    you_role: 'guest',
    revision: 3,
    players: guestPlayers(1),
    round: {
      number: 2, regular_rounds: 5, sudden_death: false, first_mover: 'guest', active_role: 'guest',
      outcomes: { host: null, guest: null }, attempt_remaining: 59, attempt_running: true,
      history: [{ round: 1, sudden_death: false, host: false, guest: true }],
    },
    puzzle: { id: 'P2', fen: START_FEN, rating: 1600, themes: ['fork'] },
  });
  api.send({ type: 'round_started', round: 2, first_mover: 'guest', data: solvedState });
  await expect(page.locator('.duel-puzzle-meta').getByText('Раунд 2 из 5')).toBeVisible();
  await expect(page.getByLabel('Раунд 1: решено')).toBeVisible();
  await expect(page.getByLabel('Раунд 1: промах')).toBeVisible();
  await expect(page.getByLabel('Очки: 1')).toBeVisible();
  await expectNoHorizontalScroll(page);

  const finishedState = {
    ...solvedState,
    phase: 'over',
    revision: 4,
    round: {
      ...solvedState.round,
      number: 6,
      sudden_death: true,
      active_role: null,
      attempt_running: false,
      attempt_remaining: 0,
      history: [
        { round: 1, sudden_death: false, host: false, guest: true },
        { round: 6, sudden_death: true, host: false, guest: true },
      ],
    },
    puzzle: null,
    result: { winner_role: 'guest', winner_user_id: 52, reason: 'sudden_death', score: { host: 2, guest: 3 }, by_user_id: null },
  };
  api.send({ type: 'game_over', result: finishedState.result, data: finishedState });
  const result = page.getByRole('status', { name: 'Итог дуэли' });
  await expect(result).toBeVisible();
  await expect(result.getByRole('heading', { name: 'Победа!' })).toBeVisible();
  await expect(result).toContainText('Серия пенальти завершена');
  await expectNoHorizontalScroll(page);

  await result.getByRole('button', { name: 'Выйти' }).click();
  await expect(page).toHaveURL(/\/play\?mode=human$/);
  await expect(page.getByRole('heading', { name: /Партия с другом/ })).toBeVisible();
  await page.getByRole('tab', { name: 'Дуэль задач' }).click();
  await expect(page).toHaveURL(/\/play\?mode=human&duel=penalty#duel\/Q7K2M$/);
  await expect(page.getByRole('status', { name: 'Итог дуэли' })).toBeVisible();

  await page.getByRole('status', { name: 'Итог дуэли' }).getByRole('button', { name: 'Новая дуэль' }).click();
  await expect(page).toHaveURL(/\/play\?mode=human&duel=penalty$/);
  await expect(page.getByRole('heading', { name: 'Формат дуэли' })).toBeVisible();
  expect(errors).toEqual([]);
});

test('series game applies moves, shows result and rematch transitions', async ({ page }, testInfo) => {
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await setUpPage(page);
  const state = seriesPlaying();
  const afterMove = seriesPlaying({
    revision: 2,
    puzzle: { id: 'S1', fen: 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1', rating: 800, themes: [] },
  });
  const afterReply = seriesPlaying({
    revision: 3,
    puzzle: { id: 'S1', fen: 'rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2', rating: 800, themes: [] },
  });
  const solvedState = seriesPlaying({
    revision: 4,
    players: playersPair({ hostScore: 1, guestScore: 0, hostResults: [true, ...EMPTY_RESULTS.slice(1)], hostIndex: 1 }),
    series: { length: 10, duration_seconds: 600, remaining: 588, timer_running: true, puzzle_index: 1, finished: false },
    puzzle: { id: 'S2', fen: START_FEN, rating: 900, themes: ['fork'] },
  });
  const finishedState = seriesPlaying({
    revision: 5,
    phase: 'over',
    players: playersPair({ hostScore: 2, guestScore: 1, hostResults: [true, true, ...EMPTY_RESULTS.slice(2)], guestResults: [true, false, ...EMPTY_RESULTS.slice(2)] }),
    series: { length: 10, duration_seconds: 600, remaining: 520, timer_running: false, puzzle_index: 2, finished: true },
    puzzle: null,
    result: { winner_role: 'host', winner_user_id: 41, reason: 'series_complete', score: { host: 2, guest: 1 }, by_user_id: null },
  });
  const api = createDuelMock(page, {
    state,
    joinStates: {
      D7K2M: state,
      R5K2M: waitingSnapshot({ code: 'R5K2M', youRole: 'guest', hostId: 52 }),
    },
  });

  await page.goto('/play?mode=human&duel=series#duel/D7K2M');
  await expect(page.getByText('Задача 1 из 10')).toBeVisible();
  await expect(page).toHaveURL(/\/play\?mode=human&duel=series#duel\/D7K2M$/);
  await expectNoHorizontalScroll(page);
  if (testInfo.project.name === 'desktop') {
    for (const viewport of [{ width: 1280, height: 720 }, { width: 1440, height: 900 }, { width: 1920, height: 1080 }]) {
      await page.setViewportSize(viewport);
      await expect.poll(async () => page.evaluate((height) => {
        const game = document.querySelector('.duel-game')?.getBoundingClientRect();
        const actions = document.querySelector('.duel-game-actions')?.getBoundingClientRect();
        const board = document.querySelector('.duel-board-wrap')?.getBoundingClientRect();
        const panel = document.querySelector('.duel-hud')?.getBoundingClientRect();
        return Boolean(game && actions && board && panel
          && Math.max(game.bottom, actions.bottom) <= height
          && board.width >= height * 0.72
          && board.left >= game.left && board.left - game.left < 24
          && panel.left >= board.right && panel.left - board.right < 28);
      }, viewport.height)).toBe(true);
    }
    await page.setViewportSize({ width: 1280, height: 720 });
    const fit = await page.evaluate(() => {
      const box = (selector) => document.querySelector(selector)?.getBoundingClientRect();
      return {
        viewport: window.innerHeight,
        tracksBottom: box('.duel-tracks')?.bottom,
        actionsBottom: box('.duel-game-actions')?.bottom,
        cardBottom: box('.duel-game')?.bottom,
        pickerWidth: box('.pvp-topline .play-mode-picker')?.width,
        tabsRight: box('.pvp-mode-tabs')?.right,
        stageRight: box('.duel-stage')?.right,
      };
    });
    expect(fit.pickerWidth).toBeLessThanOrEqual(391);
    expect(fit.tabsRight).toBeLessThanOrEqual(fit.stageRight + 1);
    expect(fit.tracksBottom).toBeLessThanOrEqual(fit.viewport);
    expect(fit.actionsBottom).toBeLessThanOrEqual(fit.viewport);
    expect(fit.cardBottom).toBeLessThanOrEqual(fit.viewport);
  }
  if (testInfo.project.name === 'mobile') {
    const names = await page.evaluate(() => [...document.querySelectorAll('.duel-player-copy b')].map((el) => ({
      scrollWidth: el.scrollWidth,
      clientWidth: el.clientWidth,
      scrollHeight: el.scrollHeight,
      clientHeight: el.clientHeight,
    })));
    expect(names.length).toBe(2);
    for (const name of names) {
      expect(name.scrollWidth).toBeLessThanOrEqual(name.clientWidth + 1);
      expect(name.scrollHeight).toBeLessThanOrEqual(name.clientHeight + 1);
    }
  }

  await page.locator('.duel-board-wrap [data-square="e2"]').click();
  await page.locator('.duel-board-wrap [data-square="e4"]').click();
  await expect.poll(() => api.calls.moves.length).toBe(1);
  expect(api.calls.moves[0]).toEqual({ action: 'move', puzzle_id: 'S1', move: 'e2e4' });

  api.send({ type: 'move_accepted', puzzle_id: 'S1', move: 'e2e4', reply: 'e7e5', data: afterReply });
  await expect(page.getByText('Задача 1 из 10')).toBeVisible();
  await page.locator('.duel-board-wrap [data-square="g1"]').click();
  await page.locator('.duel-board-wrap [data-square="f3"]').click();
  await expect.poll(() => api.calls.moves.length).toBe(2);
  expect(api.calls.moves[1]).toEqual({ action: 'move', puzzle_id: 'S1', move: 'g1f3' });

  api.send({ type: 'answer_result', user_id: 41, puzzle_id: 'S1', correct: true, reason: 'solved', data: solvedState });
  await expect(page.getByText('Задача 2 из 10')).toBeVisible();
  await expect(page.locator('.duel-track.is-me .is-solved')).toHaveCount(1);
  await expect(page.getByLabel('Очки: 1')).toBeVisible();

  api.send({ type: 'game_over', result: finishedState.result, data: finishedState });
  const result = page.getByRole('status', { name: 'Итог дуэли' });
  await expect(result).toBeVisible();
  await expect(result.getByRole('heading', { name: 'Победа!' })).toBeVisible();
  await expect(result).toContainText('Серия из 10 задач завершена');
  await expect(result.getByRole('button', { name: 'Реванш' })).toBeVisible();
  await expect(result.getByRole('button', { name: 'Новая дуэль' })).toBeVisible();
  await expect(result.getByRole('button', { name: 'Выйти' })).toBeVisible();
  await expectNoHorizontalScroll(page);

  api.send({
    type: 'error', status: 409, code: 'match_over', message: 'Матч уже завершён', data: finishedState,
  });
  await expect(page.getByRole('alert')).toHaveCount(0);

  await result.getByRole('button', { name: 'Реванш' }).click();
  await expect.poll(() => api.calls.moves.length).toBe(3);
  expect(api.calls.moves[2]).toEqual({ action: 'rematch' });
  const offeredState = { ...finishedState, revision: 6, rematch_offered_by: 41 };
  api.send({ type: 'rematch_offered', by: 41, data: offeredState });
  await expect(page.getByRole('button', { name: 'Ждём ответа…' })).toBeVisible();
  await page.getByRole('button', { name: 'Отменить' }).click();
  await expect.poll(() => api.calls.moves.length).toBe(4);
  expect(api.calls.moves[3]).toEqual({ action: 'rematch_cancel' });
  api.send({ type: 'rematch_cancelled', by: 41, data: { ...offeredState, revision: 7, rematch_offered_by: null } });
  await expect(page.getByRole('button', { name: 'Реванш' })).toBeVisible();

  api.send({ type: 'rematch_offered', by: 52, data: { ...finishedState, revision: 8, rematch_offered_by: 52 } });
  await expect(page.getByRole('button', { name: 'Принять реванш' })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Отклонить' })).toBeVisible();
  api.send({
    type: 'rematch',
    game_id: 'R5K2M',
    by: 52,
    data: { ...finishedState, revision: 9, rematch_offered_by: null, rematch_id: 'R5K2M' },
  });
  await expect(page).toHaveURL(/\/play\?mode=human&duel=series#duel\/R5K2M$/);
  await expect(page.getByRole('heading', { name: 'Ожидаем соперника' })).toBeVisible();
  expect(api.calls.join).toContain('R5K2M');
  await page.getByRole('button', { name: /Выйти в лобби/ }).click();
  await expect(page).toHaveURL(/\/play\?mode=human&duel=series$/);
  await expect(page.getByRole('heading', { name: 'Формат дуэли' })).toBeVisible();
  expect(errors).toEqual([]);
});

test('rematch accepted while the party tab is open updates the duel tab link', async ({ page }) => {
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await setUpPage(page);
  const finishedState = seriesPlaying({
    phase: 'over',
    revision: 5,
    players: playersPair({
      hostScore: 2,
      guestScore: 1,
      hostResults: [true, true, ...EMPTY_RESULTS.slice(2)],
      guestResults: [true, false, ...EMPTY_RESULTS.slice(2)],
      hostIndex: 10,
      guestIndex: 10,
    }),
    series: { length: 10, duration_seconds: 600, remaining: 500, timer_running: false, puzzle_index: 10, finished: true },
    puzzle: null,
    result: { winner_role: 'host', winner_user_id: 41, reason: 'series_complete', score: { host: 2, guest: 1 }, by_user_id: null },
  });
  const api = createDuelMock(page, {
    state: finishedState,
    joinStates: {
      D7K2M: finishedState,
      R5K2M: waitingSnapshot({ code: 'R5K2M', youRole: 'guest', hostId: 52 }),
    },
  });

  await page.goto('/play?mode=human&duel=series#duel/D7K2M');
  const result = page.getByRole('status', { name: 'Итог дуэли' });
  await expect(result).toBeVisible();
  await result.getByRole('button', { name: 'Выйти' }).click();
  await expect(page).toHaveURL(/\/play\?mode=human$/);

  api.send({
    type: 'rematch',
    game_id: 'R5K2M',
    by: 52,
    data: { ...finishedState, revision: 6, rematch_id: 'R5K2M', rematch_offered_by: null },
  });
  await expect.poll(() => api.calls.join).toEqual(['D7K2M', 'R5K2M']);

  await page.getByRole('tab', { name: 'Дуэль задач' }).click();
  await expect(page).toHaveURL(/\/play\?mode=human&duel=series#duel\/R5K2M$/);
  await expect(page.getByRole('heading', { name: 'Ожидаем соперника' })).toBeVisible();
  expect(api.calls.join).toEqual(['D7K2M', 'R5K2M']);
  await expectNoHorizontalScroll(page);
  expect(errors).toEqual([]);
});

test('guest sees the login prompt and reconnect restores the duel socket', async ({ page }) => {
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await setUpPage(page, { signedIn: false });
  const state = seriesPlaying({ you_role: 'host' });
  const api = createDuelMock(page, {
    state,
    joinStates: { D7K2M: state },
    closeFirstWith: { code: 1011, reason: '' },
  });

  await page.goto('/play?mode=human&duel=series#duel/D7K2M');
  await expect(page.getByRole('heading', { name: /Дуэль задач/ })).toBeVisible();
  await expect(page.getByRole('tab', { name: 'Дуэль задач' })).toHaveAttribute('aria-selected', 'true');
  await expect(page.getByText(/Для дуэли/)).toBeVisible();
  await expect(page).toHaveURL(/\/play\?mode=human&duel=series#duel\/D7K2M$/);
  expect(api.calls.join).toEqual([]);
  await expectNoHorizontalScroll(page);

  await page.evaluate((profile) => {
    localStorage.setItem('gigachess_access', 'mock-access-token');
    localStorage.setItem('gigachess_user', JSON.stringify(profile));
    localStorage.setItem('gigachess_last_ui_activity', String(Date.now()));
  }, user);
  await page.reload();
  await expect(page.getByRole('alert')).toContainText('Не удалось удержать соединение');
  const alertInView = await page.evaluate(() => {
    const alert = document.querySelector('.duel-error')?.getBoundingClientRect();
    return Boolean(
      alert && alert.top >= 0 && alert.bottom <= window.innerHeight
      && alert.left >= 0 && alert.right <= window.innerWidth,
    );
  });
  expect(alertInView).toBe(true);
  await expect(page.getByRole('button', { name: 'Подключиться снова' })).toBeVisible();
  expect(api.calls.join).toEqual(['D7K2M']);

  await page.getByRole('button', { name: 'Подключиться снова' }).click();
  await expect.poll(() => api.calls.join.length).toBe(2);
  await expect.poll(() => api.calls.sockets.length).toBe(2);
  await expect(page.getByRole('alert')).toHaveCount(0);
  await expect(page.locator('.duel-board-wrap [data-square="e2"]')).toBeVisible();
  await expectNoHorizontalScroll(page);
  expect(errors).toEqual([]);
});
