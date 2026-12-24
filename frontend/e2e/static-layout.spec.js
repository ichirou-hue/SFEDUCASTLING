import { test, expect } from '@playwright/test';

const user = {
  id: 41, login: 'test-player', nickname: 'Тестовый игрок', elo: 1200,
  role: 'learner', onboarding_completed: true,
};
const START_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
const EMPTY_RESULTS = Array(10).fill(null);

function viewports(testInfo) {
  return testInfo.project.name === 'desktop'
    ? [{ width: 1280, height: 720 }, { width: 1440, height: 900 }]
    : [{ width: 390, height: 844 }, { width: 412, height: 839 }, { width: 360, height: 640 }, { width: 320, height: 568 }];
}

function playersPair(overrides = {}) {
  return {
    host: {
      user_id: 41, display_name: 'Тестовый игрок', elo: 1200, connected: true,
      score: overrides.hostScore || 0, index: overrides.hostIndex || 0, finished: false,
      results: overrides.hostResults || [...EMPTY_RESULTS],
    },
    guest: {
      user_id: 52, display_name: 'Соперник', elo: 1200, connected: true,
      score: overrides.guestScore || 0, index: overrides.guestIndex || 0, finished: false,
      results: overrides.guestResults || [...EMPTY_RESULTS],
    },
  };
}

function duelWaiting({ code = 'D7K2M', format = 'series' } = {}) {
  const players = format === 'series'
    ? {
      host: { user_id: 41, display_name: 'Тестовый игрок', elo: 1200, connected: true, score: 0, index: 0, finished: false, results: [...EMPTY_RESULTS] },
      guest: { user_id: null, display_name: '', elo: null, connected: false, score: 0, index: 0, finished: false, results: [...EMPTY_RESULTS] },
    }
    : {
      host: { user_id: 41, display_name: 'Тестовый игрок', elo: 1200, connected: true, score: 0 },
      guest: { user_id: null, display_name: '', elo: null, connected: false, score: 0 },
    };
  return {
    game_id: code, format, phase: 'waiting', revision: 0, host_id: 41, you_role: 'host',
    open_seat: 'guest', waiting_opponent: true, players,
    series: format === 'series' ? { length: 10, duration_seconds: 600, remaining: 600, timer_running: false, puzzle_index: 0, finished: false } : null,
    round: null, puzzle: null, result: null, rematch_offered_by: null, rematch_id: null,
  };
}

function duelSeries(overrides = {}) {
  return {
    ...duelWaiting(),
    phase: 'playing', revision: 1, waiting_opponent: false, open_seat: null,
    players: playersPair(),
    series: { length: 10, duration_seconds: 600, remaining: 595, timer_running: true, puzzle_index: 0, finished: false },
    puzzle: { id: 'S1', fen: START_FEN, rating: 800, themes: ['mateIn1'] },
    ...overrides,
  };
}

function duelPenalty(overrides = {}) {
  return {
    game_id: 'Q7K2M', format: 'penalty', phase: 'playing', revision: 1, host_id: 41, you_role: 'host',
    open_seat: null, waiting_opponent: false,
    players: {
      host: { user_id: 41, display_name: 'Тестовый игрок', elo: 1200, connected: true, score: 0 },
      guest: { user_id: 52, display_name: 'Соперник', elo: 1200, connected: true, score: 0 },
    },
    series: null,
    round: {
      number: 2, regular_rounds: 5, sudden_death: false, first_mover: 'guest', active_role: 'host',
      outcomes: { host: null, guest: false }, attempt_remaining: 58, attempt_running: true,
      history: [{ round: 1, sudden_death: false, host: true, guest: false }],
    },
    puzzle: { id: 'P1', fen: START_FEN, rating: 1500, themes: ['mateIn1'] },
    result: null, rematch_offered_by: null, rematch_id: null,
    ...overrides,
  };
}

async function setUp(page) {
  await page.addInitScript((profile) => {
    localStorage.setItem('gigachess_access', 'mock-access-token');
    localStorage.setItem('gigachess_user', JSON.stringify(profile));
    localStorage.setItem('gigachess_last_ui_activity', String(Date.now()));
  }, user);
  await page.route('**/api/**', (route) => route.fulfill({ json: {} }));
  await page.route('**/api/auth/me', (route) => route.fulfill({ json: { user } }));
  await page.route('**/api/auth/activity', (route) => route.fulfill({ json: { ok: true } }));
  await page.route('**/api/eval', (route) => route.fulfill({ json: {} }));
  await page.route('**/api/game/maia-achievements', (route) => route.fulfill({ json: {} }));
}

function pvpRoomState(active = false) {
  const moves = ['e4', 'e5', 'Nf3', 'Nc6', 'Bb5', 'a6', 'Ba4', 'Nf6', 'O-O', 'Be7', 'Re1', 'b5', 'Bb3', 'd6', 'c3', 'O-O', 'h3', 'Nb8', 'd4', 'Nbd7'];
  return {
    game_id: 'ABCDE', fen: START_FEN, turn: 'white', is_check: false, white_time: 180, black_time: 180,
    game_over: false, result: null, reason: null, waiting_opponent: !active, open_seat: active ? null : 'black',
    white_player: { user_id: 41, display_name: user.nickname, elo: 1200, connected: true },
    black_player: active
      ? { user_id: 52, display_name: 'Соперник', elo: 1180, connected: true }
      : { user_id: null, display_name: '', elo: null, connected: false },
    time_control: 180, increment: 2, host_id: 41, moves: active ? moves : [], last_move: active ? 'd6' : null,
    clock_running: active, draw_offered_by: null, rematch_id: null, revision: active ? 2 : 1,
  };
}

function mockPvp(page, { active = false, rooms } = {}) {
  const state = pvpRoomState(active);
  const lobbyRooms = rooms || [];
  page.route(/\/api\/pvp\/rooms$/, (route) => route.fulfill({
    json: { game_id: 'ABCDE', room_code: 'ABCDE', color: 'white', time_control: 180, increment: 2 },
  }));
  page.route('**/api/pvp/rooms/ABCDE', (route) => route.fulfill({ json: state }));
  page.route('**/api/pvp/lobby', (route) => route.fulfill({ json: { rooms: lobbyRooms } }));
  page.routeWebSocket(/\/ws\/pvp\/[A-Z0-9]{5}$/, (socket) => {
    socket.send(JSON.stringify({ type: 'game_state', data: state }));
  });
  return state;
}

function mockDuel(page, { state, joinStates = {}, rooms = [] } = {}) {
  const api = { state, sockets: [] };
  page.route(/\/api\/pvp\/puzzle-duels\/lobby\?format=/, (route) => route.fulfill({ json: { rooms } }));
  page.route(/\/api\/pvp\/puzzle-duels\/rooms$/, (route) => {
    const body = route.request().postDataJSON();
    return route.fulfill({
      json: { game_id: api.state.game_id, room_code: api.state.game_id, format: body.format, host_id: 41 },
    });
  });
  page.route(/\/api\/pvp\/puzzle-duels\/quick$/, (route) => {
    const body = route.request().postDataJSON();
    return route.fulfill({ json: { game_id: api.state.game_id, room_code: api.state.game_id, format: body.format, joined: false } });
  });
  page.route(/\/api\/pvp\/puzzle-duels\/rooms\/[A-Z0-9]+\/join$/, (route) => {
    const code = route.request().url().match(/rooms\/([A-Z0-9]+)\/join/)[1];
    return route.fulfill({ json: joinStates[code] || api.state });
  });
  page.route(/\/api\/pvp\/puzzle-duels\/rooms\/[A-Z0-9]+$/, (route) => {
    if (route.request().method() === 'DELETE') return route.fulfill({ status: 204, body: '' });
    return route.fulfill({ json: api.state });
  });
  page.routeWebSocket('**/ws/pvp/puzzle-duels/**', (socket) => {
    api.sockets.push(socket);
    if (api.state) socket.send(JSON.stringify({ type: 'state', data: api.state }));
  });
  return api;
}

async function auditStatic(page) {
  return page.evaluate(() => {
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const doc = document.scrollingElement || document.documentElement;
    const pageEl = document.querySelector('.pvp-page');
    const containerSelector = [
      '.pvp-page', '.pvp-topline', '.pvp-body', '.pvp-board-card', '.pvp-panel', '.pvp-lobby',
      '.duel-stage', '.duel-lobby', '.duel-lobby-card', '.duel-lobby-panel', '.duel-waiting',
      '.duel-game', '.duel-result', '.duel-invite',
    ].join(',');
    const containers = [...document.querySelectorAll(containerSelector)]
      .filter((el) => el.offsetParent !== null || el === pageEl || el.classList.contains('pvp-page'))
      .map((el) => ({
        cls: typeof el.className === 'string' ? el.className : el.tagName,
        ch: el.clientHeight,
        sh: el.scrollHeight,
        cw: el.clientWidth,
        sw: el.scrollWidth,
      }));
    const clipped = containers.filter((item) => item.sh > item.ch + 1 || item.sw > item.cw + 1);
    const scrollables = [...document.querySelectorAll('.pvp-page *')]
      .filter((el) => {
        const style = getComputedStyle(el);
        return ['auto', 'scroll'].includes(style.overflowY) && el.scrollHeight > el.clientHeight + 1;
      })
      .map((el) => ({ cls: el.className, sh: el.scrollHeight, ch: el.clientHeight }));
    const controls = [...document.querySelectorAll('.pvp-page button, .pvp-page input')]
      .filter((el) => el.offsetParent !== null && !el.closest('[role="dialog"]') && !el.closest('[inert]'));
    const outside = controls
      .filter((el) => {
        const rect = el.getBoundingClientRect();
        return rect.width > 0 && rect.height > 0
          && (rect.top < -1 || rect.bottom > vh + 1 || rect.left < -1 || rect.right > vw + 1);
      })
      .map((el) => {
        const rect = el.getBoundingClientRect();
        return {
          text: (el.getAttribute('aria-label') || el.textContent || el.id || '').trim().slice(0, 40),
          cls: el.className,
          top: Math.round(rect.top),
          bottom: Math.round(rect.bottom),
          left: Math.round(rect.left),
          right: Math.round(rect.right),
        };
      });
    const boardHosts = [...document.querySelectorAll('.pvp-board-host, .duel-board-host')]
      .filter((el) => el.offsetParent !== null);
    const boards = boardHosts.map((host) => {
      const hostRect = host.getBoundingClientRect();
      const child = host.querySelector('[data-boardid]')
        || host.querySelector('.duel-board-wrap')
        || [...host.children].find((el) => el.getBoundingClientRect().width > 0);
      const childRect = child?.getBoundingClientRect();
      return {
        hostW: Math.round(hostRect.width),
        hostH: Math.round(hostRect.height),
        childW: childRect ? Math.round(childRect.width) : 0,
        childH: childRect ? Math.round(childRect.height) : 0,
        fits: childRect
          ? childRect.top >= hostRect.top - 1 && childRect.bottom <= hostRect.bottom + 1
            && childRect.left >= hostRect.left - 1 && childRect.right <= hostRect.right + 1
            && childRect.width > 20 && childRect.height > 20
          : null,
      };
    });
    return {
      vw,
      vh,
      boards,
      docOverflow: doc.scrollHeight - vh,
      docWidthOverflow: doc.scrollWidth - vw,
      bodyOverflow: document.body.scrollHeight - vh,
      pageOverflow: pageEl ? pageEl.scrollHeight - pageEl.clientHeight : -1,
      pageWidthOverflow: pageEl ? pageEl.scrollWidth - pageEl.clientWidth : -1,
      clipped,
      scrollables,
      outside,
    };
  });
}

async function expectStatic(page, label) {
  let result = null;
  let failures = [];
  for (let attempt = 0; attempt < 25; attempt += 1) {
    await page.waitForTimeout(100);
    result = await auditStatic(page);
    failures = [];
    if (result.docOverflow > 1) failures.push(`docOverflow=${result.docOverflow}`);
    if (result.docWidthOverflow > 1) failures.push(`docWidthOverflow=${result.docWidthOverflow}`);
    if (result.bodyOverflow > 1) failures.push(`bodyOverflow=${result.bodyOverflow}`);
    if (result.pageOverflow > 1) failures.push(`pageOverflow=${result.pageOverflow}`);
    if (result.pageWidthOverflow > 1) failures.push(`pageWidthOverflow=${result.pageWidthOverflow}`);
    if (result.clipped.length) failures.push(`clipped=${JSON.stringify(result.clipped)}`);
    if (result.scrollables.length) failures.push(`scrollables=${JSON.stringify(result.scrollables)}`);
    if (result.outside.length) failures.push(`outside=${JSON.stringify(result.outside)}`);
    if (result.boards.some((board) => board.fits === false)) {
      failures.push(`board=${JSON.stringify(result.boards)}`);
    }
    if (!failures.length) return;
  }
  expect(failures, `${label}: ${JSON.stringify(result)}`).toEqual([]);
}

test('party lobby and open rooms fit without any scroll', async ({ page }, testInfo) => {
  await setUp(page);
  const rooms = Array.from({ length: 5 }, (_, index) => ({
    game_id: `ABC${index}E`, host_name: `Игрок ${index + 1}`, host_elo: 1200 + index * 50,
    time_control: 180, increment: 2, waiting_seconds: 30 + index * 20,
  }));
  mockPvp(page, { rooms });

  for (const viewport of viewports(testInfo)) {
    await page.setViewportSize(viewport);
    await page.goto('/play?mode=human');
    await expect(page.getByRole('heading', { name: /Партия с другом/ })).toBeVisible();
    const tabs = await page.locator('.pvp-mode-tab').evaluateAll((els) => els.map((el) => {
      const rect = el.getBoundingClientRect();
      return { text: el.textContent.trim(), height: rect.height };
    }));
    expect(tabs.map((tab) => tab.text)).toEqual(['Партия', 'Дуэль задач']);
    for (const tab of tabs) expect(tab.height).toBeGreaterThanOrEqual(40);
    await expectStatic(page, `pvp lobby ${viewport.width}x${viewport.height}`);

    await page.locator('.pvp-lobby-views').getByRole('tab', { name: 'Комнаты' }).click();
    await expect(page.getByRole('button', { name: 'Присоединиться' }).first()).toBeVisible();
    await expectStatic(page, `pvp rooms ${viewport.width}x${viewport.height}`);
  }
});

test('party waiting and active rooms fit without any scroll', async ({ page }, testInfo) => {
  await setUp(page);
  const state = mockPvp(page, { active: false });

  const sizes = viewports(testInfo);
  if (testInfo.project.name === 'desktop') sizes.push({ width: 1920, height: 1080 });
  for (const viewport of sizes) {
    await page.setViewportSize(viewport);
    await page.goto('/play?mode=human');
    await page.getByRole('button', { name: 'Создать комнату' }).click();
    await expect(page).toHaveURL(/\/play\?mode=human#pvp\/ABCDE$/);
    await expect(page.getByLabel('Код комнаты ABCDE')).toBeVisible();
    await expectStatic(page, `pvp waiting ${viewport.width}x${viewport.height}`);

    if (viewport.height > 700) {
      const qr = await page.locator('.pvp-invite svg').boundingBox();
      expect(qr.width).toBeGreaterThanOrEqual(viewport.width >= 761 ? (viewport.width >= 1920 ? 300 : 180) : 112);
      expect(Math.abs(qr.width - qr.height)).toBeLessThan(1);
    }

    Object.assign(state, pvpRoomState(true));
    await page.goto('about:blank');
    await page.goto('/play?mode=human#pvp/ABCDE');
    await expect(page.locator('.pvp-room-status')).toContainText('Ваш ход');
    await expectStatic(page, `pvp active room ${viewport.width}x${viewport.height}`);

    Object.assign(state, pvpRoomState(false));
    await page.goto('about:blank');
  }
});

test('duel lobby and waiting fit without any scroll', async ({ page }, testInfo) => {
  await setUp(page);
  const waiting = duelWaiting();
  const api = mockDuel(page, {
    state: waiting,
    joinStates: { D7K2M: waiting },
    rooms: [
      { game_id: 'ABC1E', format: 'series', host_name: 'Мария', host_elo: 1520, waiting_seconds: 125 },
      { game_id: 'ABC2E', format: 'series', host_name: 'Пётр', host_elo: 1420, waiting_seconds: 65 },
      { game_id: 'ABC3E', format: 'series', host_name: 'Ольга', host_elo: 1620, waiting_seconds: 5 },
      { game_id: 'ABC4E', format: 'series', host_name: 'Иван', host_elo: 1320, waiting_seconds: 95 },
      { game_id: 'ABC5E', format: 'series', host_name: 'Анна', host_elo: 1720, waiting_seconds: 15 },
    ],
  });

  for (const viewport of viewports(testInfo)) {
    await page.setViewportSize(viewport);
    await page.goto('/play?mode=human&duel=series');
    await expect(page.getByRole('heading', { name: 'Формат дуэли' })).toBeVisible();
    await expectStatic(page, `duel lobby ${viewport.width}x${viewport.height}`);

    await page.locator('.duel-lobby-views').getByRole('tab', { name: /Комнаты/ }).click();
    await expect(page.getByRole('heading', { name: 'Открытые дуэли' })).toBeVisible();
    await expectStatic(page, `duel rooms ${viewport.width}x${viewport.height}`);

    await page.locator('.duel-lobby-views').getByRole('tab', { name: 'Играть' }).click();
    await page.getByRole('button', { name: 'Создать комнату' }).click();
    await expect(page.getByLabel('Код комнаты D7K2M')).toBeVisible();
    await expectStatic(page, `duel waiting ${viewport.width}x${viewport.height}`);
    api.state = waiting;
  }
});

test('pvp finished room and result overlay fit without scrolling', async ({ page }, testInfo) => {
  await setUp(page);
  const state = mockPvp(page, { active: true });
  Object.assign(state, {
    game_over: true, result: '1-0', reason: 'resignation', clock_running: false,
  });

  for (const viewport of viewports(testInfo)) {
    await page.setViewportSize(viewport);
    await page.goto('about:blank');
    await page.goto('/play?mode=human#pvp/ABCDE');
    await expect(page.getByRole('status', { name: 'Итог партии' })).toBeVisible();
    await expect(page.getByRole('heading', { name: 'Победа!' })).toBeVisible();
    await expectStatic(page, `pvp finished room ${viewport.width}x${viewport.height}`);
  }
});

test('duel game and result fit without any scroll', async ({ page }, testInfo) => {
  await setUp(page);
  const series = duelSeries();
  const penalty = duelPenalty();
  const api = mockDuel(page, { state: series, joinStates: { D7K2M: series, Q7K2M: penalty } });

  for (const viewport of viewports(testInfo)) {
    await page.setViewportSize(viewport);
    api.state = series;
    await page.goto('/play?mode=human&duel=series#duel/D7K2M');
    await expect(page.getByText('Задача 1 из 10')).toBeVisible();
    await expectStatic(page, `duel game A ${viewport.width}x${viewport.height}`);

    api.state = penalty;
    await page.goto('/play?mode=human&duel=penalty#duel/Q7K2M');
    await expect(page.getByText('Ваш ход', { exact: true })).toBeVisible();
    await expectStatic(page, `duel game B ${viewport.width}x${viewport.height}`);

    const overSeries = duelSeries({
      phase: 'over', puzzle: null, revision: 4,
      players: playersPair({ hostScore: 10, guestScore: 8, hostResults: Array(10).fill(true), guestResults: [true, true, true, true, true, true, true, true, false, false] }),
      series: { length: 10, duration_seconds: 600, remaining: 500, timer_running: false, puzzle_index: 10, finished: true },
      result: { winner_role: 'host', winner_user_id: 41, reason: 'series_complete', score: { host: 10, guest: 8 }, by_user_id: null },
    });
    api.state = overSeries;
    await page.goto('/play?mode=human&duel=series#duel/D7K2M');
    await expect(page.getByRole('status', { name: 'Итог дуэли' })).toBeVisible();
    await expectStatic(page, `duel result A ${viewport.width}x${viewport.height}`);

    const overPenalty = duelPenalty({
      phase: 'over', puzzle: null, revision: 8,
      players: {
        host: { user_id: 41, display_name: 'Тестовый игрок', elo: 1200, connected: true, score: 4 },
        guest: { user_id: 52, display_name: 'Соперник', elo: 1200, connected: true, score: 3 },
      },
      round: {
        number: 7, regular_rounds: 5, sudden_death: true, first_mover: 'host', active_role: null,
        outcomes: { host: true, guest: false }, attempt_remaining: 0, attempt_running: false,
        history: [
          { round: 1, sudden_death: false, host: true, guest: false },
          { round: 2, sudden_death: false, host: false, guest: true },
          { round: 3, sudden_death: false, host: true, guest: true },
          { round: 4, sudden_death: false, host: false, guest: false },
          { round: 5, sudden_death: false, host: true, guest: true },
          { round: 6, sudden_death: true, host: true, guest: false },
          { round: 7, sudden_death: true, host: true, guest: false },
        ],
      },
      result: { winner_role: 'host', winner_user_id: 41, reason: 'sudden_death', score: { host: 4, guest: 3 }, by_user_id: null },
    });
    api.state = overPenalty;
    await page.goto('/play?mode=human&duel=penalty#duel/Q7K2M');
    await expect(page.getByRole('status', { name: 'Итог дуэли' })).toBeVisible();
    await expectStatic(page, `duel result B ${viewport.width}x${viewport.height}`);
  }
});
