import { test, expect } from '@playwright/test';

const user = { id: 41, login: 'test-player', nickname: 'Тестовый игрок', elo: 1200, role: 'learner', onboarding_completed: true };

function roomState() {
  return {
    game_id: 'ABCDE', fen: 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1',
    turn: 'white', is_check: false, white_time: 180, black_time: 180,
    game_over: false, result: null, reason: null, waiting_opponent: true, open_seat: 'black',
    white_player: { user_id: 41, display_name: user.nickname, elo: 1200, connected: true },
    black_player: { user_id: null, display_name: '', elo: null, connected: false },
    time_control: 180, increment: 2, host_id: 41, moves: [], last_move: null,
    clock_running: false, draw_offered_by: null, rematch_id: null,
  };
}

async function setUpSignedInPage(page, { active = false } = {}) {
  const state = roomState();
  if (active) {
    state.waiting_opponent = false;
    state.open_seat = null;
    state.black_player = { user_id: 52, display_name: 'Соперник', elo: 1180, connected: true };
  }
  await page.addInitScript((profile) => {
    localStorage.setItem('gigachess_access', 'mock-access-token');
    localStorage.setItem('gigachess_user', JSON.stringify(profile));
    localStorage.setItem('gigachess_last_ui_activity', String(Date.now()));
  }, user);
  await page.route('**/api/auth/me', (route) => route.fulfill({ json: { user } }));
  await page.route('**/api/auth/activity', (route) => route.fulfill({ json: { ok: true } }));
  await page.route('**/api/pvp/rooms', (route) => route.fulfill({
    json: { game_id: 'ABCDE', room_code: 'ABCDE', color: 'white', time_control: 180, increment: 2 },
  }));
  await page.route('**/api/pvp/rooms/ABCDE', (route) => route.fulfill({ json: state }));
  await page.routeWebSocket('**/ws/pvp/**', (socket) => {
    socket.send(JSON.stringify({ type: 'game_state', data: state }));
    socket.onMessage((raw) => {
      const event = JSON.parse(raw);
      if (event.action === 'draw_offer') {
        socket.send(JSON.stringify({ type: 'draw_offered', by: user.id, data: { ...state, draw_offered_by: user.id } }));
      }
    });
  });
}

test('legacy PvP route opens the human mode in the shared play screen', async ({ page }, testInfo) => {
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.route('**/api/**', (route) => route.fulfill({ status: 401, contentType: 'application/json', body: '{"detail":"Not authenticated"}' }));
  await page.goto('/pvp');
  await expect(page).toHaveURL(/\/play\?mode=human$/);
  await expect(page.getByRole('heading', { name: /Партия с другом/ })).toBeVisible();
  await expect(page.getByText('GIGACHESS · ИГРА ВДВОЁМ')).toHaveCount(0);
  await expect(page.getByRole('link', { name: 'Игра' })).toBeVisible();
  await expect(page.getByRole('button', { name: 'С человеком' })).toHaveAttribute('aria-pressed', 'true');
  await expect(page.getByRole('button', { name: 'Создать комнату' })).toBeVisible();
  await expect(page.locator('.pvp-board-host img[src="/pieces/white_king.svg"]')).toBeVisible();
  if (testInfo.project.name === 'desktop') {
    const fit = await page.evaluate(() => ({
      layoutBottom: document.querySelector('.pvp-layout').getBoundingClientRect().bottom,
      viewportHeight: window.innerHeight,
      documentHeight: document.documentElement.scrollHeight,
      boardTop: document.querySelector('.pvp-board-card').getBoundingClientRect().top,
      panelTop: document.querySelector('.pvp-panel').getBoundingClientRect().top,
      boardBottom: document.querySelector('.pvp-board-card').getBoundingClientRect().bottom,
      panelBottom: document.querySelector('.pvp-panel').getBoundingClientRect().bottom,
    }));
    expect(fit.layoutBottom).toBeLessThanOrEqual(fit.viewportHeight + 1);
    expect(fit.documentHeight).toBeLessThanOrEqual(fit.viewportHeight + 1);
    expect(Math.abs(fit.boardTop - fit.panelTop)).toBeLessThan(2);
    expect(Math.abs(fit.boardBottom - fit.panelBottom)).toBeLessThan(2);
  }
  const viewport = await page.evaluate(() => ({ width: document.documentElement.scrollWidth, client: document.documentElement.clientWidth }));
  expect(viewport.width).toBeLessThanOrEqual(viewport.client);
  if (viewport.client < 760) {
    const order = await page.evaluate(() => ({
      panel: document.querySelector('.pvp-panel').getBoundingClientRect().top,
      board: document.querySelector('.pvp-board-card').getBoundingClientRect().top,
    }));
    expect(order.panel).toBeLessThan(order.board);
  }
  expect(errors).toEqual([]);
  await page.screenshot({ path: testInfo.outputPath('pvp-lobby.png'), fullPage: true });
});

test('signed-in player can create a room and gets invite controls', async ({ page }, testInfo) => {
  await setUpSignedInPage(page);
  await page.goto('/pvp');
  await page.getByRole('button', { name: 'Создать комнату' }).click();
  await expect(page.getByLabel('Код комнаты ABCDE')).toBeVisible();
  await expect(page.locator('.pvp-code-cell')).toHaveCount(5);
  await expect(page.getByText('Передайте код другу. Партия начнётся, когда он займёт свободное место.')).toBeVisible();
  await expect(page.getByRole('button', { name: 'Скопировать ссылку' })).toBeVisible();
  await expect(page.getByRole('status').getByText('Ожидаем соперника')).toBeVisible();
  await expect(page.locator('.pvp-player-copy small').filter({ hasText: 'Свободное место' })).toBeVisible();
  await expect(page.getByText('1000 ELO')).toHaveCount(0);
  await expect(page.locator('.pvp-player-avatar').filter({ hasText: '♟' })).toHaveCount(2);
  await expect(page.locator('.pvp-player-avatar').filter({ hasText: '♔' })).toHaveCount(0);
  await expect(page.locator('.pvp-board-host')).toBeVisible();
  if (testInfo.project.name === 'desktop') {
    const geometry = await page.evaluate(() => {
      const heading = document.querySelector('.pvp-heading').getBoundingClientRect();
      const board = document.querySelector('.pvp-board-card').getBoundingClientRect();
      const panel = document.querySelector('.pvp-panel').getBoundingClientRect();
      const boardHost = document.querySelector('.pvp-board-host').getBoundingClientRect();
      return {
        headingTop: heading.top,
        layoutBottom: document.querySelector('.pvp-layout').getBoundingClientRect().bottom,
        viewportHeight: window.innerHeight,
        documentHeight: document.documentElement.scrollHeight,
        topDelta: Math.abs(board.top - panel.top),
        bottomDelta: Math.abs(board.bottom - panel.bottom),
        boardWithinCard: boardHost.bottom <= board.bottom,
      };
    });
    expect(geometry.headingTop).toBeGreaterThanOrEqual(0);
    expect(geometry.layoutBottom).toBeLessThanOrEqual(geometry.viewportHeight);
    expect(geometry.documentHeight).toBeLessThanOrEqual(geometry.viewportHeight + 1);
    expect(geometry.topDelta).toBeLessThan(2);
    expect(geometry.bottomDelta).toBeLessThan(2);
    expect(geometry.boardWithinCard).toBe(true);
  }
  await page.screenshot({ path: testInfo.outputPath('pvp-room.png'), fullPage: true });
});

test('active PvP game sends a draw offer and reflects the pending state', async ({ page }) => {
  await setUpSignedInPage(page, { active: true });
  await page.goto('/pvp#pvp/ABCDE');
  const offer = page.getByRole('button', { name: /Предложить ничью/ });
  await expect(offer).toBeVisible();
  await expect(offer).toBeEnabled();
  await offer.click();
  await expect(page.getByRole('button', { name: 'Ждём ответа на ничью' })).toBeVisible();
});

test('finished PvP game opens the shared archive and full-move review', async ({ page, context }) => {
  const moves = ['f2f3', 'e7e5', 'g2g4', 'd8h4'];
  const plies = moves.map((_, index) => ({
    ply: index + 1, move_no: Math.floor(index / 2) + 1, eval_cp: index % 2 ? -300 : 300,
    classification: 'good', best_move: null, mate: null, decided: false,
  }));
  const sideReport = { accuracy: 91, counts: { brilliant: 0, best: 0, excellent: 1, good: 1, inaccuracy: 0, mistake: 0, blunder: 0 }, plies };
  await page.addInitScript((profile) => {
    localStorage.setItem('gigachess_access', 'mock-access-token');
    localStorage.setItem('gigachess_user', JSON.stringify(profile));
    localStorage.setItem('gigachess_last_ui_activity', String(Date.now()));
  }, user);
  await context.route('**/api/auth/me', (route) => route.fulfill({ json: { user } }));
  await context.route('**/api/auth/activity', (route) => route.fulfill({ json: { ok: true } }));
  await context.route('**/api/game/local-history', (route) => route.fulfill({ json: [{
    id: 7001, played_at: '2026-12-03T12:00:00Z', result: '0-1', player_color: 'w',
    engine: 'pvp', opponent: 'Соперник', white: 'Тестовый игрок', black: 'Соперник', moves,
  }] }));
  await context.route('**/api/game/review', (route) => route.fulfill({ json: { white: sideReport, black: sideReport } }));

  await page.goto('/review');
  const pvpRow = page.locator('.review-game-row').filter({ hasText: 'PvP · Соперник' });
  await expect(pvpRow).toBeVisible();
  const popupPromise = context.waitForEvent('page');
  await pvpRow.click();
  const review = await popupPromise;
  await expect(review.getByText('РАЗБОР ПАРТИИ', { exact: true })).toBeVisible();
  await expect(review.getByRole('heading', { name: 'Поражение' })).toBeVisible();
  await expect(review.getByRole('heading', { name: 'Ходы партии' })).toBeVisible();
  await expect(review.getByText('Тестовый игрок — Соперник')).toBeVisible();
  await expect(review.getByText('f3')).toBeVisible();
});
