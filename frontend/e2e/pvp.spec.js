import { test, expect } from '@playwright/test';
import { readFile } from 'node:fs/promises';
import { Chess } from 'chess.js';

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

async function setUpSignedInPage(page, { active = false, onSocket } = {}) {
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
  await page.route('**/api/eval', route => route.fulfill({ json: {} }));
  await page.route('**/api/game/maia-achievements', route => route.fulfill({ json: {} }));
  await page.route('**/api/auth/me', (route) => route.fulfill({ json: { user } }));
  await page.route('**/api/auth/activity', (route) => route.fulfill({ json: { ok: true } }));
  await page.route('**/api/pvp/rooms', (route) => route.fulfill({
    json: { game_id: 'ABCDE', room_code: 'ABCDE', color: 'white', time_control: 180, increment: 2 },
  }));
  await page.route('**/api/pvp/rooms/ABCDE', (route) => route.fulfill({ json: state }));
  // Лобби открытых комнат опрашивается на экране без комнаты.
  await page.route('**/api/pvp/lobby', (route) => route.fulfill({ json: { rooms: [] } }));
  await page.routeWebSocket('**/ws/pvp/**', (socket) => {
    if (onSocket) return onSocket(socket, state);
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

  await expect(page.getByText('GIGACHESS · ИГРА ВДВОЁМ')).toHaveCount(0);
  await expect(page.getByRole('link', { name: 'Игра' })).toBeVisible();
  await expect(page.getByRole('button', { name: 'PvP' })).toHaveAttribute('aria-pressed', 'true');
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
    expect(fit.panelBottom).toBeLessThanOrEqual(fit.boardBottom + 2);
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
  await page.getByRole('button', { name: 'Создать комнату' }).waitFor();
  await page.screenshot({path:testInfo.outputPath('setup.png'), fullPage:true, scale:'css'});
  await page.getByRole('button', { name: 'Создать комнату' }).click();
  await expect(page.getByLabel('Код комнаты ABCDE')).toBeVisible();
  await expect(page.locator('.pvp-code-cell')).toHaveCount(5);
  await expect(page.locator('.pvp-invite svg')).toBeVisible();
  await expect(page.getByRole('button', { name: 'Скопировать ссылку' })).toBeVisible();
  await expect(page.getByRole('status').getByText('Ожидаем соперника')).toBeVisible();
  if (testInfo.project.name === 'desktop') {
    await expect(page.locator('.pvp-player-copy small').filter({ hasText: 'Свободное место' })).toBeVisible();
    await expect(page.locator('.pvp-player-avatar').filter({ hasText: '♟' })).toHaveCount(2);
    await expect(page.locator('.pvp-player-avatar').filter({ hasText: '♔' })).toHaveCount(0);
    await expect(page.locator('.pvp-board-host')).toBeVisible();
  } else {
    await expect(page.locator('.pvp-board-card')).toBeHidden();
  }
  await expect(page.getByText('1000 ELO')).toHaveCount(0);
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
  await page.screenshot({ path: testInfo.outputPath('pvp-room.png'), fullPage: true, scale: 'css' });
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
  const archived = {
    id: 7001, played_at: '2026-12-03T12:00:00Z', result: '0-1', player_color: 'w',
    engine: 'pvp', opponent: 'Соперник', white: 'Тестовый игрок', black: 'Соперник', moves,
  };
  await context.route('**/api/game/local-history?*', route => route.fulfill({ json:{items:[archived],next_cursor:null} }));
  await context.route('**/api/game/7001', route => route.fulfill({json:{...archived,moves:moves.map(uci=>({uci}))}}));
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

test('draw stays in the room and a confirmed rematch switches exactly once', async ({ page }, testInfo) => {
  const connections = [];
  const loads = [];
  page.on('request', request => {
    if (request.url().includes('/api/pvp/rooms/')) loads.push(request.url().slice(-5));
  });
  let next;
  await setUpSignedInPage(page, { active: true, onSocket(socket, state) {
    const code = socket.url().slice(-5);
    connections.push(code);
    const emit = (type, data, extra = {}) => socket.send(JSON.stringify({ type, data, ...extra }));
    if (code === 'FGHJK') return emit('game_state', next);
    const finished = { ...state, moves: ['Nf3', 'Nf6'], game_over: true, result: '1/2-1/2', reason: 'draw_agreement' };
    next = { ...state, game_id: 'FGHJK', white_player: state.black_player, black_player: state.white_player };
    emit('game_state', { ...state, draw_offered_by: 52, moves: Array(12).fill(['Nf3','Nf6','Ng1','Ng8']).flat().concat(['Nf3','Nf6']) });
    socket.onMessage(raw => {
      const { action } = JSON.parse(raw);
      if (action === 'draw_accept') emit('game_over', finished);
      if (action === 'rematch') emit('rematch', { ...finished, rematch_id: 'FGHJK' }, { game_id: 'FGHJK' });
    });
  } });
  await page.route('**/api/pvp/rooms/FGHJK', route => route.fulfill({ json: next }));
  await page.goto('/play?mode=human#pvp/ABCDE');
  await expect(page.locator('.pvp-panel[data-connected=true]')).toBeVisible();
  if (testInfo.project.name === 'mobile') {
    await page.getByRole('button', { name: /^Ходы/ }).click();
    const history = page.getByRole('dialog', { name: 'Ходы партии' });
    await expect(history).toBeVisible();
    const visibleRows = await history.locator('li').count();
    expect(visibleRows).toBeGreaterThan(0);
    expect(visibleRows).toBeLessThanOrEqual(4);
    await expect(history.locator('.pvp-moves-pager')).toBeVisible();
    await history.getByRole('button', { name: 'Закрыть' }).click();
  } else {
    const visibleRows = await page.locator('.pvp-moves li').count();
    expect(visibleRows).toBeGreaterThan(0);
    expect(visibleRows).toBeLessThanOrEqual(4);
    await expect(page.locator('.pvp-moves-pager')).toBeVisible();
  }
  await expect(page.getByRole('button', { name: /Предложить ничью/ })).toHaveCount(0);
  await page.screenshot({ path: testInfo.outputPath('draw.png'), fullPage: true });
  await page.getByRole('button', { name: 'Принять', exact: true }).click();
  await expect(page.getByText('Ничья по соглашению')).toBeVisible();
  await expect(page.getByRole('status', { name: 'Итог партии' })).toContainText('Вы договорились о ничьей');
  await page.getByRole('button', { name: 'Посмотреть доску' }).click();
  await expect(page).toHaveURL(/ABCDE$/);
  const downloaded = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Скачать PGN' }).click();
  const file = await downloaded;
  expect(file.suggestedFilename()).toBe('pvp-ABCDE.pgn');
  const replay = new Chess();
  replay.loadPgn(await readFile(await file.path(), 'utf8'));
  expect(replay.history()).toEqual(['Nf3', 'Nf6']);
  expect(replay.header().Result).toBe('1/2-1/2');
  await page.getByRole('button', { name: /Реванш/ }).click();
  await expect(page).toHaveURL(/FGHJK$/);
  await expect(page.locator('.pvp-meta')).toContainText('FGHJK');
  if (testInfo.project.name === 'mobile') {
    await page.getByRole('button', { name: 'Режимы' }).click();
  }
  await page.getByRole('button', { name: 'С роботом', pressed: false }).click();
  await expect(page).toHaveURL(/\/play#pvp\/FGHJK$/);
  await expect(page.locator('.pvp-page')).toBeHidden();
  await page.getByRole('button', { name: 'PvP', pressed: false }).click();
  await expect(page).toHaveURL(/\/play\?mode=human#pvp\/FGHJK$/);
  await expect(page.locator('.pvp-meta')).toContainText('FGHJK');
  await expect(page.locator('.pvp-error')).toHaveCount(0);
  expect(connections).toEqual(['ABCDE', 'FGHJK']);
  expect(loads).toEqual(connections);
});

test('disconnect, manual retry and lobby exit leave no stale connection', async ({ page }) => {
  let count = 0;
  await setUpSignedInPage(page, { active: true, onSocket(socket, state) {
    socket.send(JSON.stringify({ type: 'game_state', data: state }));
    if (++count === 1) void socket.close({ code: 1011 });
  } });
  await page.goto('/play?mode=human#pvp/ABCDE');
  await page.getByRole('button', { name: 'Подключиться снова' }).click();
  await expect(page.locator('.pvp-panel[data-connected=true]')).toBeVisible();
  await expect(page.getByText('Связь с сервером установлена')).toHaveCount(0);
  await expect(page.locator('.pvp-error')).toHaveCount(0);
  await page.getByRole('button', { name: /Вернуться в лобби/ }).click();
  await expect(page.getByRole('button', { name: 'Создать комнату' })).toBeVisible();
  await expect(page).toHaveURL(/mode=human$/);
  expect(count).toBe(2);
});

test('side, time and invitation controls update without opening another screen', async ({ page }) => {
  await setUpSignedInPage(page);
  await page.goto('/play?mode=human');
  await page.locator('.pvp-sides label').filter({ hasText: 'Чёрные' }).click();
  await expect(page.getByRole('radio', { name: 'Чёрные' })).toBeChecked();
  const top = await page.locator('.pvp-board-host [data-square="h1"]').boundingBox();
  const bottom = await page.locator('.pvp-board-host [data-square="a8"]').boundingBox();
  expect(top.y).toBeLessThan(bottom.y);
  await page.locator('.pvp-speeds label').filter({ hasText: 'Рапид' }).click();
  await page.locator('.pvp-presets label').filter({hasText: '15+10'}).click();
  await expect(page.getByText('15 мин каждому, +10 сек за ход')).toBeVisible();
  await page.locator('#pvp-code').fill('https://gigachess.ru/play?mode=human#pvp/abcde');
  await expect(page.locator('#pvp-code')).toHaveValue('ABCDE');
  await page.getByRole('button', { name: 'Войти в комнату' }).click();
  await expect(page).toHaveURL(/ABCDE$/);
});

test('legal targets, click capture, history, agreed takeback and victory', async ({ page }, testInfo) => {
  const chess = new Chess();
  chess.move('e4');
  chess.move('d5');
  const sent = [];
  let sendState;
  await setUpSignedInPage(page, {active:true, onSocket(socket, state) {
    let revision = 2;
    sendState = (type, extra = {}) => socket.send(JSON.stringify({type, data:{
      ...state, revision, fen:chess.fen(), moves:chess.history(), turn:chess.turn()==='w'?'white':'black', ...extra,
    }}));
    sendState('game_state');
    socket.onMessage(raw => {
      const msg = JSON.parse(raw);
      sent.push(msg);
      if (msg.action === 'move') {
        chess.move(msg.move);
        revision++;
        sendState('move_made');
      } else if (msg.action === 'takeback_offer') {
        revision++;
        sendState('takeback_offer', {takeback_by:user.id});
      }
    });
  }});
  await page.goto('/play?mode=human#pvp/ABCDE');
  const button = name => page.getByRole('button', {name});
  const square = sq => page.locator('.pvp-board-host [data-square="' + sq + '"]');
  const mobile = testInfo.project.name === 'mobile';
  const openHistory = async () => {
    await page.getByRole('button', { name: /^Ходы/ }).click();
    await expect(page.getByRole('dialog', { name: 'Ходы партии' })).toBeVisible();
  };
  const historyButton = async (name) => {
    if (mobile) {
      await openHistory();
      await page.getByRole('dialog', { name: 'Ходы партии' }).getByRole('button', { name }).click();
    } else {
      await button(name).click();
    }
  };
  await expect(page.locator('.pvp-panel[data-connected=true]')).toBeVisible();
  await square('e4').click();
  await expect(square('e5').locator(':scope > div')).toHaveCSS('background-image', /radial-gradient/);
  await expect(square('d5').locator(':scope > div')).toHaveCSS('background-image', /radial-gradient/);
  await square('d5').click();
  await expect(page.locator('.pvp-material b')).toHaveText('+1');
  await historyButton('Предыдущий ход');
  await expect(page.locator('.pvp-material b')).toHaveCount(0);
  await historyButton('Начальная позиция');
  await square('e2').click();
  await square('e4').click();
  await historyButton('Следующий ход');
  if (mobile) {
    await openHistory();
    await page.getByRole('dialog', { name: 'Ходы партии' }).locator('.pvp-moves button').filter({hasText:'exd5'}).click();
  } else {
    await page.locator('.pvp-moves button').filter({hasText:'exd5'}).click();
  }
  await button(/Попросить отмену/).click();
  await expect(button('Отозвать')).toBeVisible();
  expect(sent).toEqual([{ action:'move', move:'e4d5' }, {action:'takeback_offer', revision:3}]);
  chess.undo();
  sendState('takeback_accept', {revision:5});
  await expect(page.locator('.pvp-material b')).toHaveCount(0);
  await expect(page.getByText('Ход отменён')).toBeVisible();
  sendState('game_over', {result:'1-0',reason:'resignation',game_over:true});
  await expect(page.getByRole('heading', { name:'Победа!' })).toBeVisible();
  await expect(button(/Попросить отмену/)).toHaveCount(0);
  await page.screenshot({path:testInfo.outputPath('winner.png'),scale:'css'});
  await button('Посмотреть доску').click();
  await historyButton('Предыдущий ход');
  await expect(page.locator('.pvp-live')).toBeVisible();
});

test('a check and its reply keep the board and king in place', async ({ page }, testInfo) => {
  const mobile = testInfo.project.name === 'mobile';
  if (mobile) await page.setViewportSize({ width: 390, height: 600 });
  const game = new Chess();
  for (const move of ['d4', 'c6', 'e4']) game.move(move);
  let publish;
  await setUpSignedInPage(page, { active: true, onSocket(socket, state) {
    publish = (type) => socket.send(JSON.stringify({ type, data: {
      ...state, revision: game.history().length, fen: game.fen(), moves: game.history(),
      is_check: game.isCheck(), turn: game.turn() === 'w' ? 'white' : 'black',
    } }));
    publish('game_state');
  } });
  await page.goto('/play?mode=human#pvp/ABCDE');
  const status = page.locator('.pvp-room-status');
  await expect(status).toContainText('Ход соперника');
  await page.evaluate(() => document.fonts.ready);
  await page.waitForTimeout(300);
  await page.evaluate(() => {
    window.framesSeen = [];
    function measure() {
      const board = document.querySelector('.pvp-board-frame').getBoundingClientRect();
      const king = document.querySelector('.pvp-board-host [data-square="e1"] img')?.getBoundingClientRect();
      window.framesSeen.push([board.x, board.y, board.width, king?.x, king?.y]);
      window.sampleId = requestAnimationFrame(measure);
    }
    measure();
  });
  game.move('Qa5+');
  publish('move_made');
  await expect(status).toContainText('Шах');
  await page.waitForTimeout(300);
  game.move('Bd2');
  publish('move_made');
  await expect(status).not.toContainText('Шах');
  await page.waitForTimeout(300);
  const frames = await page.evaluate(() => {
    cancelAnimationFrame(window.sampleId);
    return window.framesSeen;
  });
  expect(frames.length).toBeGreaterThan(2);
  if (mobile) expect(frames[0][2]).toBeGreaterThan(310);
  for (const index of [0, 1, 2, 3, 4]) {
    const values = frames.map(row => row[index]);
    expect(values.every(Number.isFinite)).toBe(true);
    expect(Math.max(...values) - Math.min(...values)).toBeLessThanOrEqual(1);
  }
});
