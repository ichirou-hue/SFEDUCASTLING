import { test, expect } from '@playwright/test';
for (const path of ['/', '/play', '/puzzles', '/training', '/review', '/pvp']) {
 test(`renders ${path} without a runtime crash`, async ({page}, testInfo) => {
  const errors=[];
  page.on('pageerror', e => errors.push(e.message));
  await page.route('**/api/**', route => route.fulfill({status:401,contentType:'application/json',body:'{"detail":"Not authenticated"}'}));
  await page.goto(path);
  await expect(page.locator('#root')).not.toBeEmpty();
  await expect(page.locator('a[href="/play"]').first()).toBeVisible();
  await page.screenshot({path:testInfo.outputPath('page.png'),fullPage:true});
  expect(errors).toEqual([]);
 });
}

test('coach shows pending state and keeps the draft on rate limit', async ({ page }) => {
  await page.route('**/api/**', route => route.fulfill({ status: 200, json: {} }));
  let release;
  const pending = new Promise(resolve => { release = resolve; });
  await page.route('**/api/chat/ask', async route => {
    await pending;
    await route.fulfill({ status: 429, json: { detail: 'Попробуйте через минуту' } });
  });
  await page.goto('/play');
  await page.getByRole('button', { name: 'Белые', exact: true }).click();
  await expect(page.locator('.gameover-card--side')).toBeHidden();
  const question = page.getByRole('textbox', { name: 'Вопрос тренеру' });
  if (!await question.isVisible()) await page.getByRole('button', { name: 'Чат', exact: true }).click();
  await question.fill('Как ходит конь?');
  await question.press('Enter');
  try {
    await expect(page.getByText('Тренер готовит ответ…')).toBeVisible();
    await expect(page.getByRole('button', { name: 'Отправить', exact: true })).toBeDisabled();
  } finally {
    release();
  }
  await expect(page.getByText(/Попробуй через минуту/)).toBeVisible();
  await expect(question).toHaveValue('Как ходит конь?');
});

test('player rows track colour, rating, material and time on either side of the board', async ({ page, isMobile }) => {
  const button = name => page.getByRole('button', { name, exact: true });
  const user = { id: 41, login: 'test_login', nickname: 'LongChessPlayerName', elo: 1320, onboarding_completed: true };
  await page.addInitScript(user => {
    localStorage.gigachess_user = JSON.stringify(user);
    localStorage.gigachess_access = 'mock';
    localStorage.gigachess_last_ui_activity = Date.now();
  }, user);
  await page.route('**/api/**', route => route.fulfill({ json: { user } }));
  await page.goto('/play');
  await button('3+2').click();
  await button('Белые').click();
  if (isMobile) await button('Ходы').click();
  const levels = page.locator('.maia-level-chip');
  await expect(levels).toHaveCount(19);
  await page.getByRole('button', {name: /^1800 ELO/}).click();
  const rows = page.locator('.board-player');
  await expect(rows.first()).toContainText('1800');
  await expect(rows.last()).toContainText(user.nickname);
  await expect(rows.last()).toContainText('1320');
  await button('Позиция').click();
  await page.getByLabel('FEN-строка',{exact:true}).fill('4k3/8/8/8/8/8/PP6/RN2K2Q w - - 0 1');
  await button('Загрузить').click();
  await button('Белые').click();
  await expect(rows.last().locator('.material-diff')).toHaveText('+19');
  await expect(rows.last().locator('.player-clock')).toHaveText('3:00');
  await button('Перевернуть').click();
  await expect(rows.first()).toHaveAttribute('data-side','player');
  await expect(rows.first().locator('.material-diff')).toHaveText('+19');
  const field = await page.locator('.eval-board-surface').boundingBox();
  const material = await rows.first().locator('.material-display').boundingBox();
  const timer = await rows.first().locator('.player-clock').boundingBox();
  expect(material.y + material.height).toBeLessThan(field.y);
  expect(material.x + material.width).toBeLessThanOrEqual(timer.x);
  await button('Новая игра').first().click();
  await button('10+0').click();
  await page.locator('.gameover-overlay').click({ position:{x:4,y:4} });
  await expect(rows.first().locator('.player-clock')).toHaveText('3:00');
});

test('guest game keeps compact aligned panels on desktop', async ({ page, isMobile }) => {
  test.skip(isMobile, 'Three columns only on desktop');
  await page.route('**/api/**', route => route.fulfill({json:{}}));
  await page.goto('/play');
  await page.getByRole('button', {name:'Белые',exact:true}).click();
  await expect(page.locator('.board-player').last()).toContainText('Гость');
  await expect(page.locator('.player-clock')).toHaveCount(0);
  for (const [width,height] of [[1280,720],[1680,926],[2520,1390]]) {
    await page.setViewportSize({width,height});
    await expect.poll(() => page.evaluate(() => {
      const box = selector => document.querySelector(selector).getBoundingClientRect();
      const board = box('.board-wrapper'), left = box('.game-history-column'), right = box('.chat-section');
      const gap = box('.eval-bar').left - left.right;
      return Math.abs(board.top - box('.main-area > .play-mode-picker').top) < 2 &&
        Math.abs(board.top - right.top) < 2 && Math.abs(board.bottom - left.bottom) < 2 &&
        Math.abs(board.bottom - right.bottom) < 2 && board.bottom <= innerHeight &&
        gap >= 8 && gap <= 17 && Math.abs(gap - (right.left - board.right)) < 2;
    })).toBe(true);
  }
  await page.getByRole('button', { name: 'Свернуть чат' }).click();
  await expect(page.locator('.chat-strip')).toBeVisible();
  await page.getByRole('button', { name: 'Развернуть чат' }).click();
  await expect(page.locator('.chat-input-area')).toBeVisible();
});
