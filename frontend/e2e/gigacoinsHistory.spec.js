import { test, expect } from '@playwright/test';

const USER = {
  id: 41,
  login: 'qa-gigacoins',
  nickname: 'QA',
  role: 'learner',
  elo: 1200,
  gigacoins: 120,
  onboarding_completed: true,
};

const DEFAULT_SHOP = () => ({
  balance: 120,
  items: [
    {
      id: 'frame_bronze',
      title: 'Тёплая бронза',
      slot: 'avatar_frame',
      price: 25,
      description: 'Спокойная бронзовая рамка для аватара.',
      owned: false,
      equipped: false,
    },
    {
      id: 'frame_sapphire',
      title: 'Сапфир',
      slot: 'avatar_frame',
      price: 45,
      description: 'Холодное синее свечение вокруг аватара.',
      owned: false,
      equipped: false,
    },
  ],
});

const DEFAULT_CONSUMABLES = {
  counts: { streak_freeze: 0, puzzle_hint: 0, review_credit: 0 },
  prices: { streak_freeze: 20, puzzle_hint: 10, review_credit: 15 },
  balance: 120,
};

// Бэкенд из SQLite отдаёт naive UTC (без суффикса Z); фронтенд трактует его как UTC.
const naiveUtc = (date) => date.toISOString().replace(/\.\d{3}Z$/, '');

function dateAt(base, days, hours = 10, minutes = 0) {
  return new Date(base.getFullYear(), base.getMonth(), base.getDate() + days, hours, minutes);
}

function dayKey(date) {
  const pad = (value) => String(value).padStart(2, '0');
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
}

function dayLabel(date, withYear = false) {
  return date.toLocaleDateString('ru-RU', {
    day: 'numeric',
    month: 'long',
    ...(withYear ? { year: 'numeric' } : {}),
  });
}

async function signIn(page, { theme = 'dark' } = {}) {
  await page.addInitScript(({ user, theme }) => {
    localStorage.setItem('gigachess_access', 'mock-access-token');
    localStorage.setItem('gigachess_user', JSON.stringify(user));
    localStorage.setItem('gigachess_last_ui_activity', String(Date.now()));
    localStorage.setItem('sfedu_theme', theme);
  }, { user: USER, theme });
}

async function mockGigacoinsApi(page, { history, shop, purchase } = {}) {
  const shopState = shop ? JSON.parse(JSON.stringify(shop)) : DEFAULT_SHOP();
  const state = {
    user: { ...USER },
    shop: shopState,
    balance: Number(shopState.balance ?? 120),
    historyRequests: [],
    purchaseBodies: [],
    shopRequests: 0,
  };

  await page.route('**/api/**', async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const path = url.pathname;

    if (path === '/api/auth/me') return route.fulfill({ json: { user: state.user } });
    if (path === '/api/auth/activity') return route.fulfill({ json: { ok: true } });

    if (path === '/api/gigacoins/shop' && request.method() === 'GET') {
      state.shopRequests += 1;
      return route.fulfill({ json: state.shop });
    }

    if (path === '/api/gigacoins/consumables') {
      return route.fulfill({ json: { ...DEFAULT_CONSUMABLES, balance: state.balance } });
    }

    if (path === '/api/gigacoins/shop/purchase' && request.method() === 'POST') {
      const body = request.postDataJSON();
      state.purchaseBodies.push(body);
      if (purchase) return purchase(route, body, state);

      const item = state.shop.items.find((entry) => entry.id === body.cosmetic_id);
      const price = Number(item?.price || 0);
      state.balance = Math.max(0, state.balance - price);
      state.shop.balance = state.balance;
      if (item) item.owned = true;
      state.user = { ...state.user, gigacoins: state.balance };
      return route.fulfill({ json: { ok: true, balance: state.balance, user: state.user, item } });
    }

    if (path === '/api/gigacoins/history') {
      state.historyRequests.push(url.search);
      if (history) return history(route, url, state);
      return route.fulfill({ json: { balance: state.balance, items: [], next_cursor: null } });
    }

    return route.fulfill({ json: {} });
  });

  return state;
}

async function expectNoHorizontalOverflow(page) {
  const overflow = await page.evaluate(() => {
    const doc = document.documentElement;
    const pageEl = document.querySelector('.gigacoin-shop-page');
    const section = document.querySelector('.gigacoin-history');
    const cards = [...document.querySelectorAll('.gigacoin-history__card')];
    return {
      doc: doc.scrollWidth - doc.clientWidth,
      page: pageEl ? pageEl.scrollWidth - pageEl.clientWidth : 0,
      section: section ? section.scrollWidth - section.clientWidth : 0,
      cards: cards.map((card) => card.scrollWidth - card.clientWidth),
    };
  });
  expect(overflow.doc, 'горизонтальное переполнение документа').toBeLessThanOrEqual(1);
  expect(overflow.page, 'горизонтальное переполнение .gigacoin-shop-page').toBeLessThanOrEqual(1);
  expect(overflow.section, 'горизонтальное переполнение .gigacoin-history').toBeLessThanOrEqual(1);
  expect(
    overflow.cards.every((delta) => delta <= 1),
    `горизонтальное переполнение карточек: ${JSON.stringify(overflow.cards)}`,
  ).toBe(true);
}

async function colored(locator, property) {
  return locator.evaluate((el, prop) => getComputedStyle(el)[prop], property);
}

test('skeleton при загрузке, пустая история и live-статусы', async ({ page }) => {
  await signIn(page);
  let release;
  const gate = new Promise((resolve) => { release = resolve; });
  const state = await mockGigacoinsApi(page, {
    history: async (route) => {
      await gate;
      return route.fulfill({ json: { balance: 120, items: [], next_cursor: null } });
    },
  });

  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto('/gigacoins');

  const section = page.locator('.gigacoin-history');
  await expect(section).toBeVisible();
  await expect(section).toHaveAttribute('aria-busy', 'true');
  await expect(section.locator('.gigacoin-history__skeleton-card')).toHaveCount(4);
  await expect(section.getByRole('status')).toHaveText('Загружаем историю…');
  await expect(section.locator('.gigacoin-history__empty')).toHaveCount(0);
  await expect(section.locator('.gigacoin-history__skeleton-line').first()).toHaveCSS('animation-name', 'none');
  await expectNoHorizontalOverflow(page);

  release();
  const empty = section.locator('.gigacoin-history__empty');
  await expect(empty).toBeVisible();
  await expect(section).toHaveAttribute('aria-busy', 'false');
  await expect(section.locator('.gigacoin-history__skeleton-card')).toHaveCount(0);
  await expect(empty).toHaveAttribute('role', 'status');
  await expect(section.getByRole('status')).toContainText('Пока нет начислений');
  await expect(section.getByRole('status')).toContainText('Решайте задачи и играйте');
  expect(state.historyRequests).toEqual(['?limit=30']);
  await expectNoHorizontalOverflow(page);

  // Светлая тема перекрашивает и пустое состояние.
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
  await page.locator('.theme-toggle:visible').first().click();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light');
  expect(await colored(section, 'backgroundImage')).toContain('rgba(255, 255, 255');
  expect(await colored(section.locator('.gigacoin-history__empty-title'), 'color')).toBe('rgb(22, 38, 31)');
  expect(await colored(section.locator('.gigacoin-history__empty-icon'), 'color')).toBe('rgb(130, 97, 37)');
  await expectNoHorizontalOverflow(page);
});

test('первичная ошибка: alert, «Повторить» перезагружает историю и возвращает фокус', async ({ page }) => {
  await signIn(page);
  let releaseRetry;
  const retryGate = new Promise((resolve) => { releaseRetry = resolve; });
  let calls = 0;
  const now = new Date();
  const state = await mockGigacoinsApi(page, {
    history: async (route) => {
      calls += 1;
      if (calls === 1) {
        return route.fulfill({ status: 500, json: { detail: 'История временно недоступна' } });
      }
      await retryGate;
      return route.fulfill({
        json: {
          balance: 120,
          items: [
            {
              id: 2,
              reason: 'puzzle',
              title: 'Решение задачи',
              amount: 2,
              created_at: naiveUtc(dateAt(now, 0, 11, 0)),
            },
          ],
          next_cursor: null,
        },
      });
    },
  });

  await page.goto('/gigacoins');
  const section = page.locator('.gigacoin-history');
  const alert = section.getByRole('alert');
  await expect(alert).toContainText('История временно недоступна');
  const retry = section.locator('.gigacoin-history__retry');
  await expect(section.getByRole('button', { name: 'Повторить' })).toBeVisible();
  await expect(section).toHaveAttribute('aria-busy', 'false');
  await expect(section.locator('.gigacoin-history__skeleton-card')).toHaveCount(0);

  // Ошибка в тёмной и светлой темах.
  expect(await colored(alert.locator('.gigacoin-history__error'), 'color')).toBe('rgb(240, 170, 161)');
  await page.locator('.theme-toggle:visible').first().click();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light');
  expect(await colored(alert.locator('.gigacoin-history__error'), 'color')).toBe('rgb(138, 51, 36)');
  await page.locator('.theme-toggle:visible').first().click();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');

  await retry.focus();
  await page.keyboard.press('Enter');
  await expect(retry).toHaveText('Загружаем…');
  await expect(retry).toHaveAttribute('aria-disabled', 'true');
  await expect(section).toHaveAttribute('aria-busy', 'true');
  await expect(alert).toContainText('История временно недоступна');

  releaseRetry();
  await expect(section.locator('.gigacoin-history__card')).toHaveCount(1);
  await expect(alert).toHaveCount(0);
  await expect(section).toHaveAttribute('aria-busy', 'false');
  await expect(section).toBeFocused();
  await expect(section.locator('.gigacoin-history__title')).toHaveText('Решение задачи');
  expect(state.historyRequests).toEqual(['?limit=30', '?limit=30']);
  await expectNoHorizontalOverflow(page);
});

test('после повтора первичной ошибки с длинной историей фокус не уводит к «Показать ещё»', async ({ page }) => {
  // После первичной ошибки фокус должен оставаться у начала истории,
  // а не уходить на нижнюю «Показать ещё».
  await signIn(page);
  const now = new Date();
  const items = Array.from({ length: 30 }, (_, index) => ({
    id: 500 - index,
    reason: 'puzzle',
    title: `Задача ${index + 1}`,
    amount: 2,
    created_at: naiveUtc(dateAt(now, 0, 10, 0)),
  }));
  let calls = 0;
  await mockGigacoinsApi(page, {
    history: async (route) => {
      calls += 1;
      if (calls === 1) {
        return route.fulfill({ status: 500, json: { detail: 'История временно недоступна' } });
      }
      return route.fulfill({ json: { balance: 120, items, next_cursor: items.at(-1).id } });
    },
  });

  await page.goto('/gigacoins');
  const section = page.locator('.gigacoin-history');
  const retry = section.locator('.gigacoin-history__retry');
  await expect(retry).toBeVisible();
  await retry.click();
  await expect(section.locator('.gigacoin-history__card')).toHaveCount(30);
  await expect(section.locator('.gigacoin-history__more')).not.toBeFocused();
  const firstCardVisible = await section.locator('.gigacoin-history__card').first().evaluate((el) => {
    const rect = el.getBoundingClientRect();
    return rect.top >= 0 && rect.bottom <= window.innerHeight;
  });
  expect(firstCardVisible).toBe(true);
});

test('длинное сообщение об ошибке без пробелов не создаёт горизонтальное переполнение', async ({ page }) => {
  // Длинный detail без пробелов не должен раздувать .gigacoin-shop-page
  // на мобильном (390x844).
  await page.setViewportSize({ width: 390, height: 844 });
  await signIn(page);
  await mockGigacoinsApi(page, {
    history: (route) => route.fulfill({
      status: 500,
      json: { detail: `Ошибка истории: ${'A'.repeat(200)}` },
    }),
  });

  await page.goto('/gigacoins');
  await expect(page.getByRole('alert')).toBeVisible();
  await expectNoHorizontalOverflow(page);
});

function relativeLuminance([red, green, blue]) {
  const channel = (value) => {
    const normalized = value / 255;
    return normalized <= 0.03928
      ? normalized / 12.92
      : ((normalized + 0.055) / 1.055) ** 2.4;
  };
  return 0.2126 * channel(red) + 0.7152 * channel(green) + 0.0722 * channel(blue);
}

function contrastRatio(foreground, background) {
  const first = relativeLuminance(foreground);
  const second = relativeLuminance(background);
  return (Math.max(first, second) + 0.05) / (Math.min(first, second) + 0.05);
}

function parseColor(value) {
  return value.match(/[\d.]+/g).slice(0, 3).map(Number);
}

async function sampleRenderedPixel(page, cssX, cssY) {
  const dpr = await page.evaluate(() => window.devicePixelRatio || 1);
  const png = await page.screenshot();
  return page.evaluate(async ({ base64, x, y }) => {
    const image = new Image();
    image.src = `data:image/png;base64,${base64}`;
    await image.decode();
    const canvas = document.createElement('canvas');
    canvas.width = image.width;
    canvas.height = image.height;
    const context = canvas.getContext('2d');
    context.drawImage(image, 0, 0);
    return [...context.getImageData(x, y, 1, 1).data.slice(0, 3)];
  }, { base64: png.toString('base64'), x: Math.round(cssX * dpr), y: Math.round(cssY * dpr) });
}

test('светлая тема: ошибка и кнопки «Повторить»/«Показать ещё» проходят контраст AA на десктопе и мобильном', async ({ page }) => {
  // Проверяем фактический контраст по пикселям светлой темы поверх фото:
  // текст ошибки #8a3324 и кнопки #6b4d1a должны давать >= 4.5:1
  // на 1280x900 и 390x844.
  await signIn(page, { theme: 'light' });
  const now = new Date();
  let mode = 'error';
  await mockGigacoinsApi(page, {
    history: (route) => {
      if (mode === 'error') {
        return route.fulfill({ status: 500, json: { detail: 'История временно недоступна' } });
      }
      return route.fulfill({
        json: {
          balance: 120,
          items: [
            {
              id: 1,
              reason: 'puzzle',
              title: 'Решение задачи',
              amount: 2,
              created_at: naiveUtc(dateAt(now, 0, 10, 0)),
            },
          ],
          next_cursor: 1,
        },
      });
    },
  });

  for (const viewport of [{ width: 390, height: 844 }, { width: 1280, height: 900 }]) {
    const suffix = `${viewport.width}x${viewport.height}`;
    await page.setViewportSize(viewport);

    mode = 'error';
    await page.goto('/gigacoins');
    const errorSection = page.locator('.gigacoin-history');
    await expect(errorSection.getByRole('alert')).toBeVisible();
    await errorSection.locator('.gigacoin-history__error-box').scrollIntoViewIfNeeded();
    await page.waitForTimeout(100);
    const errorLayout = await page.evaluate(() => {
      const box = document.querySelector('.gigacoin-history__error-box');
      const retry = document.querySelector('.gigacoin-history__retry');
      const error = document.querySelector('.gigacoin-history__error');
      return {
        box: box.getBoundingClientRect().toJSON(),
        retry: retry.getBoundingClientRect().toJSON(),
        errorColor: getComputedStyle(error).color,
        retryColor: getComputedStyle(retry).color,
      };
    });
    const errorBackground = await sampleRenderedPixel(
      page,
      errorLayout.box.right - 20,
      errorLayout.box.y + errorLayout.box.height / 2,
    );
    const retryBackground = await sampleRenderedPixel(
      page,
      errorLayout.retry.right - 5,
      errorLayout.retry.y + errorLayout.retry.height / 2,
    );
    const errorContrast = contrastRatio(parseColor(errorLayout.errorColor), errorBackground);
    const retryContrast = contrastRatio(parseColor(errorLayout.retryColor), retryBackground);
    expect(errorContrast, `контраст текста ошибки на ${suffix}: ${errorContrast.toFixed(2)}`).toBeGreaterThanOrEqual(4.5);
    expect(retryContrast, `контраст кнопки «Повторить» на ${suffix}: ${retryContrast.toFixed(2)}`).toBeGreaterThanOrEqual(4.5);

    mode = 'loaded';
    await page.goto('/gigacoins');
    const loadedSection = page.locator('.gigacoin-history');
    const more = loadedSection.locator('.gigacoin-history__more');
    await expect(more).toBeVisible();
    await more.scrollIntoViewIfNeeded();
    await page.waitForTimeout(100);
    const moreLayout = await more.evaluate((el) => ({
      rect: el.getBoundingClientRect().toJSON(),
      color: getComputedStyle(el).color,
    }));
    const moreBackground = await sampleRenderedPixel(
      page,
      moreLayout.rect.right - 5,
      moreLayout.rect.y + moreLayout.rect.height / 2,
    );
    const moreContrast = contrastRatio(parseColor(moreLayout.color), moreBackground);
    expect(moreContrast, `контраст кнопки «Показать ещё» на ${suffix}: ${moreContrast.toFixed(2)}`).toBeGreaterThanOrEqual(4.5);
  }
});

test('лента по дням: категории, иконки, суммы, неизвестный reason и запись без даты', async ({ page }) => {
  await signIn(page);
  const now = new Date();
  const today = dateAt(now, 0, 12, 30);
  const yesterday = dateAt(now, -1, 15, 45);
  const olderDay = dateAt(now, -3, 9, 0);
  const sixthDay = dateAt(now, -6, 11, 0);
  const lastYear = new Date(now.getFullYear() - 1, 0, 5, 10, 0);
  const items = [
    { id: 9, reason: 'puzzle', title: 'Решение задачи', amount: 2, created_at: naiveUtc(today) },
    { id: 8, reason: 'maia_loss', title: 'Поражение от Maia', amount: -2, created_at: naiveUtc(dateAt(now, 0, 10, 5)) },
    { id: 7, reason: 'quest_solve_puzzles', title: 'Квест: решить пазлы', amount: 3, created_at: naiveUtc(yesterday) },
    { id: 6, reason: 'training_first', title: 'Первое решение задания', amount: 3, created_at: naiveUtc(olderDay) },
    { id: 5, reason: 'shop_purchase', title: 'Покупка в магазине', amount: -45, created_at: naiveUtc(dateAt(now, -3, 8, 0)) },
    { id: 4, reason: 'nickname_change', title: 'Смена ника', amount: 0, created_at: naiveUtc(dateAt(now, -3, 7, 0)) },
    { id: 3, reason: 'some_unknown_reason', title: 'Неизвестная операция', amount: 4, created_at: naiveUtc(sixthDay) },
    { id: 2, reason: 'daily', title: 'Награда дня', amount: 1, created_at: naiveUtc(lastYear) },
    { id: 1, reason: 'puzzle_streak', title: 'Серия решённых задач', amount: 5, created_at: '' },
  ];

  await mockGigacoinsApi(page, {
    history: (route) => route.fulfill({ json: { balance: 120, items, next_cursor: null } }),
  });

  await page.goto('/gigacoins');
  const section = page.locator('.gigacoin-history');
  await expect(section.locator('.gigacoin-history__card')).toHaveCount(9);

  const groups = section.locator('.gigacoin-history__group');
  await expect(groups).toHaveCount(6);
  await expect(section.locator('.gigacoin-history__grid')).toHaveCount(6);
  const headings = section.locator('.gigacoin-history__day');
  await expect(headings.nth(0)).toContainText(/Сегодня/i);
  await expect(headings.nth(0).locator('.gigacoin-history__day-date')).toHaveText(dayLabel(today));
  await expect(headings.nth(0).locator('time')).toHaveAttribute('datetime', dayKey(today));
  await expect(headings.nth(1)).toContainText(/Вчера/i);
  await expect(headings.nth(1).locator('.gigacoin-history__day-date')).toHaveText(dayLabel(yesterday));
  await expect(headings.nth(1).locator('time')).toHaveAttribute('datetime', dayKey(yesterday));
  await expect(headings.nth(2)).toHaveText(dayLabel(olderDay, false));
  await expect(headings.nth(2).locator('time')).toHaveAttribute('datetime', dayKey(olderDay));
  await expect(headings.nth(4)).toContainText(String(lastYear.getFullYear()));
  await expect(headings.nth(4)).toContainText(dayLabel(lastYear, true));

  const card = (title) => section.locator('.gigacoin-history__card').filter({ hasText: title });

  const puzzle = card('Решение задачи');
  await expect(puzzle.locator('.gigacoin-history__title')).toHaveText('Решение задачи');
  await expect(puzzle.locator('.gigacoin-history__category')).toHaveText('Задачи');
  await expect(puzzle.locator('.gigacoin-history__icon')).toHaveClass(/gigacoin-history__icon--puzzle/);
  await expect(puzzle.locator('.gigacoin-history__icon svg')).toHaveAttribute('aria-hidden', 'true');
  await expect(puzzle.locator('.gigacoin-history__time')).toHaveText('12:30');
  await expect(puzzle.locator('.gigacoin-history__time')).toHaveAttribute('datetime', today.toISOString());
  await expect(puzzle.locator('.gigacoin-history__amount')).toHaveClass(/is-credit/);
  await expect(puzzle.locator('.gigacoin-history__amount-value')).toContainText('+2');
  await expect(puzzle.locator('.gigacoin-history__amount-value')).toHaveAttribute('aria-hidden', 'true');
  await expect(puzzle.locator('.gigacoin-history__amount .gigacoin-history__sr')).toHaveText('Начислено 2 GigaCoin');

  const loss = card('Поражение от Maia');
  await expect(loss.locator('.gigacoin-history__category')).toHaveText('Партии');
  await expect(loss.locator('.gigacoin-history__icon')).toHaveClass(/gigacoin-history__icon--game/);
  await expect(loss.locator('.gigacoin-history__time')).toHaveText('10:05');
  await expect(loss.locator('.gigacoin-history__amount')).toHaveClass(/is-debit/);
  await expect(loss.locator('.gigacoin-history__amount-value')).toContainText('−2');
  await expect(loss.locator('.gigacoin-history__amount .gigacoin-history__sr')).toHaveText('Списано 2 GigaCoin');

  const quest = card('Квест: решить пазлы');
  await expect(quest.locator('.gigacoin-history__category')).toHaveText('Награды');
  await expect(quest.locator('.gigacoin-history__icon')).toHaveClass(/gigacoin-history__icon--rewards/);
  await expect(quest.locator('.gigacoin-history__amount .gigacoin-history__sr')).toHaveText('Начислено 3 GigaCoin');

  const learning = card('Первое решение задания');
  await expect(learning.locator('.gigacoin-history__category')).toHaveText('Обучение');
  await expect(learning.locator('.gigacoin-history__icon')).toHaveClass(/gigacoin-history__icon--learning/);
  await expect(learning.locator('.gigacoin-history__amount')).toHaveClass(/is-credit/);

  const shop = card('Покупка в магазине');
  await expect(shop.locator('.gigacoin-history__category')).toHaveText('Магазин');
  await expect(shop.locator('.gigacoin-history__icon')).toHaveClass(/gigacoin-history__icon--shop/);
  await expect(shop.locator('.gigacoin-history__amount')).toHaveClass(/is-debit/);
  await expect(shop.locator('.gigacoin-history__amount-value')).toContainText('−45');
  await expect(shop.locator('.gigacoin-history__amount .gigacoin-history__sr')).toHaveText('Списано 45 GigaCoin');

  const profile = card('Смена ника');
  await expect(profile.locator('.gigacoin-history__category')).toHaveText('Профиль');
  await expect(profile.locator('.gigacoin-history__icon')).toHaveClass(/gigacoin-history__icon--profile/);
  await expect(profile.locator('.gigacoin-history__amount')).toHaveClass(/is-neutral/);
  await expect(profile.locator('.gigacoin-history__amount-value')).toHaveText('0');
  await expect(profile.locator('.gigacoin-history__amount .gigacoin-history__sr')).toHaveText('Без изменения баланса');

  const unknown = card('Неизвестная операция');
  await expect(unknown.locator('.gigacoin-history__title')).toHaveText('Неизвестная операция');
  await expect(unknown.locator('.gigacoin-history__category')).toHaveCount(0);
  await expect(unknown.locator('.gigacoin-history__dot')).toHaveCount(0);
  await expect(unknown.locator('.gigacoin-history__icon')).toHaveClass(/gigacoin-history__icon--other/);
  await expect(unknown.locator('.gigacoin-history__time')).toHaveText('11:00');
  await expect(unknown.locator('.gigacoin-history__amount .gigacoin-history__sr')).toHaveText('Начислено 4 GigaCoin');

  const noDateGroup = section.locator('.gigacoin-history__group').filter({ hasText: 'Без даты' });
  await expect(noDateGroup.locator('h3')).toContainText('Без даты');
  await expect(noDateGroup.locator('h3 time')).toHaveCount(0);
  const noDateCard = noDateGroup.locator('.gigacoin-history__card');
  await expect(noDateCard.locator('.gigacoin-history__title')).toHaveText('Серия решённых задач');
  await expect(noDateCard.locator('.gigacoin-history__category')).toHaveText('Награды');
  await expect(noDateCard.locator('.gigacoin-history__icon')).toHaveClass(/gigacoin-history__icon--rewards/);
  await expect(noDateCard.locator('.gigacoin-history__time')).toHaveCount(0);
  await expect(noDateCard.locator('.gigacoin-history__dot')).toHaveCount(0);
  await expect(noDateCard.locator('.gigacoin-history__amount')).toHaveClass(/is-credit/);
  await expect(noDateCard.locator('.gigacoin-history__amount .gigacoin-history__sr')).toHaveText('Начислено 5 GigaCoin');

  await expectNoHorizontalOverflow(page);
});

test('пагинация «Показать ещё»: cursor, склейка дня и исчезновение последней страницы', async ({ page }) => {
  await signIn(page);
  const now = new Date();
  const yesterday = dateAt(now, -1, 12, 0);
  const older = dateAt(now, -4, 9, 0);
  const page1 = [
    ...Array.from({ length: 2 }, (_, index) => ({
      id: 1000 - index,
      reason: 'puzzle',
      title: `Новая задача ${index + 1}`,
      amount: 2,
      created_at: naiveUtc(dateAt(now, 0, 12 - index, 0)),
    })),
    ...Array.from({ length: 28 }, (_, index) => ({
      id: 998 - index,
      reason: 'daily',
      title: `Вчерашняя запись ${index + 1}`,
      amount: 1,
      created_at: naiveUtc(yesterday),
    })),
  ];
  const cursor = page1.at(-1).id;
  const page2 = [
    { id: 970, reason: 'daily', title: 'Вчерашняя запись 29', amount: 1, created_at: naiveUtc(yesterday) },
    { id: 969, reason: 'daily', title: 'Вчерашняя запись 30', amount: 1, created_at: naiveUtc(yesterday) },
    { id: 968, reason: 'puzzle', title: 'Старая задача', amount: 2, created_at: naiveUtc(older) },
  ];
  let releaseMore;
  const moreGate = new Promise((resolve) => { releaseMore = resolve; });
  const state = await mockGigacoinsApi(page, {
    history: async (route, url) => {
      if (!url.searchParams.get('cursor')) {
        return route.fulfill({ json: { balance: 120, items: page1, next_cursor: cursor } });
      }
      await moreGate;
      return route.fulfill({ json: { balance: 120, items: page2, next_cursor: null } });
    },
  });

  await page.goto('/gigacoins');
  const section = page.locator('.gigacoin-history');
  await expect(section.locator('.gigacoin-history__card')).toHaveCount(30);
  const groups = section.locator('.gigacoin-history__group');
  await expect(groups).toHaveCount(2);
  await expect(groups.nth(0).locator('.gigacoin-history__card')).toHaveCount(2);
  await expect(groups.nth(1).locator('.gigacoin-history__card')).toHaveCount(28);

  const more = section.locator('.gigacoin-history__more');
  await expect(section.getByRole('button', { name: 'Показать ещё' })).toBeVisible();
  await more.scrollIntoViewIfNeeded();
  await more.focus();
  await page.keyboard.press('Enter');

  await expect.poll(() => state.historyRequests.length).toBe(2);
  expect(state.historyRequests).toEqual(['?limit=30', `?limit=30&cursor=${cursor}`]);
  await expect(more).toHaveText('Загружаем…');
  await expect(more).toHaveAttribute('aria-disabled', 'true');
  await expect(more).toBeFocused();
  await expect(section).toHaveAttribute('aria-busy', 'true');
  await expect(section.locator('.gigacoin-history__card')).toHaveCount(30);

  releaseMore();
  await expect(section.locator('.gigacoin-history__card')).toHaveCount(33);
  await expect(more).toHaveCount(0);
  await expect(section).toHaveAttribute('aria-busy', 'false');
  await expect(groups).toHaveCount(3);
  await expect(groups.nth(1).locator('.gigacoin-history__card')).toHaveCount(30);
  await expect(groups.nth(2).locator('.gigacoin-history__title')).toHaveText('Старая задача');
  await expect(section).toBeFocused();
  await expectNoHorizontalOverflow(page);
});

test('ошибка второй страницы: блок у низа ленты, повтор того же cursor и сохранение карточек', async ({ page }) => {
  await signIn(page);
  const now = new Date();
  const page1 = Array.from({ length: 30 }, (_, index) => ({
    id: 800 - index,
    reason: 'puzzle',
    title: `Задача ${index + 1}`,
    amount: 2,
    created_at: naiveUtc(dateAt(now, 0, 10, 0)),
  }));
  const cursor = page1.at(-1).id;
  const page2 = Array.from({ length: 5 }, (_, index) => ({
    id: 770 - index,
    reason: 'puzzle',
    title: `Задача ${31 + index}`,
    amount: 2,
    created_at: naiveUtc(dateAt(now, -1, 10, 0)),
  }));
  let page2Attempts = 0;
  let releaseRetry;
  const retryGate = new Promise((resolve) => { releaseRetry = resolve; });
  const state = await mockGigacoinsApi(page, {
    history: async (route, url) => {
      if (!url.searchParams.get('cursor')) {
        return route.fulfill({ json: { balance: 120, items: page1, next_cursor: cursor } });
      }
      page2Attempts += 1;
      if (page2Attempts === 1) {
        return route.fulfill({ status: 503, json: { detail: 'Сервис истории недоступен' } });
      }
      await retryGate;
      return route.fulfill({ json: { balance: 120, items: page2, next_cursor: null } });
    },
  });

  await page.goto('/gigacoins');
  const section = page.locator('.gigacoin-history');
  await expect(section.locator('.gigacoin-history__card')).toHaveCount(30);
  const more = section.locator('.gigacoin-history__more');
  await more.scrollIntoViewIfNeeded();
  await more.focus();
  await page.keyboard.press('Enter');

  const alert = section.getByRole('alert');
  await expect(alert).toContainText('Сервис истории недоступен');
  await expect(section.locator('.gigacoin-history__card')).toHaveCount(30);
  await expect(more).toHaveCount(0);
  await expect(section).toHaveAttribute('aria-busy', 'false');

  const retry = section.locator('.gigacoin-history__retry');
  await expect(section.getByRole('button', { name: 'Повторить' })).toBeVisible();
  await expect(retry).toBeFocused();
  expect(state.historyRequests).toEqual(['?limit=30', `?limit=30&cursor=${cursor}`]);

  const layout = await page.evaluate(() => {
    const cards = [...document.querySelectorAll('.gigacoin-history__card')];
    const lastCard = cards.at(-1).getBoundingClientRect();
    const box = document.querySelector('.gigacoin-history__error-box').getBoundingClientRect();
    const button = document.querySelector('.gigacoin-history__retry').getBoundingClientRect();
    return {
      lastCardBottom: lastCard.bottom,
      boxTop: box.top,
      retryTop: button.top,
      retryBottom: button.bottom,
      innerHeight: window.innerHeight,
    };
  });
  expect(layout.boxTop).toBeGreaterThanOrEqual(layout.lastCardBottom - 1);
  expect(layout.retryTop).toBeGreaterThanOrEqual(0);
  expect(layout.retryBottom).toBeLessThanOrEqual(layout.innerHeight + 1);

  await page.keyboard.press('Enter');
  await expect(retry).toHaveText('Загружаем…');
  await expect(retry).toHaveAttribute('aria-disabled', 'true');
  await expect(alert).toContainText('Сервис истории недоступен');
  await expect(section).toHaveAttribute('aria-busy', 'true');
  await expect(retry).toBeFocused();
  await expect(section.locator('.gigacoin-history__card')).toHaveCount(30);

  releaseRetry();
  await expect(section.locator('.gigacoin-history__card')).toHaveCount(35);
  await expect(alert).toHaveCount(0);
  await expect(section).toHaveAttribute('aria-busy', 'false');
  await expect(section.locator('.gigacoin-history__more')).toHaveCount(0);
  await expect(section).toBeFocused();
  expect(state.historyRequests).toEqual([
    '?limit=30',
    `?limit=30&cursor=${cursor}`,
    `?limit=30&cursor=${cursor}`,
  ]);
  await expect(section.locator('.gigacoin-history__title').first()).toHaveText('Задача 1');
  await expect(section.locator('.gigacoin-history__title').last()).toHaveText('Задача 35');
  await expectNoHorizontalOverflow(page);
});

test('покупка косметики в магазине обновляет историю по shop-change', async ({ page }) => {
  await signIn(page);
  const now = new Date();
  const oldItem = {
    id: 1,
    reason: 'puzzle',
    title: 'Решение задачи',
    amount: 2,
    created_at: naiveUtc(dateAt(now, 0, 9, 0)),
  };
  const purchaseItem = {
    id: 2,
    reason: 'shop_purchase',
    title: 'Покупка в магазине',
    amount: -45,
    created_at: naiveUtc(dateAt(now, 0, 10, 15)),
  };
  const state = await mockGigacoinsApi(page, {
    history: (route, url, apiState) => {
      const items = apiState.purchaseBodies.length > 0 ? [purchaseItem, oldItem] : [oldItem];
      return route.fulfill({
        json: { balance: apiState.balance, items, next_cursor: null },
      });
    },
  });

  await page.goto('/gigacoins');
  const section = page.locator('.gigacoin-history');
  await expect(section.locator('.gigacoin-history__card')).toHaveCount(1);
  await expect(page.locator('.gigacoin-shop__balance')).toContainText('120');

  const sapphire = page.locator('.gigacoin-shop__item').filter({ hasText: 'Сапфир' });
  await sapphire.getByRole('button', { name: 'Купить' }).click();

  await expect(page.locator('.gigacoin-shop__notice')).toContainText('Сапфир куплен');
  await expect.poll(() => state.historyRequests.length).toBe(2);
  await expect(section.locator('.gigacoin-history__card')).toHaveCount(2);
  expect(state.purchaseBodies).toEqual([{ cosmetic_id: 'frame_sapphire' }]);
  expect(state.historyRequests).toEqual(['?limit=30', '?limit=30']);
  expect(await state.shop.balance).toBe(75);
  await expect(page.locator('.gigacoin-shop__balance')).toContainText('75');

  await expect(section.locator('.gigacoin-history__title').first()).toHaveText('Покупка в магазине');
  const purchaseCard = section.locator('.gigacoin-history__card').filter({ hasText: 'Покупка в магазине' });
  await expect(purchaseCard.locator('.gigacoin-history__category')).toHaveText('Магазин');
  await expect(purchaseCard.locator('.gigacoin-history__amount')).toHaveClass(/is-debit/);
  await expect(purchaseCard.locator('.gigacoin-history__amount-value')).toContainText('−45');
  await expect(purchaseCard.locator('.gigacoin-history__amount .gigacoin-history__sr')).toHaveText('Списано 45 GigaCoin');
  await expect(section.locator('.gigacoin-history__title').nth(1)).toHaveText('Решение задачи');
  await expectNoHorizontalOverflow(page);
});

test('светлая и тёмная темы без горизонтального переполнения на десктопе и мобильном', async ({ page }, testInfo) => {
  const viewport = testInfo.project.name === 'mobile'
    ? { width: 390, height: 844 }
    : { width: 1280, height: 900 };
  await page.setViewportSize(viewport);
  await signIn(page, { theme: 'dark' });

  const now = new Date();
  const longTitle = `Очень длинное название операции ${'A'.repeat(80)}`;
  const items = [
    { id: 8, reason: 'puzzle_streak', title: 'Серия решённых задач', amount: 5, created_at: naiveUtc(dateAt(now, -1, 12, 0)) },
    { id: 7, reason: 'maia_loss', title: longTitle, amount: -1234567, created_at: naiveUtc(dateAt(now, -2, 10, 0)) },
    { id: 6, reason: 'quest_active_week', title: 'Квест: активная неделя', amount: 100000, created_at: naiveUtc(dateAt(now, -3, 10, 0)) },
    { id: 5, reason: 'training_first', title: 'Первое решение задания', amount: 3, created_at: naiveUtc(dateAt(now, 0, 10, 0)) },
    { id: 4, reason: 'shop_purchase', title: 'Покупка в магазине', amount: -45, created_at: naiveUtc(dateAt(now, 0, 9, 0)) },
    { id: 3, reason: 'nickname_change', title: 'Смена ника', amount: 0, created_at: naiveUtc(dateAt(now, 0, 8, 0)) },
    { id: 2, reason: 'mystery_reason', title: 'Неизвестная операция', amount: 1, created_at: naiveUtc(dateAt(now, 0, 7, 0)) },
    { id: 1, reason: 'puzzle', title: 'Решение задачи', amount: 999999999, created_at: naiveUtc(dateAt(now, 0, 6, 0)) },
  ];
  await mockGigacoinsApi(page, {
    history: (route) => route.fulfill({ json: { balance: 120, items, next_cursor: null } }),
  });

  await page.goto('/gigacoins');
  const section = page.locator('.gigacoin-history');
  await expect(section.locator('.gigacoin-history__card')).toHaveCount(items.length);
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');

  const gridColumns = await section.locator('.gigacoin-history__grid').first()
    .evaluate((el) => getComputedStyle(el).gridTemplateColumns.split(' ').length);
  expect(gridColumns).toBe(viewport.width <= 760 ? 1 : 2);

  // Тёмная тема.
  expect(await colored(section, 'backgroundImage')).toContain('rgba(7, 18, 22');
  expect(await colored(section, 'color')).toBe('rgb(246, 244, 239)');
  expect(await colored(section.locator('.gigacoin-history__title').first(), 'color')).toBe('rgb(246, 244, 239)');
  expect(await colored(section.locator('.gigacoin-history__day-date').first(), 'color')).toBe('rgba(246, 244, 239, 0.62)');
  expect(await colored(section.locator('.gigacoin-history__card').first(), 'backgroundColor')).toContain('rgba(246, 244, 239');
  await expectNoHorizontalOverflow(page);
  await page.screenshot({ path: testInfo.outputPath(`history-${viewport.width}-dark.png`), fullPage: true });

  // Светлая тема.
  await page.locator('.theme-toggle:visible').first().click();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light');
  expect(await colored(section, 'backgroundImage')).toContain('rgba(255, 255, 255');
  expect(await colored(section, 'color')).toBe('rgb(32, 51, 45)');
  expect(await colored(section.locator('.gigacoin-history__title').first(), 'color')).toBe('rgb(22, 38, 31)');
  expect(await colored(section.locator('.gigacoin-history__day-date').first(), 'color')).toBe('rgb(95, 112, 103)');
  expect(await colored(section.locator('.gigacoin-history__card').first(), 'backgroundColor'))
    .toBe('rgba(255, 255, 255, 0.72)');
  expect(await colored(section.locator('.gigacoin-history__icon--learning').first(), 'color')).toBe('rgb(47, 107, 150)');
  expect(await colored(section.locator('.gigacoin-history__amount.is-credit').first(), 'color')).toBe('rgb(130, 97, 37)');
  await expectNoHorizontalOverflow(page);
  await page.screenshot({ path: testInfo.outputPath(`history-${viewport.width}-light.png`), fullPage: true });
});
