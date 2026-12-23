import { test, expect } from '@playwright/test';

const user = {
  id: 41,
  login: 'rook',
  nickname: 'Ладья',
  role: 'learner',
  elo: 1200,
  onboarding_completed: true,
};

const puzzle = {
  id: 1,
  fen: 'r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4',
  moves: 'f3f7 e8f7',
  rating: 1200,
  themes: ['mateIn1'],
  topic: 'tactics',
  adaptive_difficulty: 2,
};

async function setup(page) {
  await page.addInitScript((profile) => {
    localStorage.setItem('gigachess_access', 'mock-access-token');
    localStorage.setItem('gigachess_user', JSON.stringify(profile));
    localStorage.setItem('gigachess_last_ui_activity', String(Date.now()));
  }, user);
  await page.route('**/api/**', (route) => {
    const pathname = new URL(route.request().url()).pathname;
    if (pathname === '/api/auth/me') return route.fulfill({ json: { user } });
    if (pathname === '/api/auth/activity') return route.fulfill({ json: { ok: true } });
    if (pathname === '/api/learning/puzzles/adaptive' || pathname === '/api/learning/puzzles') {
      return route.fulfill({
        json: {
          puzzles: [puzzle, { ...puzzle, id: 2 }],
          weak_topics: [],
          strong_topics: [],
          allocation: null,
          player_level: { provisional: false, title: 'Любитель' },
        },
      });
    }
    if (pathname === '/api/learning/puzzles/daily') {
      return route.fulfill({ json: { puzzles: [{ ...puzzle, id: 3 }] } });
    }
    if (pathname === '/api/learning/puzzles/review-due') {
      return route.fulfill({
        json: {
          items: [{ puzzle_id: 9, fen: puzzle.fen, moves: puzzle.moves, rating: puzzle.rating }],
          total: 2,
        },
      });
    }
    if (pathname === '/api/learning/progress') {
      return route.fulfill({ json: { puzzle_streak: 0 } });
    }
    return route.fulfill({ json: {} });
  });
}

async function openFullPuzzlesPage(page, viewport) {
  await page.setViewportSize(viewport);
  await setup(page);
  await page.goto('/puzzles');
  await expect(page.locator('.puzzles-layout')).toBeVisible();
  await expect(page.locator('.puzzle-daily-note')).toBeVisible();
  await expect(page.locator('.puzzle-review')).toBeVisible();
  await expect(page.locator('.puzzle-mode-card')).toBeVisible();
}

async function readLayout(page) {
  return page.evaluate(() => {
    const rect = (selector) => {
      const element = document.querySelector(selector);
      if (!element) return null;
      const box = element.getBoundingClientRect();
      return { top: box.top, bottom: box.bottom, height: box.height };
    };
    const shell = document.querySelector('.puzzles-page-shell');
    const info = document.querySelector('.puzzle-info-panel');
    return {
      viewportHeight: window.innerHeight,
      shell: {
        clientHeight: shell.clientHeight,
        scrollHeight: shell.scrollHeight,
        scrollTop: shell.scrollTop,
        overflowY: getComputedStyle(shell).overflowY,
      },
      info: {
        clientHeight: info.clientHeight,
        scrollHeight: info.scrollHeight,
        overflowY: getComputedStyle(info).overflowY,
        scrollbarWidth: getComputedStyle(info).scrollbarWidth,
      },
      layout: rect('.puzzles-layout'),
      board: rect('.puzzle-board-wrapper'),
      controls: rect('.puzzle-controls'),
      chat: rect('.puzzle-chat-section'),
      footer: rect('.puzzles-page-shell > .site-footer'),
      documentScrollHeight: document.documentElement.scrollHeight,
    };
  });
}

test('desktop puzzles page fits the viewport without page scrolling', async ({ page }) => {
  for (const viewport of [
    { width: 1920, height: 1080 },
    { width: 1600, height: 900 },
    { width: 1536, height: 864 },
  ]) {
    await openFullPuzzlesPage(page, viewport);
    const layout = await readLayout(page);

    expect(layout.shell.overflowY).toBe('hidden');
    expect(layout.shell.scrollHeight).toBeLessThanOrEqual(layout.shell.clientHeight + 1);
    expect(layout.shell.scrollTop).toBe(0);
    expect(layout.documentScrollHeight).toBeLessThanOrEqual(layout.viewportHeight + 1);

    expect(layout.footer.bottom).toBeLessThanOrEqual(layout.viewportHeight + 1);
    expect(layout.layout.bottom).toBeLessThanOrEqual(layout.footer.top + 1);
    expect(layout.board.bottom).toBeLessThanOrEqual(layout.controls.top + 1);
    expect(layout.controls.bottom).toBeLessThanOrEqual(layout.footer.top + 1);
    expect(layout.chat.bottom).toBeLessThanOrEqual(layout.footer.top + 1);
    expect(layout.info.overflowY).toBe('auto');
  }
});

test('desktop puzzles info panel scrolls internally instead of the page', async ({ page }) => {
  await openFullPuzzlesPage(page, { width: 1536, height: 800 });
  const layout = await readLayout(page);
  expect(layout.shell.overflowY).toBe('hidden');
  expect(layout.shell.scrollHeight).toBeLessThanOrEqual(layout.shell.clientHeight + 1);
  expect(layout.footer.bottom).toBeLessThanOrEqual(layout.viewportHeight + 1);
  expect(layout.info.scrollHeight).toBeGreaterThan(layout.info.clientHeight);
  expect(layout.info.scrollbarWidth).not.toBe('none');

  const scrollResult = await page.evaluate(() => {
    const info = document.querySelector('.puzzle-info-panel');
    info.scrollTop = info.scrollHeight;
    const panel = info.getBoundingClientRect();
    const last = info.lastElementChild.getBoundingClientRect();
    return {
      scrollTop: info.scrollTop,
      maxScroll: info.scrollHeight - info.clientHeight,
      lastBottom: last.bottom,
      panelBottom: panel.bottom,
      shellScrollTop: document.querySelector('.puzzles-page-shell').scrollTop,
      windowScrollY: window.scrollY,
    };
  });
  expect(scrollResult.scrollTop).toBeGreaterThan(0);
  expect(scrollResult.scrollTop).toBeLessThanOrEqual(scrollResult.maxScroll + 1);
  expect(scrollResult.lastBottom).toBeLessThanOrEqual(scrollResult.panelBottom + 1);
  expect(scrollResult.shellScrollTop).toBe(0);
  expect(scrollResult.windowScrollY).toBe(0);
});

test('narrow desktop and mobile keep fallback scrolling for the puzzles page', async ({ page }) => {
  await openFullPuzzlesPage(page, { width: 1440, height: 900 });
  const desktop = await readLayout(page);
  expect(desktop.board.top).toBeGreaterThanOrEqual(0);
  expect(desktop.board.bottom).toBeLessThan(desktop.viewportHeight);
  expect(desktop.shell.overflowY).toBe('auto');
  expect(desktop.shell.scrollHeight).toBeGreaterThan(desktop.shell.clientHeight);
  expect(desktop.info.overflowY).toBe('visible');

  const desktopScrolled = await page.evaluate(() => {
    const shell = document.querySelector('.puzzles-page-shell');
    shell.scrollTop = shell.scrollHeight;
    const footer = document.querySelector('.puzzles-page-shell > .site-footer').getBoundingClientRect();
    return { scrollTop: shell.scrollTop, footerBottom: footer.bottom, viewportHeight: window.innerHeight };
  });
  expect(desktopScrolled.scrollTop).toBeGreaterThan(0);
  expect(desktopScrolled.footerBottom).toBeLessThanOrEqual(desktopScrolled.viewportHeight + 1);

  await openFullPuzzlesPage(page, { width: 390, height: 844 });
  const mobile = await readLayout(page);
  expect(mobile.board.top).toBeGreaterThanOrEqual(0);
  expect(mobile.controls.bottom).toBeLessThan(mobile.viewportHeight - 60);
  expect(mobile.shell.overflowY).toBe('visible');
  expect(mobile.info.overflowY).toBe('visible');
  expect(mobile.documentScrollHeight).toBeGreaterThan(mobile.viewportHeight);

  const mobileScrolled = await page.evaluate(() => {
    window.scrollTo(0, document.documentElement.scrollHeight);
    const footer = document.querySelector('.puzzles-page-shell > .site-footer').getBoundingClientRect();
    return { scrollY: window.scrollY, footerBottom: footer.bottom, viewportHeight: window.innerHeight };
  });
  expect(mobileScrolled.scrollY).toBeGreaterThan(0);
  expect(mobileScrolled.footerBottom).toBeLessThanOrEqual(mobileScrolled.viewportHeight + 1);
});
