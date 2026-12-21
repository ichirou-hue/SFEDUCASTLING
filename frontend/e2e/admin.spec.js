import { test, expect } from '@playwright/test';

const ADMIN_USER = {
  id: 1,
  login: 'admin',
  role: 'admin',
  is_admin: true,
  elo: 1900,
  skill_band: 3,
  onboarding_completed: true,
  created_at: '2026-01-05T10:00:00Z',
  gigacoins: 120,
  chess_accounts: [
    { platform: 'lichess', username: 'admin_li', rating: 1850, rating_type: 'blitz' },
  ],
};

const LEARNER = {
  id: 2,
  login: 'learner1',
  role: 'learner',
  is_admin: false,
  elo: 1200,
  skill_band: 1,
  created_at: '2026-03-10T10:00:00Z',
  chess_accounts: [
    { platform: 'chesscom', username: 'learner_cc', rating: 2100, rating_type: 'rapid' },
    { platform: 'lichess', username: 'learner_li', rating: 1500, rating_type: 'blitz' },
  ],
};

const NO_EXTERNAL = {
  id: 3,
  login: 'puzzle_only',
  role: 'learner',
  is_admin: false,
  elo: 1700,
  skill_band: 2,
  created_at: '2026-03-12T10:00:00Z',
  chess_accounts: [],
};

const SITE_DOCUMENT_SLOTS = [
  {
    slot: 'terms',
    label: 'Условия использования',
    default_filename: '03_Uslovia_ispolzovaniya.pdf',
    url: '/api/legal-documents/terms',
    is_custom: false,
    document: null,
  },
  {
    slot: 'privacy',
    label: 'Политика конфиденциальности',
    default_filename: '01_Politika_konfidentsialnosti.pdf',
    url: '/api/legal-documents/privacy',
    is_custom: false,
    document: null,
  },
  {
    slot: 'consent',
    label: 'Согласие на обработку персональных данных',
    default_filename: '02_Soglasie_na_obrabotku_PD.pdf',
    url: '/api/legal-documents/consent',
    is_custom: false,
    document: null,
  },
];

function analyticsFixture() {
  const months = ['2026-01', '2026-02', '2026-03'].map((month, index) => ({
    month,
    active_users: 4 + index,
    players_with_games: 2 + index,
    new_users: 1,
    total_users: 10 + index,
    saved_games: 3 + index,
    pvp_games: 1,
  }));
  return {
    period: { from: '2026-01', to: '2026-03', months: 3 },
    totals: {
      users: 12,
      new_users: 3,
      active_users_this_month: 6,
      players_this_month: 4,
      saved_games: 12,
    },
    months,
    game_modes: [{ name: 'Против Maia3', count: 9 }],
    pvp: { games: 3, players: 2, draws: 0, top_players: [] },
    definitions: {},
  };
}

function databaseFixture(days) {
  const dates = Array.from({ length: Math.min(days, 3) }, (_, i) => `2026-03-${String(i + 1).padStart(2, '0')}`);
  return {
    generated_at: '2026-03-03T12:00:00Z',
    totals: { table_rows: 100, tables: 20, users: 12, games: 7, puzzles: 500, training_tasks: 14 },
    storage: { engine: 'sqlite', size_bytes: 204800, note: '' },
    catalog: [],
    breakdowns: {
      users_by_role: [{ key: 'admin', label: 'Администраторы', count: 1 }],
      games_by_engine: [{ key: 'maia3', label: 'Против Maia3', count: 5 }],
      tasks_by_type: [{ key: 'make_move', label: 'Сделать ход', count: 4 }],
    },
    dynamics: {
      from: '2026-03-01',
      to: '2026-03-03',
      days,
      dates,
      metrics: [{ key: 'games', label: 'Сохранённые партии', total: 2, values: [1, 1, 0] }],
    },
    checks: [],
    groups: [],
  };
}

function auditFixture() {
  return {
    items: [
      {
        id: 10,
        created_at: '2026-03-03T10:00:00Z',
        category: 'admin',
        category_label: 'Администрирование',
        event_type: 'admin.role_changed',
        event_label: 'Смена роли',
        actor_user_id: 1,
        actor_login: 'admin',
        target_user_id: 2,
        target_login: 'learner1',
        summary: 'Роль пользователя learner1: learner → admin',
        meta: {},
      },
    ],
    pagination: { total: 1, limit: 25, offset: 0, has_more: false },
    filters: {
      categories: [{ key: 'admin', label: 'Администрирование' }],
      event_types: [{ key: 'admin.role_changed', label: 'Смена роли', category: 'admin' }],
    },
    retention_days: 90,
  };
}

function appLogsFixture() {
  return {
    available: true,
    items: [
      {
        created_at: '2026-03-03T10:00:00Z',
        level: 'ERROR',
        logger: 'backend.app',
        message: 'Ошибка соединения',
        details: 'Traceback...',
      },
    ],
    pagination: { total: 1, limit: 50, offset: 0, has_more: false },
  };
}

function aiFixture() {
  return {
    summary: {
      total: 2,
      components_with_errors: 1,
      last_24h: 1,
      last_error_at: '2026-03-03T10:00:00Z',
      by_component: [{ component: 'chat', label: 'Чат', count: 2, last_error_at: '2026-03-03T10:00:00Z' }],
      by_provider: [{ provider: 'gigachess', label: 'Gigachess', count: 2, last_error_at: '2026-03-03T10:00:00Z' }],
      by_category: [{ category: 'timeout', label: 'Таймаут', count: 2, last_error_at: '2026-03-03T10:00:00Z' }],
      by_http_status: [{ http_status: 504, label: 'HTTP 504 · Ошибка сервера', count: 2, last_error_at: '2026-03-03T10:00:00Z' }],
    },
    modules: [
      { key: 'maia3', label: 'Maia3', configured: true, loaded: false, model: 'maia3', note: 'Движок' },
    ],
    errors: [
      {
        id: 1,
        created_at: '2026-03-03T10:00:00Z',
        component: 'chat',
        component_label: 'Чат',
        provider: 'gigachess',
        provider_label: 'Gigachess',
        category: 'timeout',
        category_label: 'Таймаут',
        http_status: 504,
        http_status_label: 'HTTP 504 · Ошибка сервера',
        error_type: 'TimeoutError',
        message: 'Таймаут ответа LLM',
        endpoint: '/api/chat',
        user_id: 2,
        user_login: 'learner1',
        user_nickname: null,
        request_id: 'req-1',
        meta: {},
      },
    ],
    pagination: { total: 1, limit: 25, offset: 0, has_more: false },
    retention_days: 30,
  };
}

async function mockAdminApi(page, { siteDocuments = SITE_DOCUMENT_SLOTS } = {}) {
  const requests = [];
  let uploads = 0;

  await page.route('**/api/**', async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const path = url.pathname;
    requests.push({ method: request.method(), path, query: Object.fromEntries(url.searchParams) });

    const json = (payload, status = 200) =>
      route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(payload) });

    if (path === '/api/auth/me') return json({ user: ADMIN_USER });
    if (path === '/api/auth/activity') return json({ ok: true });
    if (path === '/api/admin/users' && request.method() === 'GET') return json({ users: [ADMIN_USER, LEARNER, NO_EXTERNAL] });
    if (path === '/api/admin/users/2') return json({ user: LEARNER });
    if (path === '/api/admin/users/2/stats') {
      return json({
        user: LEARNER,
        training: {
          modules: { completed: 1, total: 5, percent: 20 },
          attempts: { total: 10, correct: 7, accuracy: 70 },
          streak: 2,
        },
        learning: { accuracy: 60, solved: 3, attempted: 5, attempts: 5, correct_attempts: 3 },
        weaknesses: { weak_topics: [], strong_topics: [] },
        pvp: { games: 0, wins: 0, draws: 0, losses: 0, last_played_at: null },
      });
    }
    if (path === '/api/admin/internal-documents' && request.method() === 'GET') return json({ documents: [] });
    if (path === '/api/admin/site-documents' && request.method() === 'GET') return json({ documents: siteDocuments });
    if (/^\/api\/admin\/site-documents\//.test(path) && request.method() === 'POST') {
      uploads += 1;
      return json({ document: { id: 'doc-new', filename: 'new.pdf', size_bytes: 128, created_at: '2026-03-03T12:00:00Z' } }, 201);
    }
    if (path === '/api/admin/analytics') return json(analyticsFixture());
    if (path === '/api/admin/database') return json(databaseFixture(Number(url.searchParams.get('days') || 30)));
    if (path === '/api/admin/logs/app') return json(appLogsFixture());
    if (path === '/api/admin/logs/audit') return json(auditFixture());
    if (path === '/api/admin/ai') return json(aiFixture());

    return json({ detail: 'Not mocked' }, 404);
  });

  return { requests, uploads: () => uploads };
}

// Interceptor обновляет access заранее, если JWT истёк/без exp, - нужен валидный на вид токен.
function makeAccessToken() {
  const payload = Buffer.from(JSON.stringify({ exp: Math.floor(Date.now() / 1000) + 3600 })).toString('base64url');
  return `eyJhbGciOiJub25lIn0.${payload}.test-signature`;
}

async function seedAdminSession(page) {
  await page.addInitScript(({ user, token }) => {
    localStorage.setItem('gigachess_access', token);
    localStorage.setItem('gigachess_refresh', 'test-refresh');
    localStorage.setItem('gigachess_user', JSON.stringify(user));
    localStorage.setItem('gigachess_last_ui_activity', String(Date.now()));
  }, { user: ADMIN_USER, token: makeAccessToken() });
}

const ADMIN_SECTIONS = [
  { path: '/admin?user=2', heading: 'Пользователи', extra: 'PvP-статистика' },
  { path: '/admin/documents', heading: 'Внутренние документы', extra: 'Библиотека документов' },
  { path: '/admin/analytics', heading: 'Аналитика платформы', extra: 'Активность по месяцам' },
  { path: '/admin/database', heading: 'База данных', extra: 'Динамика за 30 дней' },
  { path: '/admin/ai', heading: 'Ошибки ИИ', extra: 'Состояние ИИ-модулей' },
  { path: '/admin/logs', heading: 'Логи', extra: 'Журнал сервера' },
];

test('admin sections render without runtime errors', async ({ page }) => {
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await seedAdminSession(page);
  await mockAdminApi(page);

  for (const section of ADMIN_SECTIONS) {
    await page.goto(section.path);
    await expect(page.getByRole('heading', { name: section.heading, exact: true })).toBeVisible();
    await expect(page.getByText(section.extra).first()).toBeVisible();
  }
  expect(errors).toEqual([]);
});

test('users table splits platform Elo and external ratings with sorting', async ({ page }, testInfo) => {
  await seedAdminSession(page);
  await mockAdminApi(page);

  await page.goto('/admin');
  await expect(page.getByRole('button', { name: /^Elo платформы/ })).toBeVisible();

  if (testInfo.project.name === "mobile") {
    // На узких экранах внешняя колонка скрыта (как и «Уровень»), как и задумано адаптивом.
    await expect(page.locator('thead th[data-col="external"]')).toBeHidden();
    await expect(page.locator('td.admin-table__cell-external').first()).toBeHidden();
    return;
  }

  await expect(page.getByRole('button', { name: /^Внешние рейтинги/ })).toBeVisible();

  const learnerRow = page.locator('tr[data-admin-user="2"]');
  await expect(learnerRow.locator('.admin-rating-chip')).toHaveCount(2);
  await expect(learnerRow).toContainText('2100');
  await expect(learnerRow).toContainText('1500');

  const rowIds = () =>
    page
      .locator('tbody tr[data-admin-user]')
      .evaluateAll((rows) => rows.map((row) => row.getAttribute('data-admin-user')));
  expect(await rowIds()).toEqual(['1', '2', '3']);

  await page.getByRole('button', { name: /^Внешние рейтинги/ }).click();
  await expect.poll(rowIds).toEqual(['2', '1', '3']);
  await page.getByRole('button', { name: /^Внешние рейтинги/ }).click();
  await expect.poll(rowIds).toEqual(['3', '1', '2']);
});

test('admin database period switch requests the chosen window', async ({ page }) => {
  await seedAdminSession(page);
  const api = await mockAdminApi(page);

  await page.goto('/admin/database');
  await expect(page.getByRole('heading', { name: 'Динамика за 30 дней' })).toBeVisible();

  await page.getByRole('button', { name: '7 дней' }).click();
  await expect(page.getByRole('heading', { name: 'Динамика за 7 дней' })).toBeVisible();
  const dbRequest = api.requests.filter((item) => item.path === '/api/admin/database').pop();
  expect(dbRequest?.query.days).toBe('7');
});

test('replacing an uploaded site PDF asks for confirmation first', async ({ page }) => {
  await seedAdminSession(page);
  const siteDocuments = SITE_DOCUMENT_SLOTS.map((item) =>
    item.slot === 'terms'
      ? {
          ...item,
          is_custom: true,
          document: {
            id: 'doc-custom',
            filename: 'custom-terms.pdf',
            size_bytes: 2048,
            created_at: '2026-03-01T10:00:00Z',
          },
        }
      : item,
  );
  const api = await mockAdminApi(page, { siteDocuments });

  await page.goto('/admin/documents');
  await expect(page.getByText('custom-terms.pdf').first()).toBeVisible();

  const input = page.locator('#admin-site-document-terms');
  const file = { name: 'new-terms.pdf', mimeType: 'application/pdf', buffer: Buffer.from('%PDF-1.4 test') };

  await input.setInputFiles(file);
  const dialog = page.getByRole('alertdialog');
  await expect(dialog).toBeVisible();
  await expect(dialog.getByRole('heading', { name: 'Заменить документ на сайте?' })).toBeVisible();
  expect(api.uploads()).toBe(0);

  await dialog.getByRole('button', { name: 'Отмена' }).click();
  await expect(dialog).toBeHidden();
  expect(api.uploads()).toBe(0);

  await input.setInputFiles(file);
  await page.getByRole('alertdialog').getByRole('button', { name: 'Заменить PDF' }).click();
  await expect(page.getByRole('alertdialog')).toBeHidden();
  expect(api.uploads()).toBe(1);
});

test('audit log tab is switchable from the keyboard', async ({ page }) => {
  await seedAdminSession(page);
  await mockAdminApi(page);

  await page.goto('/admin/logs');
  const serverTab = page.getByRole('tab', { name: 'Сервер' });
  const auditTab = page.getByRole('tab', { name: 'Действия пользователей' });
  await expect(serverTab).toHaveAttribute('aria-selected', 'true');

  await serverTab.focus();
  await page.keyboard.press('ArrowRight');
  await expect(auditTab).toHaveAttribute('aria-selected', 'true');
  await expect(auditTab).toBeFocused();
  await expect(page.getByRole('heading', { name: 'Действия пользователей', exact: true })).toBeVisible();
});
