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
    checks: [
      {
        key: 'dead_tuples',
        label: 'Мёртвые строки (VACUUM)',
        value: 12,
        severity: 'info',
        hint: 'PostgreSQL накопил мёртвые строки после UPDATE/DELETE — поможет VACUUM ANALYZE.',
      },
    ],
    groups: [
      {
        key: 'content',
        title: 'Контент и справочники',
        description: 'Учебный курс и загруженные документы.',
        tables: [
          {
            key: 'training_modules',
            label: 'Учебные модули',
            table: 'training_modules',
            count: 3,
            last_record_at: '2026-03-01T10:00:00Z',
            size_bytes: 16384,
            index_size_bytes: 8192,
          },
        ],
      },
    ],
    postgres: {
      version: '16.4',
      database: 'gigachess',
      started_at: '2026-03-01T09:00:00Z',
      connections: 3,
      max_connections: 100,
      table_bytes: 524288,
      index_bytes: 131072,
      dead_tuples: 12,
    },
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
    summary: {
      by_level: { DEBUG: 0, INFO: 3, WARNING: 2, ERROR: 1, CRITICAL: 0 },
      total: 6,
      http: {
        requests: 6,
        by_class: { '4xx': 3, '5xx': 2 },
        by_status: { 200: 1, 403: 2, 429: 1, 500: 1, 503: 1 },
        endpoints: [
          { status: 403, method: 'GET', path: '/api/admin/users', count: 2, last_at: '2026-03-03T10:00:00Z' },
          { status: 503, method: 'POST', path: '/api/maia-move', count: 1, last_at: '2026-03-03T09:50:00Z' },
          { status: 429, method: 'POST', path: '/api/auth/login', count: 1, last_at: '2026-03-03T09:40:00Z' },
        ],
        pairs: 4,
      },
    },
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

const CHAT_USERS_FIXTURE = {
  users: [
    {
      id: 2,
      login: 'learner1',
      nickname: 'learner1',
      role: 'learner',
      is_admin: false,
      messages: 3,
      last_message_at: '2026-03-03T11:05:00Z',
    },
    {
      id: 1,
      login: 'admin',
      nickname: 'admin',
      role: 'admin',
      is_admin: true,
      messages: 1,
      last_message_at: '2026-03-01T09:00:00Z',
    },
  ],
  anonymous: { messages: 2, last_message_at: '2026-03-02T08:00:00Z' },
};

const CHAT_MESSAGES_BY_USER = {
  2: [
    {
      id: 1,
      role: 'user',
      role_label: 'Пользователь',
      text: 'Как играть белым?',
      created_at: '2026-03-03T11:00:00Z',
    },
    {
      id: 2,
      role: 'assistant',
      role_label: 'Ассистент',
      text: 'Развивай фигуры и контролируй центр.',
      created_at: '2026-03-03T11:01:00Z',
    },
    {
      id: 3,
      role: 'user',
      role_label: 'Пользователь',
      text: '100% точность?',
      created_at: '2026-03-03T11:05:00Z',
    },
  ],
  1: [
    {
      id: 4,
      role: 'assistant',
      role_label: 'Ассистент',
      text: 'Привет, администратор!',
      created_at: '2026-03-01T09:00:00Z',
    },
  ],
  guest: [
    {
      id: 5,
      role: 'user',
      role_label: 'Пользователь',
      text: 'Гостевой вопрос про дебют',
      created_at: '2026-03-02T07:58:00Z',
    },
    {
      id: 6,
      role: 'assistant',
      role_label: 'Ассистент',
      text: 'Гостевой ответ про дебют',
      created_at: '2026-03-02T08:00:00Z',
    },
  ],
};

function chatHistoryFixture(user, allMessages, search = '') {
  const query = String(search || '').trim().toLowerCase();
  const messages = query
    ? allMessages.filter((message) => message.text.toLowerCase().includes(query))
    : allMessages;
  return {
    user,
    messages,
    summary: {
      total: allMessages.length,
      first_at: allMessages[0]?.created_at || null,
      last_at: allMessages[allMessages.length - 1]?.created_at || null,
    },
    pagination: { limit: 50, offset: 0, total: messages.length, has_more: false },
  };
}

function catalogsFixture() {
  return {
    catalogs: [
      {
        kind: 'puzzles',
        label: 'Паззлы (тактика)',
        filename: 'puzzles.json',
        hint: 'Массив «puzzles»: id, fen, moves (UCI через пробел), rating, themes.',
        loaded: true,
        count: 2918,
        source: 'Lichess Puzzles',
        file_exists: true,
        size_bytes: 746570,
        modified_at: '2026-03-01T10:00:00Z',
        backups: [],
        limits: { max_bytes: 32 * 1024 * 1024, accepted: 'JSON (.json)' },
      },
      {
        kind: 'openings',
        label: 'Дебюты',
        filename: 'openings.json',
        hint: 'Массив «openings»: eco, name, pgn, moves (UCI), fens.',
        loaded: true,
        count: 3810,
        source: 'lichess-org/chess-openings',
        file_exists: true,
        size_bytes: 3179842,
        modified_at: '2026-02-20T09:30:00Z',
        backups: [
          {
            filename: 'openings-20260220-093000.json',
            size_bytes: 3100000,
            modified_at: '2026-02-20T09:30:00Z',
          },
        ],
        limits: { max_bytes: 32 * 1024 * 1024, accepted: 'JSON (.json)' },
      },
    ],
  };
}

function catalogReport(kind, valid) {
  if (!valid) {
    return {
      kind,
      valid: false,
      error_count: 2,
      errors: ['#1 (p1): нелегальный ход', '#2: некорректный FEN'],
      stats: { count: 2 },
      examples: [],
    };
  }
  return {
    kind,
    valid: true,
    error_count: 0,
    errors: [],
    stats: { count: 2, min_rating: 800, max_rating: 1500, themes: 5 },
    examples: [{ id: 'p1', rating: 800, themes: ['mate'] }],
  };
}

async function mockAdminApi(page, { siteDocuments = SITE_DOCUMENT_SLOTS } = {}) {
  const requests = [];
  let uploads = 0;
  let catalogApplies = 0;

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
    if (path === '/api/admin/catalogs' && request.method() === 'GET') return json(catalogsFixture());
    if (/^\/api\/admin\/catalogs\/[^/]+\/validate$/.test(path) && request.method() === 'POST') {
      const kind = path.split('/')[4];
      const body = request.postDataBuffer()?.toString('utf8') || '';
      const valid = !body.includes('INVALID_MARKER');
      const label = kind === 'puzzles' ? 'Паззлы (тактика)' : 'Дебюты';
      return json({ kind, label, report: catalogReport(kind, valid) });
    }
    if (/^\/api\/admin\/catalogs\/[^/]+$/.test(path) && request.method() === 'POST') {
      catalogApplies += 1;
      const kind = path.split('/')[4];
      return json({
        catalog: catalogsFixture().catalogs.find((item) => item.kind === kind),
        report: catalogReport(kind, true),
        backup: `${kind}-20260303-120000.json`,
        uploaded_filename: `${kind}.json`,
      });
    }
    if (/^\/api\/admin\/catalogs\/[^/]+\/download$/.test(path) && request.method() === 'GET') {
      return route.fulfill({ status: 200, contentType: 'application/json', body: '{"puzzles":[]}' });
    }
    if (path === '/api/admin/logs/app') return json(appLogsFixture());
    if (path === '/api/admin/logs/audit') return json(auditFixture());
    if (path === '/api/admin/ai') return json(aiFixture());
    if (path === '/api/admin/chat/users') return json(CHAT_USERS_FIXTURE);
    if (path === '/api/admin/chat/anonymous') {
      return json(chatHistoryFixture(null, CHAT_MESSAGES_BY_USER.guest, url.searchParams.get('search') || ''));
    }
    if (path === '/api/admin/chat/anonymous/export') {
      return route.fulfill({
        status: 200,
        contentType: 'text/csv; charset=utf-8',
        body: '\ufeffID;Время (UTC);Роль;Сообщение\r\n5;2026-03-02T07:58:00+00:00;Пользователь;Гостевой вопрос\r\n',
      });
    }
    const chatMatch = path.match(/^\/api\/admin\/users\/(\d+)\/chat$/);
    if (chatMatch) {
      const userId = chatMatch[1];
      const user = userId === '2' ? LEARNER : userId === '1' ? ADMIN_USER : null;
      const messages = CHAT_MESSAGES_BY_USER[userId] || [];
      return json(chatHistoryFixture(user, messages, url.searchParams.get('search') || ''));
    }
    const chatExportMatch = path.match(/^\/api\/admin\/users\/(\d+)\/chat\/export$/);
    if (chatExportMatch) {
      return route.fulfill({
        status: 200,
        contentType: 'text/csv; charset=utf-8',
        body: '\ufeffID;Время (UTC);Роль;Сообщение\r\n1;2026-03-03T11:00:00+00:00;Пользователь;Тест\r\n',
      });
    }

    return json({ detail: 'Not mocked' }, 404);
  });

  return { requests, uploads: () => uploads, catalogApplies: () => catalogApplies };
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
  { path: '/admin/chats', heading: 'Чаты с ИИ', extra: 'Кому писали' },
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

test('admin footer spans full width and page does not scroll body past the bottom', async ({ page }, testInfo) => {
  await seedAdminSession(page);
  await mockAdminApi(page);

  await page.goto('/admin/database');
  await expect(page.getByRole('heading', { name: 'Динамика за 30 дней' })).toBeVisible();

  if (testInfo.project.name === 'desktop') {
    const geometry = await page.evaluate(() => {
      const footer = document.querySelector('.site-footer').getBoundingClientRect();
      return {
        innerWidth: window.innerWidth,
        innerHeight: window.innerHeight,
        footerLeft: footer.left,
        footerRight: footer.right,
        docHeight: document.documentElement.scrollHeight,
      };
    });
    expect(geometry.docHeight).toBeLessThanOrEqual(geometry.innerHeight);
    expect(Math.round(geometry.footerLeft)).toBe(0);
    expect(Math.round(geometry.footerRight)).toBe(geometry.innerWidth);

    // Прокрутка до самого низа и попытка крутить дальше не должна уводить body.
    await page.evaluate(() => {
      const admin = document.querySelector('.admin-page');
      admin.scrollTop = admin.scrollHeight;
    });
    await page.mouse.move(geometry.innerWidth / 2, geometry.innerHeight / 2);
    await page.mouse.wheel(0, 1200);
    await page.waitForTimeout(200);
    expect(await page.evaluate(() => window.scrollY)).toBe(0);

    // На длинной вкладке «Пользователи» перед футером остаётся зазор.
    await page.goto('/admin?user=2');
    await expect(page.locator('.admin-detail-grid')).toBeVisible();
    const gap = await page.evaluate(() => {
      const detail = document.querySelector('.admin-detail-zone').getBoundingClientRect();
      const footer = document.querySelector('.site-footer').getBoundingClientRect();
      return footer.top - detail.bottom;
    });
    expect(gap).toBeGreaterThanOrEqual(18);
  }

  // Кнопка обновления одна и живёт в строке заголовка слотов сайта.
  await page.goto('/admin/documents');
  await expect(page.getByRole('button', { name: 'Обновить список' })).toHaveCount(1);
  await expect(page.getByRole('region', { name: 'Документы на сайте (футер)' })).toBeVisible();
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

test('database panel shows PostgreSQL stats and per-table sizes', async ({ page }) => {
  await seedAdminSession(page);
  await mockAdminApi(page);

  await page.goto('/admin/database');
  const card = page.locator('.db-postgres');
  await expect(card).toBeVisible();
  await expect(card).toContainText('gigachess');
  await expect(card).toContainText('версия 16.4');
  await expect(card).toContainText('3 из 100');
  await expect(card).toContainText('512 КБ');
  await expect(card).toContainText('128 КБ');

  const table = page.locator('.db-table');
  await expect(table.getByRole('columnheader', { name: 'Размер' })).toBeVisible();
  const row = table.locator('tbody tr').first();
  await expect(row).toContainText('Учебные модули');
  const sizeCell = row.locator('.db-table__size');
  await expect(sizeCell).toContainText('16 КБ');
  await expect(sizeCell).toHaveAttribute('title', 'Индексы: 8.0 КБ');

  await expect(page.locator('.db-checks')).toContainText('Мёртвые строки (VACUUM)');
  await expect(page.locator('.db-checks')).toContainText('12');
});

test('catalogs live in database panel and validate JSON before applying', async ({ page }) => {
  await seedAdminSession(page);
  const api = await mockAdminApi(page);

  await page.goto('/admin/database');
  await expect(page.getByRole('heading', { name: 'Справочники вне БД' })).toBeVisible();
  await expect(page.getByRole('link', { name: 'Справочники', exact: true })).toHaveCount(0);
  await expect(page.getByText('Паззлы (тактика)')).toBeVisible();
  await expect(page.getByText('openings-20260220-093000.json')).toBeVisible();

  const puzzleInput = page.locator('#admin-catalog-puzzles');
  const validFile = {
    name: 'puzzles.json',
    mimeType: 'application/json',
    buffer: Buffer.from(JSON.stringify({ puzzles: [] })),
  };

  await puzzleInput.setInputFiles(validFile);
  const dialog = page.getByRole('alertdialog');
  await expect(dialog).toBeVisible();
  await expect(dialog).toContainText('Проверка пройдена: 2 записи.');
  await expect(dialog).toContainText('p1 · 800 · mate');
  expect(api.catalogApplies()).toBe(0);

  await dialog.getByRole('button', { name: 'Отмена' }).click();
  await expect(dialog).toBeHidden();
  expect(api.catalogApplies()).toBe(0);

  await puzzleInput.setInputFiles(validFile);
  await page.getByRole('alertdialog').getByRole('button', { name: 'Применить' }).click();
  await expect(page.getByRole('alertdialog')).toBeHidden();
  expect(api.catalogApplies()).toBe(1);

  const invalidFile = {
    name: 'bad.json',
    mimeType: 'application/json',
    buffer: Buffer.from('INVALID_MARKER'),
  };
  await puzzleInput.setInputFiles(invalidFile);
  const invalidDialog = page.getByRole('alertdialog');
  await expect(invalidDialog).toBeVisible();
  await expect(invalidDialog).toContainText('Файл не будет применён: найдено ошибок — 2.');
  await expect(invalidDialog.getByRole('button', { name: 'Применить' })).toHaveCount(0);
  await invalidDialog.getByRole('button', { name: 'Закрыть', exact: true }).click();
  await expect(invalidDialog).toBeHidden();
  expect(api.catalogApplies()).toBe(1);
});

test('legacy catalogs URL redirects to the database panel', async ({ page }) => {
  await seedAdminSession(page);
  await mockAdminApi(page);

  await page.goto('/admin/catalogs');
  await expect(page).toHaveURL(/\/admin\/database$/);
  await expect(page.getByRole('heading', { name: 'База данных', exact: true })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Справочники вне БД' })).toBeVisible();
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

test('documents initial load error shows retryable warning instead of empty data', async ({ page }) => {
  await seedAdminSession(page);
  await mockAdminApi(page);
  await page.route('**/api/admin/internal-documents', (route) =>
    route.fulfill({
      status: 500,
      contentType: 'application/json',
      body: JSON.stringify({ detail: 'Сервис документов временно недоступен' }),
    }),
  );

  await page.goto('/admin/documents');
  const warning = page.locator('.admin-documents__warning');
  await expect(warning).toBeVisible();
  await expect(warning).toContainText('Сервис документов временно недоступен');
  await expect(page.getByText('Библиотека не загружена')).toBeVisible();
  await expect(page.locator('.admin-documents__site-card')).toHaveCount(3);
  await expect(page.getByText('Документы сайта не загружены')).toHaveCount(0);
  await expect(page.getByText('Документов пока нет')).toHaveCount(0);

  await page.unroute('**/api/admin/internal-documents');
  await warning.getByRole('button', { name: 'Повторить' }).click();
  await expect(warning).toHaveCount(0);
  await expect(page.getByText('Документов пока нет')).toBeVisible();

  // Обратный частичный сбой обновления: кэшированные слоты остаются на месте.
  await page.route('**/api/admin/site-documents', (route) =>
    route.fulfill({
      status: 500,
      contentType: 'application/json',
      body: JSON.stringify({ detail: 'Слоты недоступны' }),
    }),
  );
  await page.getByRole('button', { name: 'Обновить список' }).click();
  await expect(page.locator('.admin-documents__warning')).toContainText('Слоты недоступны');
  await expect(page.locator('.admin-documents__site-card')).toHaveCount(3);
  await expect(page.getByText('Документов пока нет')).toBeVisible();
  await expect(page.getByText('В библиотеке: 0 файлов')).toBeVisible();

  // Первичная загрузка: библиотека успешна и пуста, слоты упали.
  await page.reload();
  await expect(page.locator('.admin-documents__warning')).toContainText('Слоты недоступны');
  await expect(page.getByText('Документы сайта не загружены')).toBeVisible();
  await expect(page.getByText('В библиотеке: 0 файлов')).toBeVisible();
  await expect(page.getByText('Слотов на сайте: 3')).toHaveCount(0);
});

test('server log summary blocks show counts and filter by level', async ({ page }) => {
  await seedAdminSession(page);
  const api = await mockAdminApi(page);

  await page.goto('/admin/logs');
  const summary = page.locator('.logs-summary');
  await expect(summary).toBeVisible();
  await expect(summary.locator('.logs-summary__card--total')).toContainText('6');
  await expect(summary.locator('.logs-summary__card--info')).toContainText('3');
  await expect(summary.locator('.logs-summary__card--warning')).toContainText('2');
  await expect(summary.locator('.logs-summary__card--error')).toContainText('1');
  await expect(summary.locator('.logs-summary__card--critical')).toContainText('0');
  await expect(summary.locator('.logs-summary__card--total')).toHaveAttribute('aria-pressed', 'true');

  const errorCard = summary.locator('.logs-summary__card--error');
  await errorCard.click();
  await expect(errorCard).toHaveAttribute('aria-pressed', 'true');
  await expect(summary.locator('.logs-summary__card--total')).toHaveAttribute('aria-pressed', 'false');
  await expect
    .poll(() => api.requests.filter((item) => item.path === '/api/admin/logs/app').pop()?.query.level)
    .toBe('ERROR');

  await errorCard.click();
  await expect(errorCard).toHaveAttribute('aria-pressed', 'false');
  await expect(summary.locator('.logs-summary__card--total')).toHaveAttribute('aria-pressed', 'true');
  await expect
    .poll(() => api.requests.filter((item) => item.path === '/api/admin/logs/app').pop()?.query.level)
    .toBeUndefined();
});

test('server HTTP summary shows error classes, endpoints and filters search', async ({ page }) => {
  await seedAdminSession(page);
  const api = await mockAdminApi(page);

  await page.goto('/admin/logs');
  const card = page.locator('.logs-http');
  await expect(card).toBeVisible();
  const chips = card.locator('.logs-http__chips');
  await expect(chips).toContainText('запросов: 6');
  await expect(chips).toContainText('4xx: 3');
  await expect(chips).toContainText('5xx: 2');
  await expect(card).toContainText('И ещё 1 пара «код + эндпоинт».');

  const rows = card.locator('.logs-http__row');
  await expect(rows).toHaveCount(3);
  const topRow = rows.first();
  await expect(topRow).toContainText('403');
  await expect(topRow).toContainText('GET /api/admin/users');
  await expect(topRow).toContainText('×2');

  const searchInput = page.locator('.logs-toolbar .logs-input');
  await topRow.click();
  await expect(topRow).toHaveAttribute('aria-pressed', 'true');
  await expect(searchInput).toHaveValue('/api/admin/users');
  await expect
    .poll(() => api.requests.filter((item) => item.path === '/api/admin/logs/app').pop()?.query.q)
    .toBe('/api/admin/users');

  await topRow.click();
  await expect(topRow).toHaveAttribute('aria-pressed', 'false');
  await expect(searchInput).toHaveValue('');
  await expect
    .poll(() => api.requests.filter((item) => item.path === '/api/admin/logs/app').pop()?.query.q)
    .toBeUndefined();
});

test('server log rows expand inline and empty search resets filters', async ({ page }) => {
  await seedAdminSession(page);
  const api = await mockAdminApi(page);
  await page.route('**/api/admin/logs/app*', async (route) => {
    const url = new URL(route.request().url());
    if (url.searchParams.get('q') === 'zzzz') {
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ ...appLogsFixture(), items: [] }),
      });
    }
    return route.fallback();
  });

  await page.goto('/admin/logs');
  const toggle = page.getByRole('button', { name: /^Раскрыть запись:/ }).first();
  await toggle.click();
  await expect(page.locator('.log-row.is-open')).toHaveCount(1);
  await expect(page.locator('.detail-row')).toContainText('Traceback...');

  const searchInput = page.locator('.logs-toolbar .logs-input');
  await searchInput.fill('zzzz');
  const empty = page.locator('.logs-empty');
  await expect(empty).toContainText('По выбранным фильтрам записей нет');
  await empty.getByRole('button', { name: 'Сбросить фильтры' }).click();
  await expect(searchInput).toHaveValue('');
  await expect(empty).toHaveCount(0);
  await expect(page.locator('.log-row')).toHaveCount(1);
  await expect
    .poll(() => api.requests.filter((item) => item.path === '/api/admin/logs/app').pop()?.query.q)
    .toBeUndefined();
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

test('chat history tab shows users, thread, search and exports CSV', async ({ page }) => {
  await seedAdminSession(page);
  const api = await mockAdminApi(page);

  await page.goto('/admin/chats');
  await expect(page.getByRole('heading', { name: 'Чаты с ИИ', exact: true })).toBeVisible();
  await expect(page.locator('.chats-users .chats-user')).toHaveCount(3);
  await expect(page.getByText('Выберите пользователя слева')).toBeVisible();

  await page.locator('.chats-user', { hasText: 'learner1' }).click();
  await expect(page).toHaveURL(/\/admin\/chats\?user=2$/);
  await expect(page.locator('.chats-message')).toHaveCount(3);
  await expect(page.locator('.chats-message--user').first()).toContainText('Как играть белым?');
  await expect(page.locator('.chats-message--assistant')).toContainText('Развивай фигуры');
  await expect(page.locator('.chats-found')).toContainText('Показано: 3 из 3');

  const searchInput = page.getByLabel('Поиск по тексту сообщений');
  await searchInput.fill('100%');
  await expect
    .poll(() => api.requests.filter((item) => item.path === '/api/admin/users/2/chat').pop()?.query.search)
    .toBe('100%');
  await expect(page.locator('.chats-message')).toHaveCount(1);
  await expect(page.locator('.chats-message')).toContainText('100% точность?');

  const downloadPromise = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Экспорт CSV' }).click();
  const download = await downloadPromise;
  expect(download.suggestedFilename()).toMatch(/^chat-learner1-\d{4}-\d{2}-\d{2}\.csv$/);
  await expect
    .poll(() => api.requests.filter((item) => item.path === '/api/admin/users/2/chat/export').pop()?.query.search)
    .toBe('100%');

  await page.locator('.chats-user', { hasText: 'Анонимные' }).click();
  await expect(page).toHaveURL(/\/admin\/chats\?user=guest$/);
  await expect(page.locator('.chats-message')).toHaveCount(2);
  await expect(page.locator('.chats-message').first()).toContainText('Гостевой вопрос');
});

test('user card link opens chat history for that user', async ({ page }) => {
  await seedAdminSession(page);
  await mockAdminApi(page);

  await page.goto('/admin?user=2');
  const link = page.getByRole('link', { name: 'История чата с ИИ' });
  await expect(link).toBeVisible();
  await link.click();
  await expect(page).toHaveURL(/\/admin\/chats\?user=2$/);
  await expect(page.locator('.chats-message').first()).toContainText('Как играть белым?');
});
