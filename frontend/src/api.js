import axios from "axios";
import { datasetPayload } from "./datasetPayload.js";

const api = axios.create({ baseURL: "" });

// === Auth: хранение токенов (задача 64) ===

const TOKEN_KEY = "gigachess_access";
const REFRESH_KEY = "gigachess_refresh";
const USER_KEY = "gigachess_user";
export const IDLE_LAST_ACTIVE_KEY = "gigachess_last_ui_activity";
export const AUTH_EXPIRED_EVENT = "sfedu-auth-expired";

export function getAccessToken() {
  return localStorage.getItem(TOKEN_KEY);
}

export function getStoredUser() {
  try {
    const raw = localStorage.getItem(USER_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

/** Use the shared Axios client so PvP requests inherit token refresh and error handling. */
export async function requestPvpApi(method, path, body) {
  try {
    const response = await api.request({ method, url: path, data: body });
    return response.data;
  } catch (error) {
    throw new Error(error?.response?.data?.detail || error?.message || "Ошибка PvP API");
  }
}

function announceGigacoinReward(data) {
  if (typeof window === "undefined" || !data) return;
  const balance = Number(data.gigacoins_balance);
  const amount = Number(data.gigacoins_earned || 0);
  if (amount !== 0) {
    window.dispatchEvent(new CustomEvent("sfedu-gigacoins-earned", {
      detail: { amount, balance: Number.isFinite(balance) ? balance : null },
    }));
  }
}

export async function fetchCurrentUser() {
  const { data } = await api.get("/api/auth/me");
  // A request may complete after logout: never restore an old profile.
  if (!getAccessToken()) return null;
  const user = data?.user ?? data;
  if (user) {
    localStorage.setItem(USER_KEY, JSON.stringify(user));
  }
  return user;
}

export async function uploadAvatar(file) {
  const form = new FormData();
  form.append("file", file);
  const { data } = await api.post("/api/avatars/me", form);
  if (data?.user) {
    localStorage.setItem(USER_KEY, JSON.stringify(data.user));
  }
  return data?.user;
}

export async function deleteAvatar() {
  const { data } = await api.delete("/api/avatars/me");
  if (data?.user) {
    localStorage.setItem(USER_KEY, JSON.stringify(data.user));
  }
  return data?.user;
}

function saveAuth(data, { newLogin = false } = {}) {
  localStorage.setItem(TOKEN_KEY, data.access_token);
  localStorage.setItem(REFRESH_KEY, data.refresh_token);
  localStorage.setItem(USER_KEY, JSON.stringify(data.user));
  // Refresh does NOT count as UI activity: only login/register sets the start.
  if (newLogin) localStorage.setItem(IDLE_LAST_ACTIVE_KEY, String(Date.now()));
  api.defaults.headers.common["Authorization"] = `Bearer ${data.access_token}`;
  return data.user;
}

export function clearAuth() {
  [TOKEN_KEY, REFRESH_KEY, USER_KEY, IDLE_LAST_ACTIVE_KEY].forEach((k) => localStorage.removeItem(k));
  delete api.defaults.headers.common["Authorization"];
}

function getRefreshToken() {
  return localStorage.getItem(REFRESH_KEY);
}

function refreshWasRejected(error) {
  const status = error?.response?.status;
  return status === 401 || status === 403;
}

export function requireLogin(reason = "session_expired") {
  clearAuth();
  if (typeof window !== "undefined") {
    window.dispatchEvent(
      new CustomEvent(AUTH_EXPIRED_EVENT, { detail: { reason } }),
    );
  }
}

export function localIdleTimeoutSeconds(user = getStoredUser()) {
  const configured = Number(user?.idle_timeout_seconds);
  if (Number.isFinite(configured) && configured > 0) return configured;
  return user?.role === "admin" || user?.is_admin === true ? 15 * 60 : 60 * 60;
}

export function clientIdleExpired(user = getStoredUser()) {
  if (!getAccessToken()) return false;
  const last = Number(localStorage.getItem(IDLE_LAST_ACTIVE_KEY));
  if (!Number.isFinite(last) || last <= 0) return true;
  return Date.now() - last >= localIdleTimeoutSeconds(user) * 1000;
}

export async function sendUserActivity() {
  // Only called by the real input-event handlers in useSessionIdle.js.
  const { data } = await api.post("/api/auth/activity", {});
  return data;
}

function authRequestMustNotAutoRefresh(url = "") {
  const value = String(url);
  return [
    "/api/auth/login",
    "/api/auth/register",
    "/api/auth/refresh",
    "/api/auth/logout",
  ].some((path) => value.startsWith(path));
}

function accessTokenExpiresSoon(token, skewSeconds = 60) {
  if (!token) return true;
  try {
    const base64 = token.split(".")[1].replace(/-/g, "+").replace(/_/g, "/");
    const padded = base64.padEnd(Math.ceil(base64.length / 4) * 4, "=");
    const payload = JSON.parse(atob(padded));
    if (!payload.exp) return true;
    return payload.exp * 1000 <= Date.now() + skewSeconds * 1000;
  } catch {
    return true;
  }
}

// Одна общая refresh-операция на все параллельные запросы этой вкладки.
let refreshing = null;
async function refreshSession() {
  if (clientIdleExpired()) throw new Error("Сессия истекла из-за неактивности");
  const initialToken = getRefreshToken();
  if (!initialToken) throw new Error("Refresh token is missing");

  if (!refreshing) {
    const perform = async () => {
      // Browser Web Locks coordinate refresh across tabs sharing localStorage.
      const currentToken = getRefreshToken();
      if (!currentToken || clientIdleExpired()) {
        throw new Error("Сессия завершена");
      }
      if (currentToken !== initialToken && !accessTokenExpiresSoon(getAccessToken())) {
        return { access_token: getAccessToken() };
      }
      const { data } = await axios.post("/api/auth/refresh", { refresh_token: currentToken });
      // Never restore credentials after another tab has logged out/rotated.
      if (getRefreshToken() !== currentToken) {
        if (getRefreshToken() && !accessTokenExpiresSoon(getAccessToken())) {
          return { access_token: getAccessToken() };
        }
        throw new Error("Сессия изменилась во время обновления токенов");
      }
      if (clientIdleExpired()) throw new Error("Сессия истекла из-за неактивности");
      saveAuth(data);
      return data;
    };
    const locks = typeof navigator !== "undefined" ? navigator.locks : null;
    refreshing = (locks?.request
      ? locks.request("gigachess-refresh", { mode: "exclusive" }, perform)
      : perform()
    ).finally(() => { refreshing = null; });
  }
  return refreshing;
}

// Подставляем сохранённый access-token сразу после загрузки приложения.
if (getAccessToken()) {
  api.defaults.headers.common["Authorization"] = `Bearer ${getAccessToken()}`;
}

// Если access-token уже истёк или истечёт в ближайшую минуту, обновляем его
// ДО запроса. Так пользователь не замечает истечение короткого JWT.
api.interceptors.request.use(async (config) => {
  if (authRequestMustNotAutoRefresh(config.url)) return config;
  if (clientIdleExpired()) {
    requireLogin("idle_timeout");
    throw new Error("Сессия истекла из-за неактивности");
  }

  const accessToken = getAccessToken();
  const refreshToken = getRefreshToken();

  if (refreshToken && accessTokenExpiresSoon(accessToken)) {
    try {
      const data = await refreshSession();
      config.headers = config.headers || {};
      config.headers["Authorization"] = `Bearer ${data.access_token}`;
      return config;
    } catch (error) {
      // Только 401/403 от refresh означает, что сессия действительно закончилась.
      // Сетевой сбой/500 не должен разлогинивать пользователя.
      if (refreshWasRejected(error)) {
        requireLogin("refresh_rejected");
      }
      return Promise.reject(error);
    }
  }

  if (accessToken) {
    config.headers = config.headers || {};
    config.headers["Authorization"] = `Bearer ${accessToken}`;
  }
  return config;
});

// Запасной механизм: если сервер всё-таки вернул 401, один раз обновляем
// сессию и повторяем исходный запрос. Важно: /api/auth/me НЕ исключён,
// поэтому профиль тоже автоматически оживает после истечения access-token.
api.interceptors.response.use(
  (resp) => resp,
  async (error) => {
    const original = error.config || {};

    if (
      error.response?.status === 401 &&
      !original._retried &&
      !authRequestMustNotAutoRefresh(original.url)
    ) {
      const refreshToken = getRefreshToken();

      // Access недействителен, а refresh уже отсутствует: нужна повторная авторизация.
      if (!refreshToken) {
        requireLogin("refresh_missing");
        throw error;
      }

      original._retried = true;
      try {
        const data = await refreshSession();
        original.headers = original.headers || {};
        original.headers["Authorization"] = `Bearer ${data.access_token}`;
        return api(original);
      } catch (refreshError) {
        // Именно отказ refresh endpoint завершает локальную сессию.
        // Обычный 403 от бизнес-endpoint (например, нет роли admin) сюда не попадает.
        if (refreshWasRejected(refreshError)) {
          requireLogin("refresh_rejected");
        }
        throw refreshError;
      }
    }

    throw error;
  }
);

export async function registrationVersion() {
  const { data } = await axios.get("/api/auth/consent-version");
  return data.version;
}

export async function register(fields) {
  const { data, status } = await api.post("/api/auth/register", fields);
  if (status !== 202 || data?.status !== "confirmation_required") {
    throw new Error("Сервер не подтвердил отправку письма.");
  }
  return data;
}

export async function confirmRegistration(token) {
  const { data } = await axios.post("/api/auth/confirm-registration", { token });
  if (data?.status !== "activated") throw new Error("Не удалось подтвердить адрес.");
  return data;
}

export async function consentLog(before) {
  const { data } = await api.get("/api/admin/consents", { params: { before } });
  return data;
}

export async function notifyIncident(userId, details) {
  const { data } = await api.post(`/api/admin/users/${userId}/notify-incident`, { details });
  return data;
}

export async function login(loginOrEmail, password) {
  const { data } = await api.post("/api/auth/login", {
    login: loginOrEmail,
    password,
  });
  return saveAuth(data, { newLogin: true });
}

export async function logout() {
  const refresh = localStorage.getItem(REFRESH_KEY);
  try {
    if (refresh) {
      await api.post("/api/auth/logout", { refresh_token: refresh });
    }
  } finally {
    clearAuth();
  }
}

// === OAuth Lichess / Chess.com ===

export async function fetchOAuthProviders() {
  const { data } = await api.get("/api/auth/oauth/providers");
  return data;
}

export async function completeChessOAuth() {
  const { data } = await api.post("/api/auth/oauth/complete");
  return saveAuth(data, { newLogin: true });
}

export async function startChessOAuth(
  provider,
  intent = "login",
  returnTo = typeof window !== "undefined" ? window.location.pathname : "/",
) {
  // Открываем пустое окно синхронно с кликом, иначе браузер может заблокировать popup
  // после await запроса к backend. Если popup всё же запрещён, используем redirect.
  const popup =
    typeof window !== "undefined"
      ? window.open(
          "about:blank",
          "gigachess-oauth",
          "popup=yes,width=620,height=760,resizable=yes,scrollbars=yes",
        )
      : null;

  try {
    const { data } = await api.post(`/api/auth/oauth/${provider}/start`, {
      intent,
      return_to: returnTo || "/",
      popup: Boolean(popup),
    });

    if (!popup) {
      window.location.assign(data.authorization_url);
      return null;
    }

    const resultPromise = new Promise((resolve, reject) => {
      let finished = false;
      const cleanup = () => {
        if (finished) return;
        finished = true;
        window.removeEventListener("message", onMessage);
        clearInterval(closedTimer);
        clearTimeout(timeoutTimer);
      };

      const onMessage = async (event) => {
        if (event.source !== popup) return;
        const message = event.data;
        if (!message || message.type !== "gigachess-oauth") return;
        if (message.provider !== provider || message.intent !== intent) return;

        cleanup();
        if (message.status !== "success") {
          reject(new Error(message.message || "OAuth-авторизация не завершена"));
          return;
        }

        try {
          if (intent === "login") {
            const user = await completeChessOAuth();
            resolve({ ...message, user });
          } else {
            resolve(message);
          }
        } catch (error) {
          reject(error);
        }
      };

      window.addEventListener("message", onMessage);
      const closedTimer = setInterval(() => {
        if (popup.closed && !finished) {
          cleanup();
          reject(new Error("Окно авторизации было закрыто"));
        }
      }, 500);
      const timeoutTimer = setTimeout(() => {
        if (!finished) {
          cleanup();
          try {
            popup.close();
          } catch {}
          reject(new Error("Время ожидания авторизации истекло"));
        }
      }, 3 * 60 * 1000);
    });

    popup.location.href = data.authorization_url;
    return await resultPromise;
  } catch (error) {
    try {
      popup?.close();
    } catch {}
    throw error;
  }
}

// === Онбординг-анкета Q1-Q8 ===

export async function saveOnboarding(answers) {
  const { data } = await api.post("/api/auth/onboarding", answers);
  announceGigacoinReward(data);
  const user = data?.user;
  if (user) {
    localStorage.setItem(USER_KEY, JSON.stringify(user));
  }
  return user;
}

export async function changeNickname(nickname) {
  const { data } = await api.patch("/api/auth/nickname", { nickname });
  if (data?.access_token && data?.refresh_token && data?.user) saveAuth(data);
  return data;
}

export async function fetchGigacoinShop() {
  const { data } = await api.get("/api/gigacoins/shop");
  return data;
}

export async function purchaseGigacoinCosmetic(cosmeticId) {
  const { data } = await api.post("/api/gigacoins/shop/purchase", { cosmetic_id: cosmeticId });
  return data;
}

export async function equipGigacoinCosmetic(cosmeticId) {
  const { data } = await api.post("/api/gigacoins/shop/equip", { cosmetic_id: cosmeticId });
  return data;
}

export async function unequipGigacoinCosmetic(cosmeticId) {
  const { data } = await api.post("/api/gigacoins/shop/unequip", { cosmetic_id: cosmeticId });
  return data;
}

// === Квесты дня ===

export async function claimQuestReward(code) {
  // Сервер начисляет награду идемпотентно: повторный клик не даст дубль.
  const data = await requestPvpApi("POST", "/api/quests/claim", { code });
  announceGigacoinReward(data);
  return data;
}

// === Админ-панель: пользователи, профиль, статистика, роли ===

export async function fetchAdminUsers() {
  const { data } = await api.get("/api/admin/users");
  return data;
}

export async function fetchAdminUser(userId) {
  const { data } = await api.get(`/api/admin/users/${userId}`);
  return data;
}

export async function fetchAdminUserStats(userId) {
  const { data } = await api.get(`/api/admin/users/${userId}/stats`);
  return data;
}

// === Админ: история общения пользователей с ИИ-ассистентом ===

export async function fetchAdminChatUsers() {
  const { data } = await api.get("/api/admin/chat/users");
  return data;
}

export async function fetchAdminUserChat(userId, { limit = 50, offset = 0, search } = {}) {
  const params = { limit, offset };
  if (search) params.search = search;
  const { data } = await api.get(`/api/admin/users/${encodeURIComponent(userId)}/chat`, { params });
  return data;
}

export async function fetchAdminAnonymousChat({ limit = 50, offset = 0, search } = {}) {
  const params = { limit, offset };
  if (search) params.search = search;
  const { data } = await api.get("/api/admin/chat/anonymous", { params });
  return data;
}

export async function downloadAdminUserChat(userId, { search } = {}) {
  const params = {};
  if (search) params.search = search;
  const { data } = await api.get(`/api/admin/users/${encodeURIComponent(userId)}/chat/export`, {
    params,
    responseType: "blob",
  });
  return data;
}

export async function downloadAdminAnonymousChat({ search } = {}) {
  const params = {};
  if (search) params.search = search;
  const { data } = await api.get("/api/admin/chat/anonymous/export", {
    params,
    responseType: "blob",
  });
  return data;
}

export async function updateUserRole(userId, role) {
  const { data } = await api.patch(`/api/auth/admin/users/${userId}/role`, { role });
  return data;
}

// Турнир хранит ход партии и выбирает Elo на сервере. Номер соперника,
// историю ходов и результат от клиента не принимаем.
const tournamentPath = "/api/band-tournament";

export const bandTournamentApi = {
  async status() {
    return (await api.get(tournamentPath)).data;
  },
  async start(version) {
    return (await api.post(tournamentPath + "/start", { version })).data;
  },
  async move(version, uci) {
    return (await api.post(tournamentPath + "/move", { version, uci }, { timeout: 120000 })).data;
  },
  async resign(version) {
    return (await api.post(tournamentPath + "/resign", { version })).data;
  },
};

export async function fetchMaiaMove(fen, elo, moves = []) {
  const { data } = await api.post("/api/maia-move", {
    fen,
    elo,
    moves,
    engine: "maia3",
  }, {
    // Сервер сам перезапускает зависший движок и повторяет ход, но
    // ожидание не должно быть бесконечным: иначе интерфейс навсегда
    // остаётся в состоянии «Maia3 думает».
    timeout: 120000,
  });
  return data;
}

export async function fetchStockfishAnalysis(fen) {
  const { data } = await api.post("/api/stockfish-analysis", {
    fen,
    elo: 1500,
    engine: "stockfish",
  });
  return data;
}

export async function fetchCompareMoves(fen, elo, moves = [], gameUid = null) {
  // gameUid связывает подсказки с конкретной партией на сервере:
  // клиент не передаёт число подсказок, сервер считает их сам.
  const { data } = await api.post("/api/compare-moves", {
    fen,
    elo,
    moves,
    game_uid: gameUid,
  });
  return data;
}

export async function fetchEval(fen) {
  const { data } = await api.post("/api/eval", { fen });
  return data;
}

export async function fetchGigaChatAnalysis(fen) {
  const { data } = await api.post("/api/analyze", {
    fen,
    elo: 1500,
  });
  return data;
}

/*
 * Ход в датасет: позиция ДО хода обязательна, иначе сервер отвечает 422.
 * Собираем тело через datasetPayload, чтобы контракт не разъезжался
 * между вызовом и API.
 */
export async function saveMoveToDataset(move, userId, gameId) {
  const payload = datasetPayload(move);
  if (!payload) return null;
  const { data } = await api.post("/api/save-move-to-dataset", {
    ...payload,
    user_id: userId,
    game_id: gameId,
  });
  return data;
}

export async function finishGame({
  moves,
  elo,
  engine,
  result,
  status,
  playerColor = "w",
  gameUid = null,
  clientGameId = null,
  startFen = null,
}) {
  const { data } = await api.post("/api/game/finish", {
    moves,
    elo: elo ?? null,
    engine: engine || "maia3",
    result: result || "*",
    status: status || "playing",
    player_color: playerColor,
    game_uid: gameUid,
    ...(startFen ? { start_fen: startFen } : {}),
    client_game_id: clientGameId,
  });
  announceGigacoinReward(data);
  if (getAccessToken() && typeof window !== "undefined") {
    const previousCount = localStorage.getItem("sfedu-phase-accuracy-game-count");
    localStorage.setItem(
      "sfedu-phase-accuracy-pending",
      JSON.stringify({
        requestedAt: Date.now(),
        baseline: previousCount == null ? null : Number(previousCount),
      }),
    );
    window.dispatchEvent(new Event("sfedu-game-finished"));
  }
  return data;
}

export async function fetchLocalGameHistory() {
  const { data } = await api.get("/api/game/local-history");
  return data;
}

/*
 * Разбор партии движком: точность ходов игрока и звёзды (3/2/1).
 * Запрос синхронный: сервер разбирает партию примерно за 24 секунды
 * (длинные партии считаются с меньшим временем на ход, очень длинные -
 * дольше), поэтому кнопку разбора показываем с индикатором.
 */
export async function reviewGame(moves, playerColor = "w", startFen = null, bothSides = false) {
  const { data } = await api.post("/api/game/review", {
    moves,
    player_color: playerColor,
    ...(startFen ? { start_fen: startFen } : {}),
    ...(bothSides ? { both_sides: true } : {}),
  });
  return data;
}

export async function reviewOpening(moves, startFen = null, online = true) {
  // Дебютный слой разбора: теория, отклонение и статистика продолжений.
  const { data } = await api.post("/api/review/opening", {
    moves: Array.isArray(moves) ? moves : [],
    ...(startFen ? { start_fen: startFen } : {}),
    online,
  });
  return data;
}

export async function fetchReviewOpeningForGame(gameId, online = true) {
  const { data } = await api.get(`/api/review/${encodeURIComponent(gameId)}/opening`, {
    params: { online },
  });
  return data;
}

export async function fetchMaiaAchievements() {
  const { data } = await api.get("/api/game/maia-achievements");
  return Array.isArray(data?.levels) ? data.levels : [];
}

export async function fetchRandomOpening() {
  const { data } = await api.get("/api/knowledge/random-opening");
  return data;
}

export async function sendChatMessage(message, role = "user") {
  const { data } = await api.post("/api/chat/ingest", { message, role });
  return data;
}

export async function fetchChatMessages(after = 0) {
  const { data } = await api.get("/api/chat/messages", { params: { after } });
  return data;
}

export async function askLLM(message, fen, moves = [], isGreeting = false) {
  const { data } = await api.post("/api/chat/ask", {
    message,
    fen,
    moves,
    is_greeting: isGreeting,
  });
  return data;
}

export async function fetchPlayerProfile(username, platform = "lichess") {
  const { data } = await api.get("/api/chess-profile", {
    params: { username, platform },
  });
  return data;
}

export async function fetchExplainMove(
  fen,
  move,
  elo = 1500,
) {
  const { data } = await api.post("/api/explain-move", {
    fen,
    move,
    elo,
  });

  return data;
}

export async function fetchPuzzles(count = 20, topic = null, ratingMin = null) {
  const params = { count };
  if (topic) params.topic = topic;
  if (ratingMin != null) params.rating_min = ratingMin;
  const { data } = await api.get("/api/learning/puzzles", { params });
  return data;
}

export async function checkPuzzle(puzzleId, move) {
  const { data } = await api.post("/api/learning/puzzle/check", {
    puzzle_id: puzzleId,
    move,
  });
  return data;
}

export async function recordPuzzleAttempt(puzzleId, correct, playerMoves = [], usedHint = false) {
  const { data } = await api.post("/api/learning/puzzle/attempt", {
    puzzle_id: puzzleId,
    correct,
    player_moves: playerMoves,
    used_hint: usedHint,
  });
  announceGigacoinReward(data);
  if (typeof window !== "undefined" && Number.isFinite(Number(data?.puzzle_streak))) {
    window.dispatchEvent(new CustomEvent("sfedu-puzzle-streak-updated", {
      detail: { streak: Number(data.puzzle_streak) },
    }));
  }
  return data;
}

export async function fetchLearningProgress() {
  const { data } = await api.get("/api/learning/progress");
  return data;
}

export async function fetchLearningRecords() {
  const { data } = await api.get("/api/learning/records");
  return data;
}

export async function fetchPhaseAccuracy() {
  const { data } = await api.get("/api/learning/phase-accuracy");
  return data;
}

export async function fetchRatingBandProgress() {
  const { data } = await api.get("/api/learning/level-progress");
  return data;
}

export async function fetchWeaknessProfile() {
  const { data } = await api.get("/api/learning/weaknesses");
  return data;
}

export async function fetchLearningDifficulty() {
  const { data } = await api.get("/api/learning/difficulty");
  return data;
}

export async function fetchAdaptivePuzzles(count = 20) {
  const { data } = await api.get("/api/learning/puzzles/adaptive", {
    params: { count },
  });
  return data;
}

export async function fetchDailyPuzzles(count = 20) {
  const { data } = await api.get("/api/learning/puzzles/daily", { params: { count } });
  return data;
}


// === Учебная подсистема ===

function normalizeTrainingText(value) {
  if (typeof value === "string") {
    return value.replace(/[\u2012\u2013\u2014\u2015]/g, "-");
  }
  if (Array.isArray(value)) {
    return value.map(normalizeTrainingText);
  }
  if (value && typeof value === "object") {
    return Object.fromEntries(
      Object.entries(value).map(([key, item]) => [key, normalizeTrainingText(item)]),
    );
  }
  return value;
}

export async function fetchTrainingModules() {
  const { data } = await api.get("/api/training/modules");
  return normalizeTrainingText(data);
}

export async function fetchTrainingModule(slug) {
  const { data } = await api.get(`/api/training/modules/${slug}`);
  return normalizeTrainingText(data);
}

export async function fetchTrainingLesson(lessonId) {
  const { data } = await api.get(`/api/training/lessons/${lessonId}`);
  return normalizeTrainingText(data);
}

export async function fetchTrainingTask(taskId) {
  const { data } = await api.get(`/api/training/tasks/${taskId}`);
  return normalizeTrainingText(data);
}

export async function checkTrainingTask(
  taskId,
  answer,
  hintsUsed = 0,
  responseTimeMs = null,
) {
  const { data } = await api.post(`/api/training/tasks/${taskId}/check`, {
    answer,
    hints_used: hintsUsed,
    response_time_ms: responseTimeMs,
  });
  const normalized = normalizeTrainingText(data);
  announceGigacoinReward(normalized);
  return normalized;
}


export async function fetchTrainingProgress() {
  const { data } = await api.get("/api/training/progress");
  return normalizeTrainingText(data);
}

export async function fetchTrainingDue(limit = 20) {
  const { data } = await api.get("/api/training/due", { params: { limit } });
  return normalizeTrainingText(data);
}

// === База знаний: дебюты ===

export async function fetchOpeningByFen(fen) {
  const { data } = await api.get("/api/knowledge/opening", {
    params: { fen },
  });
  return data;
}

export async function fetchOpeningExplorer(fen, limit = 12, moves = []) {
  // ``moves`` - сыгранные ходы (SAN или UCI). Без них дебют определяется
  // только пока партия идёт по книге: позиция вне базы ECO остаётся без
  // названия, хотя по истории видно, из какого дебюта партия пришла.
  const history = Array.isArray(moves) ? moves.filter(Boolean) : [];
  const { data } = await api.get("/api/knowledge/explorer", {
    params: {
      fen,
      limit,
      moves: history.length ? history.join(",") : undefined,
    },
  });
  return data;
}

export async function searchOpeningLines(query, limit = 20) {
  const { data } = await api.get("/api/knowledge/openings/search", { params: { q: query, limit } });
  return data;
}

// Only the public opening book is reused. Keep the API no-store policy intact.
let openingBook;
export async function fetchOpenings() {
  const cached = openingBook;
  const response = await api.get("/api/knowledge/openings", {
    headers: cached ? { "If-None-Match": cached.etag } : {},
    validateStatus: status => status === 200 || (status === 304 && Boolean(cached)),
  });
  if (response.status === 304) return cached.data;
  const etag = response.headers.etag;
  openingBook = etag ? { etag, data: response.data } : undefined;
  return response.data;
}

export async function checkOpeningMove(fen) {
  const { data } = await api.post("/api/knowledge/check-move", { fen });
  return data;
}

// === Стартовая оценка пользователя: персональный level-test ===

export async function startLevelTest() {
  const { data } = await api.post("/api/learning/level-test/start");
  return data;
}

export async function checkLevelTestAnswer(testId, puzzleId, move, responseTimeMs = null) {
  const { data } = await api.post("/api/learning/level-test/check", {
    test_id: testId,
    puzzle_id: puzzleId,
    move,
    response_time_ms: responseTimeMs,
  });
  return data;
}

export async function skipLevelTestQuestion(testId, puzzleId, responseTimeMs = null) {
  const { data } = await api.post("/api/learning/level-test/skip", {
    test_id: testId,
    puzzle_id: puzzleId,
    response_time_ms: responseTimeMs,
  });
  return data;
}

export async function finishLevelTest(testId, answers = []) {
  const { data } = await api.post("/api/learning/level-test/submit", {
    test_id: testId,
    answers,
  });
  announceGigacoinReward(data);
  return data;
}

// === Связанные шахматные аккаунты и верификация владения ===

export async function fetchLinkedChessAccounts() {
  const { data } = await api.get("/api/chess-profile/linked");
  return data;
}

export async function linkChessAccount(username, platform = "lichess") {
  const { data } = await api.post("/api/chess-profile/link", {
    username,
    platform,
  });
  return data;
}

export async function unlinkChessAccount(platform = "lichess") {
  const { data } = await api.delete(`/api/chess-profile/link/${platform}`);
  return data;
}

export async function syncChessAccount(platform = "lichess") {
  const { data } = await api.post(`/api/chess-profile/sync/${platform}`);
  return data;
}

export async function fetchChessVerificationHistory(platform = "lichess", limit = 20) {
  const { data } = await api.get(`/api/chess-profile/verifications/${platform}`, {
    params: { limit },
  });
  return data;
}

export async function verifyChessAccount(
  platform = "lichess",
  returnTo = typeof window !== "undefined" ? window.location.pathname : "/",
) {
  return startChessOAuth(platform, "verify", returnTo);
}

// === Админ: закрытая библиотека внутренних документов ===
export async function listAdminInternalDocuments() {
  const { data } = await api.get("/api/admin/internal-documents");
  return data;
}

export async function uploadAdminInternalDocument(file) {
  const form = new FormData();
  form.append("file", file);
  const { data } = await api.post("/api/admin/internal-documents", form);
  return data;
}

export async function downloadAdminInternalDocument(id) {
  const { data } = await api.get(`/api/admin/internal-documents/${encodeURIComponent(id)}/download`, {
    responseType: "blob",
  });
  return data;
}

export async function previewAdminInternalDocument(id, { binary = false } = {}) {
  const { data } = await api.get(`/api/admin/internal-documents/${encodeURIComponent(id)}/preview`, {
    responseType: binary ? "blob" : "json",
  });
  return data;
}

export async function deleteAdminInternalDocument(id) {
  const { data } = await api.delete(`/api/admin/internal-documents/${encodeURIComponent(id)}`);
  return data;
}

export async function listAdminSiteDocuments() {
  const { data } = await api.get("/api/admin/site-documents");
  return data;
}

export async function uploadAdminSiteDocument(slot, file) {
  const form = new FormData();
  form.append("file", file);
  const { data } = await api.post(`/api/admin/site-documents/${encodeURIComponent(slot)}`, form);
  return data;
}

export async function resetAdminSiteDocument(slot) {
  const { data } = await api.delete(`/api/admin/site-documents/${encodeURIComponent(slot)}`);
  return data;
}

// === Админ: статистика платформы ===
export async function fetchAdminAnalytics(months = 12) {
  const { data } = await api.get("/api/admin/analytics", { params: { months } });
  return data;
}

// Отдельный архив ошибок — данные всегда принадлежат токену текущего пользователя.
export async function fetchGameMistakes(params = {}) {
  const { data } = await api.get("/api/game/mistakes", { params });
  return data;
}
export async function fetchGameMistake(id) {
  const { data } = await api.get(`/api/game/mistakes/${encodeURIComponent(id)}`);
  return data;
}
export async function submitGameMistakeAttempt(id, body) {
  const { data } = await api.post(`/api/game/mistakes/${encodeURIComponent(id)}/attempt`, body);
  return data;
}
export async function evaluateMistakeMove(fen_before, uci) {
  const { data } = await api.post("/api/game/mistakes/evaluate", { fen_before, uci });
  return data;
}

// Восстановление ошибок из исторических партий текущего аккаунта.
// Выполняется в фоне: GET показывает состояние и реальные счётчики БД.
export async function fetchMistakeRecoveryStatus() {
  const { data } = await api.get('/api/game/mistakes/recovery');
  return data;
}
export async function startMistakeRecovery() {
  const { data } = await api.post('/api/game/mistakes/recovery');
  return data;
}
export async function importLocalMistakeGames(games) {
  const { data } = await api.post('/api/game/mistakes/import-local', { games });
  return data;
}

// === Админ: обзор базы данных ===
export async function fetchAdminDatabase(days = 30) {
  const { data } = await api.get("/api/admin/database", { params: { days } });
  return data;
}

// === Админ: журнал сервера и действия пользователей ===
export async function fetchAdminAppLogs({
  days = 7,
  level,
  q,
  limit = 50,
  offset = 0,
} = {}) {
  const params = { days, limit, offset };
  if (level) params.level = level;
  if (q) params.q = q;
  const { data } = await api.get("/api/admin/logs/app", { params });
  return data;
}

export async function fetchAdminAuditLogs({
  days = 7,
  category,
  eventType,
  q,
  limit = 25,
  offset = 0,
} = {}) {
  const params = { days, limit, offset };
  if (category) params.category = category;
  if (eventType) params.event_type = eventType;
  if (q) params.q = q;
  const { data } = await api.get("/api/admin/logs/audit", { params });
  return data;
}

// === Админ: ошибки ИИ-модулей ===
export async function fetchAdminAiOverview({
  days = 7,
  component,
  provider,
  category,
  httpStatus,
  limit = 25,
  offset = 0,
} = {}) {
  const params = { days, limit, offset };
  if (component) params.component = component;
  if (provider) params.provider = provider;
  if (category) params.category = category;
  if (httpStatus != null) params.http_status = httpStatus;
  const { data } = await api.get("/api/admin/ai", { params });
  return data;
}

// === Админ: справочники паззлов и дебютов (JSON) ===
export async function fetchAdminCatalogs() {
  const { data } = await api.get("/api/admin/catalogs");
  return data;
}

export async function validateAdminCatalog(kind, file) {
  const form = new FormData();
  form.append("file", file);
  const { data } = await api.post(
    `/api/admin/catalogs/${encodeURIComponent(kind)}/validate`,
    form,
  );
  return data;
}

export async function uploadAdminCatalog(kind, file) {
  const form = new FormData();
  form.append("file", file);
  const { data } = await api.post(`/api/admin/catalogs/${encodeURIComponent(kind)}`, form);
  return data;
}

export async function downloadAdminCatalog(kind) {
  const { data } = await api.get(
    `/api/admin/catalogs/${encodeURIComponent(kind)}/download`,
    { responseType: "blob" },
  );
  return data;
}

export async function privacyRequest(action, payload) {
  // Удаление и восстановление доступны по почте даже после закрытия сессии.
  const client = action === "link-email" ? api : axios;
  const { data } = await client.post(`/api/privacy/${action}`, payload);
  return data;
}

const visionPath = "/api/analyze-image";
export const visionApi = {
  async start(file) {
    const form = new FormData();
    form.append("file", file);
    return (await api.post(visionPath, form)).data;
  },
  async status(id, signal) {
    return (await api.get(`${visionPath}/${id}`, { signal, timeout: 10000 })).data;
  },
  async cancel(id) {
    return (await api.delete(`${visionPath}/${id}`)).data;
  },
  async retry(id) {
    return (await api.post(`${visionPath}/${id}/retry`)).data;
  },
};
