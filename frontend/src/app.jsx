import { useState, useRef, useEffect } from "react";
import useSessionIdle from "./useSessionIdle.js";
import SessionIdleWarning from "./components/SessionIdleWarning.jsx";
import { Routes, Route, Navigate, Link, useNavigate, useLocation } from "react-router-dom";
import TopBar from "./components/TopBar.jsx";
import SiteFooter from "./components/SiteFooter.jsx";
import ChessboardComponent from "./components/Chessboard.jsx";
import { isPlayRoute, shouldKeepPlayMounted, playOwnerKey } from "./routeKeepAlive.js";
import MoveHistory from "./components/MoveHistory.jsx";
import MaiaLevelProgress from "./components/MaiaLevelProgress.jsx";
import ClockPanel from "./components/ClockPanel.jsx";
import useGameClock from "./useGameClock.js";
import ChatPanel from "./components/ChatPanel.jsx";
import OpeningExplorer from "./components/OpeningExplorer.jsx";
import EvalBar from "./components/EvalBar.jsx";
import RegisterModal from "./components/RegisterModal.jsx";
import OnboardingModal from "./components/OnboardingModal.jsx";
import PuzzlesPage from "./components/PuzzlesPage.jsx";
import TrainingPage from "./components/TrainingPage.jsx";
import GameReviewPage from "./components/GameReviewPage.jsx";
import GameMistakesPage from "./components/GameMistakesPage.jsx";
import UserProfilePage from "./components/UserProfilePage.jsx";
import GigacoinShopPage from "./components/GigacoinShopPage.jsx";
import AdminPage from "./components/AdminPage.jsx";
import AdminUsersPanel from "./components/AdminUsersPanel.jsx";
import AdminChatsPanel from "./components/AdminChatsPanel.jsx";
import AdminDocumentsPanel from "./components/AdminDocumentsPanel.jsx";
import AdminAnalyticsPanel from "./components/AdminAnalyticsPanel.jsx";
import AdminDatabasePanel from "./components/AdminDatabasePanel.jsx";
import AdminAiPanel from "./components/AdminAiPanel.jsx";
import AdminLogsPanel from "./components/AdminLogsPanel.jsx";
import BandTournament from "./components/BandTournament.jsx";
import LevelTestPage from "./components/LevelTestPage.jsx";
import PvpPage from "./components/PvpPage.jsx";
import WeekPlan from "./components/WeekPlan.jsx";
import Arena from "./components/Arena.jsx";
import "./components/Club.css";
import Leaderboard from "./components/Leaderboard.jsx";
import Achievements from "./components/Achievements.jsx";
import DailyQuests from "./components/DailyQuests.jsx";
import PlayModeSwitcher, { getPlayMode } from "./components/PlayModeSwitcher.jsx";
import UserRecordsWidget from "./components/UserRecordsWidget.jsx";
import "./home.css";
import "./mobile.css";
import "./theme.css";
import "./light.css";
import { getStoredTheme, setStoredTheme } from "./theme.js";
import {
  AUTH_EXPIRED_EVENT,
  completeChessOAuth,
  fetchCurrentUser,
  getStoredUser,
} from "./api.js";

function OAuthCallbackPage({ onSuccess }) {
  const [message, setMessage] = useState("Завершаем вход…");

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    if (params.get("status") === "error") {
      setMessage(params.get("message") || "OAuth-авторизация не завершена");
      return;
    }

    completeChessOAuth()
      .then((freshUser) => {
        onSuccess?.(freshUser);
        window.location.replace("/");
      })
      .catch((error) => {
        setMessage(
          error?.response?.data?.detail ||
            error?.message ||
            "Не удалось завершить OAuth-вход",
        );
      });
  }, [onSuccess]);

  return (
    <div className="oauth-callback-page">
      <div className="oauth-callback-card">
        <div className="auth-brand-name">GIGACHESS</div>
        <p>{message}</p>
        <a href="/">Вернуться на главную</a>
      </div>
    </div>
  );
}

function MainPage({ user, active = true }) {
  const location = useLocation();
  const navigate = useNavigate();
  const opening = active ? new URLSearchParams(location.search).get("opening") : null;
  function closeExplorer() {
    setBoardState((prev) => ({ ...prev, openingExplorerOpen: false }));
    if (opening !== null) {
      const params = new URLSearchParams(location.search);
      params.delete("opening");
      navigate({ pathname: location.pathname, search: params.toString(), hash: location.hash }, { replace: true });
    }
  }
  const boardRef = useRef(null);

  /*
   * Часы партии с Maia3 живут здесь, а не в доске: их карточка стоит
   * в левой колонке над историей ходов, а доска только сообщает о
   * ходах (onMove) и о завершении партии (pause).
   */
  const clock = useGameClock();

  const [boardState, setBoardState] = useState({
    fen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    moveHistory: [],
    turn: "w",
    positionSnapshots: [],
    viewIndex: -1,
    isViewMode: false,
    evalScore: null,
    maiaRating: 1500,
    maiaVictory: null,
    hintMessage: null,
    isComparing: false,
    levelLocked: false,
  });

  /*
   * Чат можно свернуть в узкую полосу - тогда освободившаяся ширина
   * уходит доске (см. updateBoardSize в Chessboard.jsx).
   */
  const [chatCollapsed, setChatCollapsed] = useState(false);
  const [mobileGamePanel, setMobileGamePanel] = useState(null);

  const toggleMobileGamePanel = (panel) => {
    const nextPanel = mobileGamePanel === panel ? null : panel;
    setMobileGamePanel(nextPanel);
    setChatCollapsed(nextPanel !== "chat");
    if (nextPanel === "history") {
      // Панель истории живёт ниже доски; при открытии «Ходов» сразу
      // показываем её, иначе кнопка «Позиция» остаётся под нижней навигацией.
      requestAnimationFrame(() => {
        document
          .querySelector(".main-area--mobile-history > .game-history-column")
          ?.scrollIntoView({ block: "start", behavior: "smooth" });
      });
    }
  };

  // Если история открыта и ходы добавляются, её нижние кнопки могут уехать
  // под фиксированную навигацию. Поднимаем страницу ровно на перекрытие.
  useEffect(() => {
    if (mobileGamePanel !== "history") return undefined;
    const frame = requestAnimationFrame(() => {
      const actions = document.querySelector(
        ".main-area--mobile-history .action-buttons",
      );
      if (!actions) return;
      const rect = actions.getBoundingClientRect();
      const nav = document.querySelector(".top-nav")?.getBoundingClientRect();
      const navTop = nav ? nav.top : window.innerHeight;
      if (rect.top >= window.innerHeight) return;
      const overlap = rect.bottom - (navTop - 16);
      if (overlap > 0) {
        window.scrollBy({ top: overlap, behavior: "smooth" });
      }
    });
    return () => cancelAnimationFrame(frame);
  }, [boardState.moveHistory.length, mobileGamePanel]);

  // После возврата из скрытого состояния видимые размеры колонок
  // отличаются от нулевых размеров скрытого DOM. Сообщаем измерителям
  // доски и чата, что снова можно считать геометрию.
  useEffect(() => {
    if (!active) return undefined;
    const frame = window.requestAnimationFrame(() => {
      window.dispatchEvent(new Event("resize"));
    });
    return () => window.cancelAnimationFrame(frame);
  }, [active]);

  return (
    // Своя скролл-колонка: футер в потоке контента (внизу при проскролле),
    // а не зафиксированной полосой поверх страницы.
    <div className="main-page-scroll">
      <div
        className={`main-area${mobileGamePanel ? ` main-area--mobile-${mobileGamePanel}` : ""}`}
      >
        <div className="game-history-column">
          <ClockPanel clock={clock} locked={boardState.levelLocked} />
          <MoveHistory
            moveHistory={boardState.moveHistory}
            positionSnapshots={boardState.positionSnapshots}
            viewIndex={boardState.viewIndex}
            isViewMode={boardState.isViewMode}
            maiaRating={boardState.maiaRating}
            userRating={user?.elo || undefined}
            onNavigate={(dir) => boardRef.current?.onNavigate(dir)}
            fen={boardState.fen}
            onLoadFen={(nextFen) =>
              boardRef.current?.loadFen?.(nextFen) ?? false
            }
            getPgn={() => boardRef.current?.getPgn?.() || ""}
          />
          <MaiaLevelProgress
            userId={user?.id}
            currentLevel={boardState.maiaRating}
            lastWin={boardState.maiaVictory}
            levelLocked={boardState.levelLocked}
            onSelectLevel={(level) => boardRef.current?.setMaiaLevel?.(level)}
          />
        </div>
        <div className="board-stage">
          {/*
           * Переключатель соперника живёт над доской, а не отдельной
           * строкой над всей раскладкой: так левая колонка «Часы» и чат
           * поднимаются вплотную к шапке и не остаётся пустой полосы.
           */}
          <PlayModeSwitcher />
          <div className="board-stage-row">
            <EvalBar
              diff={boardState.materialDiff}
              engineEval={boardState.evalScore}
              flipped={boardState.boardFlipped}
              height={boardState.boardHeight}
            />
            <ChessboardComponent
              ref={boardRef}
              clock={clock}
              onStateChange={setBoardState}
              chatCollapsed={chatCollapsed}
              active={active}
            />
          </div>
        </div>
        <ChatPanel
          active={active}
          hintMessage={boardState.hintMessage}
          currentFen={boardState.fen}
          currentMoves={boardState.moveHistory}
          isComparing={boardState.isComparing}
          hintUsage={boardState.hintUsage}
          // Мини-доска подсказки разворачивается вместе с главной доской:
          // иначе стрелка в чате показывает ход «наоборот».
          boardOrientation={boardState.boardFlipped ? "black" : "white"}
          onAnalyze={() => boardRef.current?.requestBestMove?.()}
          onOpenExplorer={() => setBoardState((prev) => ({ ...prev, openingExplorerOpen: true }))}
          collapsed={chatCollapsed}
          onToggleCollapsed={() => {
            setChatCollapsed((collapsed) => !collapsed);
            setMobileGamePanel(null);
          }}
        />
        <OpeningExplorer
          open={opening !== null || Boolean(boardState.openingExplorerOpen)}
          initialQuery={opening || ""}
          fen={boardState.fen}
          onClose={closeExplorer}
          onPlayLine={(lineFen) => boardRef.current?.loadFen?.(lineFen)}
        />
        <div className="mobile-game-dock" role="group" aria-label="Панели игры">
          <button
            type="button"
            className={mobileGamePanel === "history" ? "is-active" : ""}
            aria-pressed={mobileGamePanel === "history"}
            onClick={() => toggleMobileGamePanel("history")}
          >
            <span aria-hidden="true">♟</span> Ходы
          </button>
          <button
            type="button"
            className={mobileGamePanel === "chat" ? "is-active" : ""}
            aria-pressed={mobileGamePanel === "chat"}
            onClick={() => toggleMobileGamePanel("chat")}
          >
            <span aria-hidden="true">▤</span> Чат
          </button>
        </div>
      </div>
      <SiteFooter />
    </div>
  );
}

function AccessWall({ kicker, title, text, onRegister }) {
  return (
    <div className="training-page training-page--centered">
      <div className="training-center-wrap">
        <div className="training-register-wall">
          <div className="training-kicker">{kicker}</div>
          <h1>{title}</h1>
          <p>{text}</p>
          <button
            type="button"
            className="training-primary-btn"
            onClick={onRegister}
          >
            Зарегистрироваться
          </button>
        </div>
      </div>
      <SiteFooter />
    </div>
  );
}


function HomePage({ user, onRegister, onOpenOnboarding }) {
  return (
    <main className="home-page">
      <section className="home-hero">
        <div className="home-hero-copy">
          <h1>
            <span className="home-title-line">Ваш шахматный</span>
            <br />
            <em>ИИ-гроссмейстер</em>
          </h1>
          <p className="home-lead">
            Играй, решай задачи и учись вместе с ИИ-тренером. Персональный путь
            к более сильной игре начинается здесь.
          </p>
          <div className="home-actions">
            <Link className="home-primary" to="/play">
              Начать играть <span aria-hidden="true">↗</span>
            </Link>
            {!user ? (
              <button type="button" className="home-secondary" onClick={onRegister}>
                Создать аккаунт
              </button>
            ) : !user.onboarding_completed ? (
              <button
                type="button"
                className="home-secondary"
                onClick={onOpenOnboarding}
              >
                Подобрать обучение
              </button>
            ) : (
              <Link className="home-secondary" to="/play?mode=tournament">Турнир за повышение</Link>
            )}
          </div>
          <div className="home-proof">
            <span className="home-proof-mark">♞</span>
            <span>Твой темп. Твоя стратегия. Твой прогресс.</span>
          </div>
        </div>
        <div className="home-hero-aside" aria-label="Статистика пользователя">
          {user ? (
            <UserRecordsWidget variant="home" />
          ) : (
            <section className="home-stats-guest">
              <span className="home-stats-guest__mark" aria-hidden="true">
                <span className="home-stats-guest__mark-glyph">♞</span>
              </span>
              <div>
                <div className="user-profile-kicker">Твой прогресс</div>
                <h2>Твои партии и рекорды в одном месте</h2>
                <p>Создай аккаунт, чтобы сохранять результаты и видеть настоящую статистику.</p>
                <button type="button" className="home-stats-guest__button" onClick={onRegister}>
                  Создать аккаунт <span aria-hidden="true">↗</span>
                </button>
              </div>
            </section>
          )}
        </div>
      </section>
      <SiteFooter />
    </main>
  );
}


export default function App() {
  const navigate = useNavigate();
  const location = useLocation();
  const playActive = isPlayRoute(location.pathname);
  const playMode = getPlayMode(location);
  const robotModeActive = playActive && playMode === "robot";
  const humanModeActive = playActive && playMode === "human";
  // Lazy keep-alive: don't mount a game before the user first opens /play.
  // After first visit, hide it instead of unmounting on internal navigation.
  const [playWasOpened, setPlayWasOpened] = useState(playActive);
  useEffect(() => {
    if (playActive) setPlayWasOpened(true);
  }, [playActive]);
  const [showRegister, setShowRegister] = useState(false);
  const [authMode, setAuthMode] = useState("register");
  const [authNotice, setAuthNotice] = useState("");
  const [user, setUser] = useState(null);
  // Пока не прочитали localStorage, роль неизвестна - нельзя редиректить с /admin.
  const [authChecked, setAuthChecked] = useState(false);
  // Анкета открывается автоматически после регистрации/входа, пока не заполнена.
  const [showOnboarding, setShowOnboarding] = useState(false);
  const [gigacoinToast, setGigacoinToast] = useState(null);
  // Тёмная тема - основная; выбор хранится в localStorage (см. theme.js).
  const [theme, setTheme] = useState(getStoredTheme);

  const handleThemeChange = (nextTheme) => {
    setTheme(setStoredTheme(nextTheme));
  };

  const isAdmin = user?.is_admin === true || user?.role === "admin";
  const { warningSeconds, markActive } = useSessionIdle(user);

  const openRegister = () => {
    setAuthMode("register");
    setAuthNotice("");
    setShowRegister(true);
  };

  // Пользователь без заполненной анкеты (и не админ) должен увидеть её сразу.
  const needsOnboarding = (u) =>
    Boolean(u) && !u.onboarding_completed && !(u.is_admin === true || u.role === "admin");

  useEffect(() => {
    const stored = getStoredUser();
    if (stored) {
      setUser(stored);
      // Обновляем профиль с сервера: роль могла измениться с прошлого визита.
      // Ошибка сети не должна разлогинивать - молча оставляем копию из localStorage.
      fetchCurrentUser()
        .then((fresh) => {
          if (fresh) setUser(fresh);
        })
        .catch(() => {});
    }
    setAuthChecked(true);

    const handleAuthExpired = () => {
      setUser(null);
      setAuthMode("login");
      setAuthNotice("Сессия истекла. Войдите в аккаунт снова.");
      setShowRegister(true);
    };
    const refreshAfterAssessment = () => {
      fetchCurrentUser()
        .then((fresh) => {
          if (fresh) setUser(fresh);
        })
        .catch(() => {});
    };
    const updatePuzzleStreak = (event) => {
      const streak = Number(event?.detail?.streak);
      if (Number.isFinite(streak)) {
        setUser((current) => current ? { ...current, puzzle_streak: streak } : current);
      }
    };
    let gigacoinToastTimer;
    const showGigacoinReward = (event) => {
      const amount = Number(event?.detail?.amount || 0);
      const balance = Number(event?.detail?.balance);
      if (Number.isFinite(balance)) {
        setUser((current) => current ? { ...current, gigacoins: balance } : current);
      }
      if (amount <= 0) return;
      setGigacoinToast({
        amount,
        balance: Number.isFinite(balance) ? balance : null,
        // Новый ключ перезапускает анимацию плашки при повторной награде.
        id: Date.now(),
      });
      window.clearTimeout(gigacoinToastTimer);
      gigacoinToastTimer = window.setTimeout(() => setGigacoinToast(null), 4000);
    };

    window.addEventListener(AUTH_EXPIRED_EVENT, handleAuthExpired);
    window.addEventListener("sfedu-assessment-updated", refreshAfterAssessment);
    window.addEventListener("sfedu-gigacoins-earned", showGigacoinReward);
    window.addEventListener("sfedu-puzzle-streak-updated", updatePuzzleStreak);
    return () => {
      window.removeEventListener(AUTH_EXPIRED_EVENT, handleAuthExpired);
      window.removeEventListener("sfedu-assessment-updated", refreshAfterAssessment);
      window.removeEventListener("sfedu-gigacoins-earned", showGigacoinReward);
      window.removeEventListener("sfedu-puzzle-streak-updated", updatePuzzleStreak);
      window.clearTimeout(gigacoinToastTimer);
    };
  }, []);

  const handleAuthSuccess = (u) => {
    setUser(u);
    setAuthNotice("");
    // После анкеты предлагаем первый турнир.
    if (needsOnboarding(u)) {
      setShowOnboarding(true);
    }
  };

  return (
    <>
      <SessionIdleWarning seconds={warningSeconds} onContinue={markActive} />
      <TopBar
        user={user}
        theme={theme}
        onThemeChange={handleThemeChange}
        onUserChange={setUser}
        onOpenOnboarding={() => setShowOnboarding(true)}
        onRegister={() => {
          setAuthMode("register");
          setAuthNotice("");
          setShowRegister(true);
        }}
      />
      {gigacoinToast?.amount > 0 && (
        <div
          key={gigacoinToast.id}
          className="gigacoin-reward-toast"
          role="status"
          aria-live="polite"
          aria-atomic="true"
        >
          <span className="gigacoin-reward-toast__sparkles" aria-hidden="true">
            {Array.from({ length: 8 }, (_, index) => <i key={index} />)}
          </span>
          <span className="gigacoin-reward-toast__icon" aria-hidden="true">
            <svg viewBox="0 0 20 20">
              <circle cx="10" cy="10" r="7.2" />
              <path d="M12.3 7.5c-.4-.7-1.1-1-2.2-1-1.2 0-2 .5-2 1.4 0 2.2 4.8.8 4.8 3.3 0 1-.9 1.7-2.5 1.7-1.2 0-2.1-.4-2.6-1.2M10 4.9v1.4m0 7v1.7" />
            </svg>
          </span>
          <span className="gigacoin-reward-toast__copy">
            <strong>
              <span className="gigacoin-reward-toast__label">Поздравляем!</span>{" "}
              <span className="gigacoin-reward-toast__amount">
                +{gigacoinToast.amount} GigaCoin
              </span>
            </strong>
            {gigacoinToast.balance != null && (
              <small>
                Баланс: <b>{gigacoinToast.balance.toLocaleString("ru-RU")}</b>
              </small>
            )}
          </span>
        </div>
      )}
      <Routes>
        <Route
          path="/"
          element={
            <HomePage
              user={user}
              onRegister={() => {
                setAuthMode("register");
                setAuthNotice("");
                setShowRegister(true);
              }}
              onOpenOnboarding={() => setShowOnboarding(true)}
            />
          }
        />
        <Route path="/play" element={playMode === "tournament" && authChecked ? (
          <main className="main-page-scroll bt-page">
            <PlayModeSwitcher />
            <BandTournament key={playOwnerKey(user)} onRegister={openRegister} />
            <SiteFooter />
          </main>
        ) : null} />
        <Route
          path="/pvp"
          element={<Navigate to={`/play?mode=human${location.hash}`} replace />}
        />
        <Route path="/review" element={<Navigate to="/mistakes?tab=history" replace />} />
        <Route path="/review/game/:gameId" element={<GameReviewPage />} />
        <Route path="/mistakes" element={<GameMistakesPage />} />
        <Route path="/mistakes/:mistakeId" element={<GameMistakesPage />} />
        <Route
          path="/oauth/callback"
          element={<OAuthCallbackPage onSuccess={setUser} />}
        />
        <Route
          path="/arena"
          element={!authChecked ? null : user ? <Arena /> : <Navigate to="/profile" replace />}
        />
        <Route
          path="/puzzles"
          element={
            !authChecked ? null : user ? (
              <PuzzlesPage
                user={user}
                onOpenOnboarding={() => setShowOnboarding(true)}
                onRegister={openRegister}
              />
            ) : (
              <AccessWall
                kicker="Шахматные задачи"
                title="Задачи доступны после регистрации"
                text="Создайте аккаунт, чтобы решать задачи, сохранять прогресс и получать персональные тренировки. Это займёт минуту."
                onRegister={openRegister}
              />
            )
          }
        />
        <Route
          path="/training"
          element={
            !authChecked ? null : user ? (
              <TrainingPage user={user} onRegister={openRegister} />
            ) : (
              <AccessWall
                kicker="Обучение"
                title="Обучение доступно после регистрации"
                text="Создайте аккаунт, чтобы проходить уроки, выполнять задания и сохранять прогресс обучения. Это займёт минуту."
                onRegister={openRegister}
              />
            )
          }
        />
        <Route
          path="/profile"
          element={
            <UserProfilePage
              user={user}
              onUserChange={setUser}
              onOpenOnboarding={() => setShowOnboarding(true)}
            />
          }
        />
        <Route
          path="/gigacoins"
          element={!authChecked ? null : user ? (
            <GigacoinShopPage onUserChange={setUser} />
          ) : (
            <Navigate to="/profile" replace />
          )}
        />
        <Route
          path="/rewards"
          element={!authChecked ? null : user ? (
            <main className="user-profile-page rewards-page">
              <Leaderboard />
              <Achievements />
              <DailyQuests />
              <WeekPlan />
              <SiteFooter />
            </main>
          ) : (
            <Navigate to="/profile" replace />
          )}
        />
        <Route
          path="/level-test"
          element={
            !authChecked ? null : user ? (
              <LevelTestPage />
            ) : (
              // Тест уровня требует аккаунт: сервер вернёт 401 без токена.
              <div className="training-page training-page--centered">
                <div className="training-center-wrap">
                  <div className="training-register-wall">
                    <div className="training-kicker">Проверка уровня</div>
                    <h1>Тест доступен после регистрации</h1>
                    <p>
                      Тест из 20 задач помогает оценить тактику. Игровой рейтинг
                      повышается в партиях с людьми и турнирах с ботами.
                    </p>
                    <button
                      type="button"
                      className="training-primary-btn"
                      onClick={() => {
                        setAuthMode("register");
                        setAuthNotice("");
                        setShowRegister(true);
                      }}
                    >
                      Зарегистрироваться
                    </button>
                  </div>
                </div>
                <SiteFooter />
              </div>
            )
          }
        />
        <Route
          path="/admin"
          element={
            !authChecked ? null : isAdmin ? (
              <AdminPage />
            ) : (
              // Гость/ученик не должны видеть админку - уводим в профиль.
              <Navigate to="/profile" replace />
            )
          }
        >
          <Route index element={<AdminUsersPanel user={user} onUserChange={setUser} />} />
          <Route path="chats" element={<AdminChatsPanel />} />
          <Route path="documents" element={<AdminDocumentsPanel />} />
          <Route path="analytics" element={<AdminAnalyticsPanel />} />
          <Route path="database" element={<AdminDatabasePanel />} />
          {/* Справочники переехали в панель «База данных» - старые ссылки ведут туда. */}
          <Route path="catalogs" element={<Navigate to="/admin/database" replace />} />
          <Route path="ai" element={<AdminAiPanel />} />
          <Route path="logs" element={<AdminLogsPanel />} />
          <Route path="*" element={<Navigate to="/admin" replace />} />
        </Route>
      </Routes>
      {shouldKeepPlayMounted(playActive, playWasOpened) && (
        // Keep both opponent modes mounted so switching tabs preserves boards,
        // move history, chat, PvP room state and its live connection. Changing
        // the account forces fresh game trees to prevent cross-account leakage.
        <div
          data-gigachess-retained-play=""
          aria-hidden={!playActive}
          inert={!playActive}
          style={{ display: playActive ? "contents" : "none" }}
        >
          <div
            aria-hidden={!robotModeActive}
            inert={!robotModeActive}
            style={{ display: robotModeActive ? "contents" : "none" }}
          >
            <MainPage key={playOwnerKey(user)} user={user} active={robotModeActive} />
          </div>
          <div
            aria-hidden={!humanModeActive}
            inert={!humanModeActive}
            style={{ display: humanModeActive ? "contents" : "none" }}
          >
            <PvpPage key={playOwnerKey(user)} user={user} onRegister={openRegister} active={humanModeActive} />
          </div>
        </div>
      )}
      <RegisterModal
        isOpen={showRegister}
        initialMode={authMode}
        notice={authNotice}
        onClose={() => {
          setShowRegister(false);
          setAuthNotice("");
        }}
        onSuccess={handleAuthSuccess}
      />
      <OnboardingModal
        isOpen={showOnboarding}
        onClose={() => setShowOnboarding(false)}
        onDone={(freshUser) => {
          if (freshUser) setUser(freshUser);
          setShowOnboarding(false);
          const knowsRules = freshUser?.onboarding?.answers?.knows_rules;
          navigate(knowsRules === "no" ? "/training?module=pieces" : "/play?mode=tournament");
        }}
      />
    </>
  );
}
