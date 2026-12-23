import { useState, useEffect, useId, useRef, useCallback, useLayoutEffect, useMemo } from "react";
import { Chessboard as ReactChessboard } from "react-chessboard";
import { Chess } from "chess.js";
import { useNavigate, useSearchParams } from "react-router-dom";
import {
  askLLM,
  fetchAdaptivePuzzles,
  fetchDailyPuzzles,
  fetchLearningProgress,
  fetchPuzzles,
  getAccessToken,
  recordPuzzleAttempt,
  requestPvpApi,
} from "../api.js";
import formatMarkdown from "../formatMarkdown.js";
import useChatAutoScroll from "../useChatAutoScroll.js";
import MiniBoard from "./MiniBoard.jsx";
import ChatCollapsedStrip from "./ChatCollapsedStrip.jsx";
import ChatCollapseIcon from "./ChatCollapseIcon.jsx";
import PuzzleRegisterGate from "./PuzzleRegisterGate.jsx";
import PuzzleReviewDue from "./PuzzleReviewDue.jsx";
import PuzzlePreviewGate from "./PuzzlePreviewGate.jsx";
import PromotionDialog from "./PromotionDialog.jsx";
import useBoardAnnotations from "../useBoardAnnotations.js";
import BoardAnnotationCircles from "./BoardAnnotationCircles.jsx";
import SiteFooter from "./SiteFooter.jsx";
import { getCheckState, getKingCheckStyle } from "../chessStatus.js";
import { playMoveSound } from "../moveSound.js";
import {
  getCourseTopicForPuzzle,
  getCourseTopicMeta,
  getNextCourseTopicMeta,
} from "../learningLinks.js";
import "./LearningCrossLinks.css";

const PIECE_IMAGES = {
  wK: "/pieces/white_king.svg",
  wQ: "/pieces/white_queen.svg",
  wR: "/pieces/white_rook.svg",
  wB: "/pieces/white_bishop.svg",
  wN: "/pieces/white_knight.svg",
  wP: "/pieces/white_pawn.svg",
  bK: "/pieces/black_king.svg",
  bQ: "/pieces/black_queen.svg",
  bR: "/pieces/black_rook.svg",
  bB: "/pieces/black_bishop.svg",
  bN: "/pieces/black_knight.svg",
  bP: "/pieces/black_pawn.svg",
};

const customPieces = Object.fromEntries(
  Object.entries(PIECE_IMAGES).map(([code, src]) => [
    code,
    () => <img src={src} draggable={false} style={{ width: "100%", height: "100%" }} />,
  ]),
);

// Пауза перед автопереключением на следующую задачу после решения (мс).
const AUTO_ADVANCE_DELAY_MS = 1800;

const THEME_LABELS = {
  mateIn1: "Мат в 1 ход",
  mateIn2: "Мат в 2 хода",
  mateIn3: "Мат в 3 хода",
  mateIn4: "Мат в 4 хода",
  fork: "Вилка",
  pin: "Связка",
  skewer: "Сквозной удар",
  discoveredAttack: "Открытая атака",
  discoveredCheck: "Шах с открывания",
  deflection: "Отвлечение",
  attraction: "Притяжение",
  sacrifice: "Жертва",
  endgame: "Эндшпиль",
  middlegame: "Миттельшпиль",
  opening: "Дебют",
  promotion: "Превращение пешки",
  backRankMate: "Мат по последней горизонтали",
  trappedPiece: "Запертая фигура",
  intermezzo: "Промежуточный ход",
  clearance: "Освобождение клетки",
  quietMove: "Тихий ход",
  hangingPiece: "Висячая фигура",
  capturingDefender: "Взятие защитника",
  advantage: "Преимущество",
  crushing: "Разгром",
  exposedKing: "Обнажённый король",
  master: "Мастерская позиция",
  mate: "Мат",
  advancedPawn: "Продвинутая пешка",
  defensiveMove: "Защитный ход",
  kingsideAttack: "Атака на королевском фланге",
  queensideAttack: "Атака на ферзевом фланге",
  bishopEndgame: "Слоновый эндшпиль",
  rookEndgame: "Ладейный эндшпиль",
  knightEndgame: "Коневой эндшпиль",
  queenEndgame: "Ферзевый эндшпиль",
  pawnEndgame: "Пешечный эндшпиль",
  mateIn5: "Мат в 5 ходов",
  smotheredMate: "Спёртый мат",
  enPassant: "Взятие на проходе",
  doubleCheck: "Двойной шах",
  underPromotion: "Тихое превращение",
};

/* Приоритет тем: чем специфичнее тактический приём, тем выше приоритет.
   Это нужно, чтобы над доской показывалась суть задачи, а не общий
   «Эндшпиль»/«Преимущество». */
const THEME_PRIORITY = [
  "mateIn1", "mateIn2", "mateIn3", "mateIn4", "mateIn5", "mate",
  "smotheredMate", "backRankMate", "doubleCheck",
  "fork", "pin", "skewer", "discoveredAttack", "discoveredCheck",
  "sacrifice", "deflection", "attraction", "intermezzo", "quietMove",
  "promotion", "underPromotion", "trappedPiece", "clearance",
  "capturingDefender", "hangingPiece", "kingsideAttack", "queensideAttack",
  "exposedKing", "enPassant",
];

const THEME_ICONS = {
  mateIn1: "♚", mateIn2: "♚", mateIn3: "♚", mateIn4: "♚", mate: "♚",
  fork: "♞", pin: "♝", skewer: "♝",
  discoveredAttack: "♜", discoveredCheck: "♜",
  deflection: "♟", attraction: "♛", sacrifice: "♛",
  endgame: "♔", middlegame: "♝", opening: "♘",
  promotion: "♟", backRankMate: "♜",
  hangingPiece: "♞", capturingDefender: "♝",
  advantage: "♟", crushing: "♛", exposedKing: "♚",
  quietMove: "♟", master: "♛",
  advancedPawn: "♟", defensiveMove: "♟", kingsideAttack: "♚",
  bishopEndgame: "♝", rookEndgame: "♜", knightEndgame: "♞",
};

function getThemeInfo(puzzle) {
  const themes = puzzle.themes || [];
  const byPriority = themes
    .filter((t) => THEME_PRIORITY.includes(t))
    .sort((a, b) => THEME_PRIORITY.indexOf(a) - THEME_PRIORITY.indexOf(b));
  const pick = byPriority[0] || themes.find((t) => THEME_ICONS[t]) || themes[0];
  if (pick) {
    return {
      key: pick,
      label: THEME_LABELS[pick] || pick,
      icon: THEME_ICONS[pick] || "♟",
    };
  }
  return { key: null, label: "Тактика", icon: "♟" };
}

export default function PuzzlesPage({ user, onRegister, onOpenOnboarding }) {
  // Свой id доски - иначе доски делят один dnd-менеджер и мини-доски
  // рисуют у курсора чужую перетаскиваемую фигуру (см. Chessboard.jsx).
  const boardId = useId();

  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const requestedTopicSlug = searchParams.get("topic");
  const requestedTopic = getCourseTopicMeta(requestedTopicSlug);
  const explicitAdaptiveMode = searchParams.get("adaptive") === "1";
  const allPuzzlesMode = searchParams.get("mode") === "all";
  const ratingMinParam = searchParams.get("rating_min");
  const ratingMin =
    ratingMinParam != null && /^\d+$/.test(ratingMinParam)
      ? Number(ratingMinParam)
      : null;
  const adaptiveMode =
    explicitAdaptiveMode ||
    (Boolean(user && getAccessToken()) &&
      !allPuzzlesMode &&
      !requestedTopicSlug &&
      ratingMin === null);

  const [puzzles, setPuzzles] = useState([]);
  const [adaptiveMeta, setAdaptiveMeta] = useState(null);
  // Сколько задач дня осталось в наборе: по нему видно, есть ли что смотреть
  // сегодня, даже если открыт персональный подбор (там задачи дня не мешаются
  // с адаптивными, и без этой строки их вообще не найти).
  const [dailyCount, setDailyCount] = useState(0);
  // Пробный режим до анкеты: сколько задач доступно и не исчерпан ли лимит.
  const [previewInfo, setPreviewInfo] = useState(null);
  const [currentIndex, setCurrentIndex] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [boardWidth, setBoardWidth] = useState(520);

  const [fen, setFen] = useState("");
  const { circles, toggleCircle, handleBoardMouseDown } = useBoardAnnotations({
    fen,
  });
  const [pendingPromotion, setPendingPromotion] = useState(null);
  const [lastMove, setLastMove] = useState(null);
  const [selectedSquare, setSelectedSquare] = useState(null);
  const [legalMovesForSelected, setLegalMovesForSelected] = useState([]);
  /*
   * Клетка и фигура, с которой началось перетаскивание: { square, piece }.
   * react-chessboard прячет фигуру на исходной клетке (opacity: 0),
   * поэтому подсвечиваем её и рисуем полупрозрачного «призрака».
   */
  const [dragFrom, setDragFrom] = useState(null);
  const [waitingForOpponent, setWaitingForOpponent] = useState(false);
  const [showSolution, setShowSolution] = useState(false);
  const [movesLeft, setMovesLeft] = useState(0);
  const [solvedCount, setSolvedCount] = useState(0);
  /*
   * Серия живёт в sessionStorage, чтобы переживать размонтирование страницы
   * при переходе в другой раздел. Неверный ход по-прежнему прерывает её.
   */
  const [streak, setStreak] = useState(() => {
    try {
      const saved = Number(sessionStorage.getItem("gigachess:puzzle-streak") || 0);
      return Number.isFinite(saved) && saved > 0 ? saved : 0;
    } catch {
      return 0;
    }
  });
  const [bestStreak, setBestStreak] = useState(() => {
    try {
      const saved = Number(sessionStorage.getItem("gigachess:puzzle-best-streak") || 0);
      return Number.isFinite(saved) && saved > 0 ? saved : 0;
    } catch {
      return 0;
    }
  });

  const persistPuzzleStreak = (nextStreak, nextBestStreak) => {
    try {
      // Пишем синхронно в момент изменения, чтобы быстрый переход по разделам
      // не успел размонтировать страницу до сохранения эффекта React.
      sessionStorage.setItem("gigachess:puzzle-streak", String(nextStreak));
      sessionStorage.setItem(
        "gigachess:puzzle-best-streak",
        String(nextBestStreak),
      );
    } catch {
      // Если хранилище недоступно, серия живёт до ухода со страницы.
    }
  };

  /*
   * Плашка «неверный ход». Раньше отказ никак не комментировался: фигура
   * молча возвращалась на место, и непонятно было, ошибся ты или просто
   * промахнулся мышью. Плашка лежит поверх доски и гаснет сама.
   */
  const [moveError, setMoveError] = useState("");
  const moveErrorTimerRef = useRef(0);
  // Номер последней отправленной попытки: по нему отбрасываем устаревшие
  // ответы сервера, которые иначе откатывали только что начисленную серию.
  const streakSeqRef = useRef(0);

  // Показать «неверный ход» и погасить плашку через пару секунд.
  const showMoveError = useCallback(() => {
    setMoveError("Неверный ход - попробуйте другой.");
    window.clearTimeout(moveErrorTimerRef.current);
    moveErrorTimerRef.current = window.setTimeout(() => setMoveError(""), 3000);
  }, []);

  // Снять плашку сразу: при смене задачи или верном ходе таймеру ждать нечего.
  const clearMoveError = useCallback(() => {
    window.clearTimeout(moveErrorTimerRef.current);
    setMoveError("");
  }, []);

  useEffect(() => () => window.clearTimeout(moveErrorTimerRef.current), []);

  const [hintArrow, setHintArrow] = useState(null);
  const [boardArrows, setBoardArrows] = useState([]);
  const [boardOrientation, setBoardOrientation] = useState("white");
  const [puzzleSolved, setPuzzleSolved] = useState(false);
  const [regGate, setRegGate] = useState(false);
  // Гейт анкеты на последнем ходу последней пробной задачи.
  const [previewGate, setPreviewGate] = useState(false);

  // Гейт показывается на предпоследнем ходу только незарегистрированным.
  const showRegGate = regGate && !user;

  const [chatMessages, setChatMessages] = useState([
    {
      role: "ai",
      text: "Задайте вопрос по текущей позиции, и я помогу разобраться!",
    },
  ]);
  const [chatInput, setChatInput] = useState("");
  const [chatLoading, setChatLoading] = useState(false);
  const chatMessagesRef = useChatAutoScroll(chatMessages);

  /*
   * Чат можно свернуть в узкую полосу (как на главной): колонка чата
   * в гриде сужается, а освободившаяся ширина уходит доске.
   */
  const [chatCollapsed, setChatCollapsed] = useState(false);

  /*
   * Плавное сворачивание чата: едет третья колонка грида, поэтому
   * вместе с ней плавно расширяется колонка доски, а сама доска
   * съезжает к середине. Ширину развёрнутой колонки запоминаем
   * замером - она зависит от окна.
   */
  const layoutRef = useRef(null);
  const chatPanelRef = useRef(null);
  const naturalColRef = useRef(0);
  const interruptedColRef = useRef(0);
  // Ширина колонки доски в целевом состоянии: нужна расчёту размера,
  // пока колонки ещё едут.
  const boardColTargetRef = useRef(0);

  useLayoutEffect(() => {
    const layout = layoutRef.current;
    const boardSection = layout?.querySelector(".puzzle-board-section");
    const board = boardSection?.querySelector(".puzzle-board-wrapper");
    const controls = boardSection?.querySelector(".puzzle-controls");

    /*
     * Плашки с сообщением над кнопками больше нет, поэтому высота
     * строки доски складывается только из самой доски и кнопок.
     */
    if (!layout || !boardSection || !board || !controls) return undefined;

    const measureRow = () => {
      const boardHeight = board.getBoundingClientRect().height;
      const controlsHeight = controls.getBoundingClientRect().height;
      const gap = parseFloat(getComputedStyle(boardSection).rowGap) || 0;
      layout.style.setProperty(
        "--puzzle-board-row-height",
        `${Math.ceil(boardHeight + controlsHeight + gap)}px`,
      );
    };

    measureRow();
    const observer = new ResizeObserver(measureRow);
    observer.observe(board);
    observer.observe(controls);

    return () => observer.disconnect();
  }, [loading, boardWidth]);

  useEffect(() => {
    const layout = layoutRef.current;
    const chat = chatPanelRef.current;

    if (!layout || !chat || chatCollapsed) {
      return undefined;
    }

    const remember = () => {
      if (layout.classList.contains("puzzles-layout--chat-sliding")) return;
      const width = chat.getBoundingClientRect().width + 24;
      if (width > 24) naturalColRef.current = width;
    };

    remember();

    const observer = new ResizeObserver(remember);
    observer.observe(chat);

    return () => observer.disconnect();
    // loading в зависимостях: до готовой раскладки панели в DOM нет,
    // и запомнить ширину можно только после её появления.
  }, [chatCollapsed, loading]);

  useLayoutEffect(() => {
    const layout = layoutRef.current;
    const chat = chatPanelRef.current;

    if (!layout || !chat) {
      return undefined;
    }

    // Снимаем остатки прошлой анимации, иначе замерим не ту ширину.
    layout.classList.remove(
      "puzzles-layout--chat-sliding",
      "puzzles-layout--chat-reveal"
    );
    layout.style.gridTemplateColumns = "";
    chat.style.minWidth = "";
    chat.style.maxWidth = "";

    /*
     * Документ уже в целевом состоянии: запоминаем ширину колонки
     * доски - по ней посчитается размер самой доски (эффект ниже).
     */
    const boardCol = layout.querySelector(".puzzle-board-section");
    boardColTargetRef.current = boardCol ? boardCol.clientWidth : 0;

    /* На узком экране колонки идут друг под другом (см. style.css),
       и анимировать ширину нечего: состояние переключается сразу. */
    if (
      typeof window.matchMedia === "function" &&
      window.matchMedia("(max-width: 1450px)").matches
    ) {
      interruptedColRef.current = 0;
      return undefined;
    }

    const targetCol = chatCollapsed
      ? 48
      : chat.getBoundingClientRect().width;
    const fromCol =
      interruptedColRef.current ||
      (chatCollapsed ? naturalColRef.current : 48);

    interruptedColRef.current = 0;

    if (!fromCol || Math.abs(targetCol - fromCol) < 1) {
      return undefined;
    }

    const reduceMotion =
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const duration = reduceMotion ? 0 : 340;
    const easing = "cubic-bezier(0.4, 0, 0.2, 1)";

    // Средняя колонка остаётся гибкой: она и забирает освободившуюся
    // ширину, пока крайняя колонка едет.
    const [infoCol] = getComputedStyle(layout).gridTemplateColumns.split(" ");
    const track = (width) =>
      `${infoCol} minmax(0, 1fr) ${width}px`;

    layout.classList.add("puzzles-layout--chat-sliding");
    // Свёрнутая панель ограничена 48px, развёрнутая - 320px: на время
    // проезда ограничения снимаем, иначе панель не тянется за колонкой.
    chat.style.minWidth = "0";
    chat.style.maxWidth = "none";

    const animation = layout.animate(
      [
        { gridTemplateColumns: track(fromCol) },
        { gridTemplateColumns: track(targetCol) },
      ],
      { duration, easing }
    );

    const finish = () => {
      layout.style.gridTemplateColumns = "";
      chat.style.minWidth = "";
      chat.style.maxWidth = "";
      layout.classList.remove("puzzles-layout--chat-sliding");
      layout.classList.add("puzzles-layout--chat-reveal");

      if (!chatCollapsed) {
        naturalColRef.current = chat.getBoundingClientRect().width;
      }

      window.setTimeout(() => {
        layout.classList.remove("puzzles-layout--chat-reveal");
      }, 260);
    };

    animation.addEventListener("finish", finish, { once: true });

    return () => {
      if (animation.playState === "running") {
        interruptedColRef.current = chat.getBoundingClientRect().width;
      }

      animation.cancel();
    };
  }, [chatCollapsed]);

  const gameRef = useRef(new Chess());
  const checkState = useMemo(() => getCheckState(fen), [fen]);
  const solutionMovesRef = useRef([]);
  const playerMovesRef = useRef([]);
  const solutionIndexRef = useRef(0);
  // Пользовался ли игрок подсказкой при решении текущей задачи. Решение
  // с подсказкой сбрасывает серию пазлов в 0.
  const usedHintRef = useRef(false);
  const puzzlesRef = useRef([]);
  // Уникальные задачи, решённые за текущую загрузку страницы. Повторное
  // решение той же задачи не приближает пробный лимит.
  const solvedPuzzleIdsRef = useRef(new Set());
  // Задачи, на которых за эту загрузку страницы была ошибка. Пазл с ошибкой
  // больше не может расти серию: его повторное решение нейтрально.
  const failedPuzzleIdsRef = useRef(new Set());
  // Задачи, открытые из блока повторения ошибок: по ним дополнительно
  // обновляем SRS-расписание (next_review_at), а не только статистику.
  const reviewPuzzleIdsRef = useRef(new Set());
  const loadSeqRef = useRef(0);

  useEffect(() => {
    // Замеряем только готовую раскладку: на экране загрузки её нет
    // в DOM (другая ветка), querySelector вернул бы null и размер
    // посчитался бы от окна - с переполнением и без пересчёта.
    if (loading) return;
    const updateSize = () => {
      // Ширина - по формуле от окна (колонки грида фиксированы).
      // Свёрнутый чат занимает 48px полосы + 24px отступа, остальное
      // достаётся доске (см. .puzzles-layout--chat-collapsed).
      const isMobile = window.matchMedia("(max-width: 1000px)").matches;
      const infoW = isMobile ? 0 : 280;
      const chatReserve = chatCollapsed ? 64 : 480;
      const hGaps = isMobile ? 48 : 64; // gaps + паддинги + скроллбар
      const layoutEl = document.querySelector(".puzzles-layout");
      const availW = isMobile
        ? (layoutEl?.clientWidth || window.innerWidth) - hGaps
        : window.innerWidth - infoW - chatReserve - hGaps;
      // Высота - видимая область страницы (без топбара и футера), а не
      // высота самой раскладки: она теперь растягивается по содержимому,
      // и замер её clientHeight дал бы петлю (доска растит саму себя).
      const belowBoard = 175;
      const shellEl = document.querySelector(".puzzles-page-shell");
      const footerEl = document.querySelector(
        ".puzzles-page-shell > .site-footer"
      );
      const viewH = shellEl
        ? shellEl.clientHeight - (footerEl?.offsetHeight || 0)
        : window.innerHeight;
      const availH = viewH - belowBoard;
      // Страховка от переполнения колонки: доска никогда не шире
      // реальной ширины своей грид-колонки минус рамка обёртки (38px).
      // Иначе доска залезает на инфо-панель и чат (так и было).
      const colEl = document.querySelector(".puzzle-board-section");
      /*
       * Пока колонка чата едет, живой замер колонки доски показывает
       * промежуточную ширину - берём целевую, её запомнила анимация.
       */
      const targetCol = boardColTargetRef.current;
      boardColTargetRef.current = 0;
      const boardChrome = isMobile ? 22 : 38;
      const colW = targetCol
        ? targetCol - boardChrome
        : colEl
          ? colEl.clientWidth - boardChrome
          : Infinity;
      const size = Math.floor(
        Math.min(Math.max(availW, isMobile ? 240 : 280), Math.max(availH, 280), colW),
      );
      setBoardWidth(Math.max(isMobile ? 240 : 320, Math.min(size, 780)));
    };
    updateSize();
    window.addEventListener("resize", updateSize);
    return () => window.removeEventListener("resize", updateSize);
  }, [loading, chatCollapsed]);

  const countPlayerMoves = useCallback((movesStr) => {
    const moves = movesStr.trim().split(/\s+/).filter(Boolean);
    return Math.ceil(moves.length / 2);
  }, []);

  const loadPuzzle = useCallback(
    (index) => {
      const puzzleList = puzzlesRef.current;
      if (!puzzleList[index]) return;
      const puzzle = puzzleList[index];

      const seq = loadSeqRef.current + 1;
      loadSeqRef.current = seq;

      const game = new Chess(puzzle.fen);
      gameRef.current = game;
      setFen(game.fen());
      setPendingPromotion(null);
      setSelectedSquare(null);
      setLegalMovesForSelected([]);
      setDragFrom(null);
      setWaitingForOpponent(false);
      setShowSolution(false);
      setLastMove(null);
      setHintArrow(null);
      setBoardArrows([]);
      setPuzzleSolved(false);
      setRegGate(false);
      setPreviewGate(false);
      clearMoveError();

      const turn = puzzle.fen.split(" ")[1];
      setBoardOrientation(turn === "b" ? "black" : "white");

      const moves = (puzzle.moves || "").trim().split(/\s+/).filter(Boolean);
      solutionMovesRef.current = moves;
      playerMovesRef.current = [];
      usedHintRef.current = false;
      solutionIndexRef.current = 0;
      setMovesLeft(countPlayerMoves(puzzle.moves));
    },
    [countPlayerMoves, clearMoveError],
  );

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    setSolvedCount(0);
    solvedPuzzleIdsRef.current = new Set();
    failedPuzzleIdsRef.current = new Set();
    setAdaptiveMeta(null);
    setPreviewInfo(null);
    setDailyCount(0);

    const request = adaptiveMode
      ? fetchAdaptivePuzzles(20)
      : fetchPuzzles(20, requestedTopic?.slug || null, ratingMin);
    // Ежедневный набор грузим параллельно и мягко: если он недоступен,
    // практика работает как обычно, без плашки «Задача дня». Запрос идёт
    // всегда, когда пользователь вошёл, - даже в персональном подборе
    // счётчик показывает, что задачи дня есть, и даёт к ним перейти.
    // В сам набор подбора задачи дня не подмешиваем: там подборка
    // собрана под слабые места, и задачи дня её ломают.
    const mergeDaily = !adaptiveMode && !requestedTopic;
    const dailyRequest =
      Boolean(user?.id) && Boolean(getAccessToken())
        ? fetchDailyPuzzles().catch(() => null)
        : Promise.resolve(null);

    Promise.all([request, dailyRequest])
      .then(([data, daily]) => {
        if (cancelled) return;
        const qs = data.puzzles || [];
        const preview = data.preview === true;
        // Задачи дня идут первыми и помечаются для плашки. Уже решённые
        // сегодня не повторяем: практика не должна начинаться с пройденного.
        const dailyAll = (daily?.puzzles || []).map((puzzle) => ({ ...puzzle, daily: true }));
        const dailyPuzzles = dailyAll.filter((puzzle) => !puzzle.solved_today);
        setDailyCount(dailyAll.length);
        const dailyIds = new Set(dailyAll.map((puzzle) => String(puzzle.id)));
        const merged = mergeDaily
          ? [
              ...dailyPuzzles,
              ...dailyAll.filter((puzzle) => puzzle.solved_today),
              ...qs.filter((puzzle) => !dailyIds.has(String(puzzle.id))),
            ]
          : qs;
        setPreviewInfo(
          preview
            ? {
                locked: Boolean(data.preview_locked),
                remaining: Number(data.preview_remaining ?? 0),
                limit: Number(data.preview_limit ?? 3),
              }
            : null,
        );
        if (merged.length === 0) {
          puzzlesRef.current = [];
          setPuzzles([]);
          if (!(preview && data.preview_locked)) {
            setError(
              adaptiveMode
                ? "Пока не удалось подобрать персональную тренировку."
                : requestedTopic
                  ? `Для темы «${requestedTopic.title}» пока нет доступных пазлов.`
                  : ratingMin != null
                    ? `Пока нет доступных пазлов с рейтингом от ${ratingMin}.`
                    : "Нет доступных задач",
            );
          }
          return;
        }
        if (adaptiveMode) {
          setAdaptiveMeta({
            weakTopics: data.weak_topics || [],
            strongTopics: data.strong_topics || [],
            allocation: data.allocation || null,
            playerLevel: data.player_level || null,
          });
        }
        puzzlesRef.current = merged;
        setPuzzles(merged);
        setCurrentIndex(0);
      })
      .catch((e) => {
        if (cancelled) return;
        setError("Ошибка загрузки задач: " + (e.response?.data?.detail || e.message));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [adaptiveMode, ratingMin, requestedTopic?.slug, requestedTopic?.title, user?.id]);

  useEffect(() => {
    if (puzzles.length > 0 && puzzles[currentIndex]) {
      loadPuzzle(currentIndex);
    }
  }, [currentIndex, puzzles, loadPuzzle]);

  /*
   * Вошедшему пользователю серию ведёт сервер. При открытии страницы
   * показываем его значение, а не sessionStorage: там мог остаться счёт
   * с прошлого захода, и на первой же попытке число менялось «само» -
   * серия «начислилась и сразу откатилась».
   */
  useEffect(() => {
    if (!user || !getAccessToken()) return undefined;
    let active = true;
    fetchLearningProgress()
      .then((data) => {
        if (!active) return;
        const serverStreak = Number(data?.puzzle_streak);
        if (!Number.isFinite(serverStreak)) return;
        setStreak(serverStreak);
        setBestStreak((prev) => {
          const nextBest = Math.max(prev, serverStreak);
          persistPuzzleStreak(serverStreak, nextBest);
          return nextBest;
        });
      })
      .catch(() => {
        // Без прогресса остаётся локальный счёт из sessionStorage.
      });
    return () => {
      active = false;
    };
  }, [user]);

  const currentPuzzle = puzzles[currentIndex];
  const themeInfo = currentPuzzle
    ? getThemeInfo(currentPuzzle)
    : { key: null, label: "Тактика", icon: "♟" };
  // Сторона, за которую нужно найти ходы, - это очередь хода из FEN
  // (в lichess-паззлах игрок всегда ходит первым). boardOrientation
  // выставляется по тому же признаку в loadPuzzle.
  const sideToMove = currentPuzzle?.fen?.split(" ")?.[1] === "b" ? "b" : "w";

  const showModeSwitcher =
    Boolean(user && getAccessToken()) &&
    !requestedTopicSlug &&
    ratingMin === null;
  const relatedCourseTopic =
    getCourseTopicMeta(currentPuzzle?.adaptive_topic) ||
    requestedTopic ||
    getCourseTopicForPuzzle(currentPuzzle);
  // Последняя задача текущей пачки: после её решения вместо автоперехода
  // показываем выбор - следующая тема или список уроков.
  const isLastPuzzle =
    puzzles.length > 0 && currentIndex === puzzles.length - 1;
  const completionTopic = requestedTopic || relatedCourseTopic;
  const nextTopic = getNextCourseTopicMeta(completionTopic?.slug);

  // Задачи дня живут в общем наборе первыми. В персональном подборе их нет,
  // поэтому кнопка ведёт в общий набор: иначе до них не добраться.
  const dailyIndexes = puzzles.reduce(
    (acc, puzzle, index) => (puzzle.daily ? [...acc, index] : acc),
    [],
  );
  const nextDailyIndex = dailyIndexes.find((index) => index > currentIndex);
  const openDailyPuzzles = () => {
    if (dailyIndexes.length) {
      setCurrentIndex(nextDailyIndex ?? dailyIndexes[0]);
      return;
    }
    navigate("/puzzles?mode=all");
  };

  // Счётчики в навигации раздельные: задачи дня не раздувают общий набор,
  // иначе получается «1 / 23» вместо «1 / 20 + 3 задачи дня».
  const dailyPosition = dailyIndexes.indexOf(currentIndex);
  const regularBefore = dailyIndexes.filter((index) => index < currentIndex).length;
  const regularTotal = Math.max(0, puzzles.length - dailyIndexes.length);
  const navCounter = currentPuzzle?.daily
    ? `Задача дня ${dailyPosition + 1} / ${dailyIndexes.length}`
    : regularTotal > 0
      ? `Задача ${currentIndex - regularBefore + 1} / ${regularTotal}`
      : null;

  // Пробный доступ исчерпан: либо бэкенд уже вернул пусто (лимит на сегодня
  // выбран), либо на третьей решённой задаче открыт гейт анкеты.
  const previewLocked =
    Boolean(previewInfo) && (previewInfo.locked || previewGate);

  // Гейт анкеты показываем на последнем ходу ТРЕТЬЕЙ решённой за сегодня
  // задачи, а не на последней задаче в списке. previewInfo.remaining -
  // сколько ещё можно решить сегодня с учётом прошлых заходов, поэтому
  // в этой сессии гейт включается после (remaining - 1) новых решений.
  // Какую именно из оставшихся задач пользователь решит третьей - не важно.
  const previewGateAfterSolved = previewInfo
    ? Math.max(0, previewInfo.remaining - 1)
    : null;
  const isPreviewGatePuzzle =
    Boolean(previewInfo) &&
    !previewInfo.locked &&
    puzzles.length > 0 &&
    solvedCount >= previewGateAfterSolved &&
    !(currentPuzzle?.id && solvedPuzzleIdsRef.current.has(currentPuzzle.id));

  // «Позже» в пробном гейте: если задача на доске есть - просто закрываем
  // напоминание, доска остаётся на последнем ходу без сделанного хода.
  // Если задач нет (дневной лимит выбран на загрузке) - уходим на главную.
  const handlePreviewLater = useCallback(() => {
    if (puzzlesRef.current.length > 0) {
      setPreviewGate(false);
      return;
    }
    navigate("/");
  }, [navigate]);

  const savePuzzleProgress = useCallback(
    (correct, usedHint = false) => {
      if (!currentPuzzle?.id || !getAccessToken()) return;
      /*
       * Попытки уходят параллельно, и ответы могут прийти не по порядку:
       * ответ на неверный ход, отправленный раньше, приходил после ответа
       * на верный - и обнулял только что полученную серию. Применяем
       * только ответ на последнюю отправленную попытку.
       */
      const seq = (streakSeqRef.current += 1);
      // Повторение ошибок ведёт своё расписание: результат уходит и в SRS,
      // иначе next_review_at у задачи никогда не обновится.
      if (reviewPuzzleIdsRef.current.has(currentPuzzle.id)) {
        requestPvpApi("POST", "/api/learning/puzzles/review-result", {
          puzzle_id: currentPuzzle.id,
          correct,
          hint_used: usedHint,
        }).catch(() => {
          // Ошибка расписания не должна мешать решению задачи.
        });
      }
      recordPuzzleAttempt(
        currentPuzzle.id,
        correct,
        correct ? playerMovesRef.current : [],
        usedHint,
      )
        .then((data) => {
          window.dispatchEvent(new Event("sfedu-progress-updated"));
          if (seq !== streakSeqRef.current) return;
          // Сервер - источник истины для серии: локальный счётчик
          // синхронизируем с его значением. Так повторное решение пазла
          // (в том числе с прошлых заходов на страницу) не начисляет и не
          // сбрасывает серию: он один знает, решалась ли задача раньше.
          const serverStreak = Number(data?.puzzle_streak);
          if (Number.isFinite(serverStreak)) {
            setStreak(serverStreak);
            setBestStreak((prev) => {
              const nextBest = Math.max(prev, serverStreak);
              persistPuzzleStreak(serverStreak, nextBest);
              return nextBest;
            });
          }
        })
        .catch(() => {
          // Ошибка статистики не должна мешать решению самой задачи.
        });
    },
    [currentPuzzle?.id],
  );

  const handleMove = useCallback(
    (sourceSquare, targetSquare, promotionChoice = null) => {
      if (waitingForOpponent || showSolution || showRegGate || previewGate) return false;

      /*
       * Вошедшему пользователю серию считает сервер: только он знает,
       * решалась ли задача раньше (в этой сессии, в прошлые заходы или
       * в прошлые дни), и положен ли за неё прирост. Локальная
       * арифметика на повторных решениях расходилась с сервером -
       * отсюда «начислилось и сразу откатилось».
       */
      const syncedStreak = Boolean(getAccessToken());

      // Сейчас очередь хода соперника: его ответ ставит таймер на 400 мс.
      // Быстрый клик в это окно раньше попадал в ветку «неверный ход» и
      // записывался как ошибка, хотя игрок ещё не мог ошибиться.
      if (solutionIndexRef.current % 2 !== 0) return false;

      const game = gameRef.current;
      const movingPiece = game.get(sourceSquare);
      const isPromotion = Boolean(
        movingPiece?.type === "p" &&
        game.moves({ square: sourceSquare, verbose: true }).some(
          (move) => move.to === targetSquare && move.promotion,
        ),
      );
      if (isPromotion && !promotionChoice) {
        setPendingPromotion({
          sourceSquare,
          targetSquare,
          color: movingPiece.color,
        });
        setSelectedSquare(null);
        setLegalMovesForSelected([]);
        return true;
      }

      const expectedMove = solutionMovesRef.current[solutionIndexRef.current];
      if (!expectedMove) return false;

      /*
       * Нелегальный для позиции ход - это промах мышью, а не ошибка решения.
       * Раньше он попадал в ветку ниже: обнулял серию, отправлял на сервер
       * попытку с correct=false и навсегда помечал задачу «проваленной»,
       * поэтому даже верное решение потом не росло в серию.
       */
      const legalTargets = game
        .moves({ square: sourceSquare, verbose: true })
        .map((move) => move.to);
      if (!legalTargets.includes(targetSquare)) return false;

      const expectedCore = expectedMove.substring(0, 4);
      const moveCore = sourceSquare + targetSquare;
      const selectedPromotion = isPromotion ? promotionChoice || "q" : null;
      const expectedPromotion = expectedMove[4] || "q";
      const moveMatches =
        moveCore === expectedCore &&
        (!isPromotion || selectedPromotion === expectedPromotion);

      if (moveMatches) {
        // Третья решённая за сегодня задача: не даём дорешить без анкеты.
        // Вместо завершающего (решающего) хода показываем окно с анкетой.
        if (
          isPreviewGatePuzzle &&
          solutionIndexRef.current === solutionMovesRef.current.length - 1
        ) {
          setPreviewGate(true);
          return true;
        }

        const promo = isPromotion ? selectedPromotion : "q";
        const move = game.move({
          from: sourceSquare,
          to: targetSquare,
          promotion: promo,
        });
        if (!move) return false;
        playerMovesRef.current.push(`${move.from}${move.to}${move.promotion || ""}`.toLowerCase());

        playMoveSound();
        setFen(game.fen());
        setLastMove({ from: sourceSquare, to: targetSquare });
        setSelectedSquare(null);
        setLegalMovesForSelected([]);
        setHintArrow(null);
        setBoardArrows([]);
        solutionIndexRef.current++;

        const totalMoves = solutionMovesRef.current.length;
        const remaining = totalMoves - solutionIndexRef.current;
        setMovesLeft(Math.ceil(remaining / 2));

        if (solutionIndexRef.current >= totalMoves) {
          // Пазл, на котором в этой загрузке страницы уже была ошибка,
          // больше не может расти серию: его решение нейтрально.
          const isFailedRetry = failedPuzzleIdsRef.current.has(currentPuzzle?.id);
          // Возврат к уже решённой в этой сессии задаче: сервер такие
          // повторы считает нейтральными, локальный счётчик обязан вести
          // себя так же, иначе серия «начисляется и сразу откатывается».
          const isRepeatSolve = Boolean(
            currentPuzzle?.id && solvedPuzzleIdsRef.current.has(currentPuzzle.id),
          );
          if (currentPuzzle?.id) {
            solvedPuzzleIdsRef.current.add(currentPuzzle.id);
          }
          setSolvedCount(solvedPuzzleIdsRef.current.size);
          clearMoveError();
          if (usedHintRef.current) {
            // Решение с подсказкой не растягивает серию, а обрывает её:
            // задача засчитана как решённая, стрик сбрасывается в 0.
            // Вошедшему пользователю ноль присылает сервер (см. ниже).
            if (!syncedStreak) {
              persistPuzzleStreak(0, bestStreak);
              setStreak(0);
            }
            setPuzzleSolved(true);
            savePuzzleProgress(true, true);
            return true;
          }
          if (isFailedRetry || isRepeatSolve) {
            // Серия не растёт за повторное решение пазла с ошибкой в прошлом
            // и за возврат к уже решённой задаче, но и не обрывается.
            setPuzzleSolved(true);
            savePuzzleProgress(true);
            return true;
          }
          if (syncedStreak) {
            // Счёт серии ведёт сервер: он один знает, решалась ли задача
            // раньше (в прошлых заходах на страницу или в прошлые дни) и
            // положен ли прирост. Ответ с точным значением приходит в
            // savePuzzleProgress и сам выставляет счётчик.
            setPuzzleSolved(true);
            savePuzzleProgress(true);
            return true;
          }
          // Гость: сохранять статистику некуда, серию считаем локально.
          const nextStreak = streak + 1;
          const nextBestStreak = Math.max(bestStreak, nextStreak);
          persistPuzzleStreak(nextStreak, nextBestStreak);
          setStreak(nextStreak);
          setBestStreak(nextBestStreak);
          setPuzzleSolved(true);
          savePuzzleProgress(true);
          return true;
        }

        // Предпоследний ход игрока сделан (остался ответ соперника и финальный
        // ход) - незарегистрированный обязан зарегистрироваться, дальше нельзя.
        if (remaining === 2 && !user) setRegGate(true);

        if (
          solutionIndexRef.current % 2 === 1 &&
          solutionIndexRef.current < totalMoves
        ) {
          setWaitingForOpponent(true);
          const seqAtStart = loadSeqRef.current;
          setTimeout(() => {
            if (seqAtStart !== loadSeqRef.current) return;
            const oppUci =
              solutionMovesRef.current[solutionIndexRef.current];
            if (oppUci) {
              const oppFrom = oppUci.substring(0, 2);
              const oppTo = oppUci.substring(2, 4);
              const oppPromo =
                oppUci.length > 4 ? oppUci[4] : undefined;
              const oppMove = game.move({
                from: oppFrom,
                to: oppTo,
                promotion: oppPromo || "q",
              });
              if (oppMove) {
                playMoveSound();
                setFen(game.fen());
                setLastMove({ from: oppFrom, to: oppTo });
                solutionIndexRef.current++;
                const rem = totalMoves - solutionIndexRef.current;
                setMovesLeft(Math.ceil(rem / 2));
              }
            }
            setWaitingForOpponent(false);
          }, 400);
        }

        return true;
      }

      // Ошибка рвёт серию: счётчик обнуляется.
      // Вошедшему пользователю ноль присылает сервер - он же не трогает
      // серию, если этот пазл уже решался раньше (см. backend).
      if (!syncedStreak) {
        persistPuzzleStreak(0, bestStreak);
        setStreak(0);
      }
      if (currentPuzzle?.id) {
        // С этого момента пазл «пробован с ошибкой»: его повторное верное
        // решение в этой сессии не будет расти серию.
        failedPuzzleIdsRef.current.add(currentPuzzle.id);
      }
      showMoveError();
      savePuzzleProgress(false);
      return false;
    },
    [
      waitingForOpponent,
      showSolution,
      showRegGate,
      previewGate,
      isPreviewGatePuzzle,
      currentPuzzle?.id,
      user,
      savePuzzleProgress,
      streak,
      bestStreak,
      showMoveError,
      clearMoveError,
    ],
  );

  const handleBoardPieceDrop = useCallback(
    (sourceSquare, targetSquare) => {
      const game = gameRef.current;
      const piece = game.get(sourceSquare);
      const isPromotion = Boolean(
        piece?.type === "p" &&
        game.moves({ square: sourceSquare, verbose: true }).some(
          (move) => move.to === targetSquare && move.promotion,
        ),
      );
      if (isPromotion) {
        setPendingPromotion({ sourceSquare, targetSquare, color: piece.color });
        setSelectedSquare(null);
        setLegalMovesForSelected([]);
        return false;
      }
      return handleMove(sourceSquare, targetSquare);
    },
    [handleMove],
  );

  const handlePieceDragBegin = useCallback((piece, sourceSquare) => {
    setDragFrom({ square: sourceSquare, piece });
  }, []);

  const handlePieceDragEnd = useCallback(() => {
    setDragFrom(null);
  }, []);

  const handlePromotionChoice = useCallback(
    (piece) => {
      if (!pendingPromotion) return;
      const { sourceSquare, targetSquare } = pendingPromotion;
      setPendingPromotion(null);
      handleMove(sourceSquare, targetSquare, piece);
    },
    [handleMove, pendingPromotion],
  );

  const onSquareClick = useCallback(
    (square) => {
      if (waitingForOpponent || showSolution || showRegGate || previewGate) return;

      const game = gameRef.current;
      const piece = game.get(square);

      if (selectedSquare) {
        if (piece && piece.color === game.turn()) {
          if (square === selectedSquare) {
            setSelectedSquare(null);
            setLegalMovesForSelected([]);
            return;
          }
          setSelectedSquare(square);
          const moves = game.moves({ square, verbose: true });
          setLegalMovesForSelected(moves.map((m) => m.to));
          return;
        }

        const success = handleMove(selectedSquare, square);
        if (success) return;

        setSelectedSquare(null);
        setLegalMovesForSelected([]);
        return;
      }

      if (piece && piece.color === game.turn()) {
        setSelectedSquare(square);
        const moves = game.moves({ square, verbose: true });
        setLegalMovesForSelected(moves.map((m) => m.to));
      }
    },
    [selectedSquare, waitingForOpponent, showSolution, showRegGate, previewGate, handleMove],
  );

  const handleShowSolution = () => {
    if (!currentPuzzle) return;
    const seqAtStart = loadSeqRef.current;
    const game = new Chess(currentPuzzle.fen);
    const moves = solutionMovesRef.current;

    setShowSolution(true);
    setHintArrow(null);

    let i = 0;
    const playNext = () => {
      if (seqAtStart !== loadSeqRef.current) return;
      if (i >= moves.length) return;
      const uci = moves[i];
      const from = uci.substring(0, 2);
      const to = uci.substring(2, 4);
      const promo = uci.length > 4 ? uci[4] : undefined;
      const move = game.move({ from, to, promotion: promo || "q" });
      if (move) {
        playMoveSound();
        setFen(game.fen());
        setLastMove({ from, to });
        i++;
        if (i < moves.length) {
          setTimeout(playNext, 600);
        }
      }
    };

    setTimeout(playNext, 300);
  };

  const handleShowHint = () => {
    if (!currentPuzzle) return;
    const nextUci = solutionMovesRef.current[solutionIndexRef.current];
    if (!nextUci) return;

    usedHintRef.current = true;
    const from = nextUci.substring(0, 2);
    const to = nextUci.substring(2, 4);
    const hintArrowColor = "rgba(0, 150, 50, 0.85)";

    setHintArrow({ from, to });
    setBoardArrows([[from, to, hintArrowColor]]);
    /*
     * Текст подсказки уходит в чат, а не отдельной плашкой над кнопками:
     * плашка появлялась в потоке и сдвигала доску. В чате сообщение
     * живёт вместе с остальной перепиской и не меняет высоту доски;
     * стрелка на доске остаётся как визуальный ключ.
     *
     * Мини-доска показывает ТЕКУЩУЮ позицию: подсказка относится к ходу
     * из неё, а не из начальной позиции задачи (после пары ходов стрелка
     * на старой диаграмме указывала бы в пустоту).
     */
    setChatMessages((prev) => [
      ...prev,
      {
        role: "ai",
        text: `💡 Подсказка: попробуйте ход с ${from} на ${to}.`,
        fen,
        lastMove: lastMove || null,
        arrows: [{ from, to, color: hintArrowColor }],
      },
    ]);
  };

  const handleNextPuzzle = () => {
    if (currentIndex < puzzles.length - 1) {
      setCurrentIndex((i) => i + 1);
    }
  };

  // Завершение набора: уводим на следующую тему курса либо в уроки по
  // текущей теме (если тему определить не удалось - в общий список модулей).
  const handleNextTopic = () => {
    if (!nextTopic) return;
    navigate(`/puzzles?topic=${encodeURIComponent(nextTopic.slug)}`);
  };

  const handleGoToLessons = () => {
    if (completionTopic?.slug) {
      navigate(`/training?module=${encodeURIComponent(completionTopic.slug)}`);
      return;
    }
    navigate("/training");
  };

  // Автопереключение после решения: даём полюбоваться оверлеем «Задача
  // решена!» и переходим к следующей. На последней задаче таймер не
  // ставим - оверлей остаётся, пользователь решает сам. Ручное навигирование
  // (кнопки «→»/«←») меняет currentIndex → таймер отменяется, а новая
  // задача сбрасывает puzzleSolved в loadPuzzle.
  useEffect(() => {
    if (!puzzleSolved) return undefined;
    if (currentIndex >= puzzles.length - 1) return undefined;

    const timer = setTimeout(() => {
      setCurrentIndex((i) => i + 1);
    }, AUTO_ADVANCE_DELAY_MS);

    return () => clearTimeout(timer);
  }, [puzzleSolved, currentIndex, puzzles.length]);

  const handlePrevPuzzle = () => {
    if (currentIndex > 0) {
      setCurrentIndex((i) => i - 1);
    }
  };

  const handleRestartPuzzle = () => {
    loadPuzzle(currentIndex);
  };

  const handleChatSend = async () => {
    const text = chatInput.trim();
    if (!text || chatLoading) return;
    setChatInput("");
    setChatMessages((prev) => [...prev, { role: "user", text }]);

    setChatLoading(true);
    try {
      const data = await askLLM(text, fen, [], false);
      const reply = data.reply || "Не понял вопрос.";
      setChatMessages((prev) => [
        ...prev,
        {
          role: "ai",
          text: reply,
          fen: data.fen || null,
          arrows: data.arrow ? [data.arrow] : null,
        },
      ]);
    } catch {
      setChatMessages((prev) => [
        ...prev,
        { role: "ai", text: "Ошибка соединения с сервером." },
      ]);
    }
    setChatLoading(false);
  };

  const customSquareStyles = {};

  // Подсветка последнего хода - базовая. Точки возможных ходов накладываем
  // поверх неё, иначе клетка, совпавшая с ходом соперника, теряет точку.
  if (lastMove) {
    customSquareStyles[lastMove.from] = {
      backgroundColor: "rgba(201, 169, 110, 0.45)",
    };
    customSquareStyles[lastMove.to] = {
      backgroundColor: "rgba(201, 169, 110, 0.6)",
    };
  }

  if (selectedSquare) {
    customSquareStyles[selectedSquare] = {
      backgroundColor: "rgba(201, 169, 110, 0.55)",
    };
  }

  for (const sq of legalMovesForSelected) {
    const targetPiece = gameRef.current.get(sq);
    const dotStyle = targetPiece
      ? {
          backgroundImage:
            "radial-gradient(circle, transparent 48%, rgba(20,50,33,0.4) 50%, rgba(20,50,33,0.4) 80%, transparent 82%)",
          backgroundPosition: "center",
          backgroundSize: "100% 100%",
          backgroundRepeat: "no-repeat",
        }
      : {
          backgroundImage:
            "radial-gradient(circle, rgba(20,50,33,0.55) 15%, transparent 16%)",
          backgroundPosition: "center",
          backgroundSize: "100% 100%",
          backgroundRepeat: "no-repeat",
        };
    customSquareStyles[sq] = { ...(customSquareStyles[sq] || {}), ...dotStyle };
  }

  /*
   * Красная подсветка короля накладывается последней, чтобы не теряться
   * под подсветкой последнего хода и точками возможных ходов.
   */
  if (checkState.kingSquare) {
    customSquareStyles[checkState.kingSquare] = {
      ...(customSquareStyles[checkState.kingSquare] || {}),
      ...getKingCheckStyle(checkState.isCheckmate),
    };
  }

  /*
   * «Призрак» фигуры на клетке, откуда её тянут. react-chessboard
   * скрывает оригинал, и без такого слоя теряется точка старта.
   */
  const dragGhost = (() => {
    if (!dragFrom) return null;

    const { square, piece } = dragFrom;
    const src = PIECE_IMAGES[piece];

    if (!src) return null;

    const file = square.charCodeAt(0) - 97;
    const rank = Number(square[1]);
    const squareSize = boardWidth / 8;
    const flipped = boardOrientation === "black";
    const left = (flipped ? 7 - file : file) * squareSize;
    const top = (flipped ? rank - 1 : 8 - rank) * squareSize;

    return (
      <img
        src={src}
        alt=""
        aria-hidden="true"
        draggable={false}
        style={{
          position: "absolute",
          left,
          top,
          width: squareSize,
          height: squareSize,
          opacity: 0.4,
          pointerEvents: "none",
          zIndex: 7,
        }}
      />
    );
  })();

  if (loading) {
    return (
      <div className="puzzles-page">
        <div className="puzzles-loading">Загрузка задач...</div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="puzzles-page">
        <div className="puzzles-error">{error}</div>
      </div>
    );
  }

  // Пробные задачи кончились ещё на загрузке: отдельная страница без доски.
  if (previewLocked && puzzles.length === 0) {
    return (
      <div className="puzzles-page">
        <PuzzlePreviewGate
          onOpenOnboarding={onOpenOnboarding}
          onLater={handlePreviewLater}
        />
        <SiteFooter />
      </div>
    );
  }

  return (
    <div className="puzzles-page-shell">
      <div
        ref={layoutRef}
        className={`puzzles-layout${
          chatCollapsed ? " puzzles-layout--chat-collapsed" : ""
        }`}
      >
      <div className="puzzle-brief">
        <strong>{currentPuzzle?.daily ? "Задача дня" : themeInfo.label}</strong>
        <span>Ход {sideToMove === "b" ? "чёрных" : "белых"}</span>
      </div>
      <div className="puzzle-info-panel">
        <div className="puzzle-info-heading">
          <div className="puzzle-info-heading-copy">
            {currentPuzzle?.daily && (
              <span className="puzzle-daily-badge">Задача дня</span>
            )}

            <h2 className="puzzle-theme-name">{themeInfo.label}</h2>
          </div>
        </div>

        {user && <a className="club-link" href="/arena">На время или с другом ↗</a>}


        {/*
         * Повтор ошибок: сервер отдаёт пазлы, у которых истёк интервал
         * повторения или которые были решены неверно. Выбранный пазл
         * подставляется в текущий список задач, чтобы открыться на доске
         * тем же путём, что и обычная задача.
         */}
        <PuzzleReviewDue
          onSelect={(item) => {
            const incoming = {
              id: item.puzzle_id,
              fen: item.fen,
              moves: item.moves,
              rating: item.rating,
            };
            reviewPuzzleIdsRef.current.add(incoming.id);
            const next = [incoming, ...puzzlesRef.current.filter(
              (puzzle) => puzzle.id !== incoming.id,
            )];
            puzzlesRef.current = next;
            setPuzzles(next);
            setCurrentIndex(0);
            loadPuzzle(0);
          }}
        />

        {dailyCount > 0 && (
          <div className="puzzle-daily-note">
            <span className="puzzle-daily-note-text">
              <b>Задачи дня:</b> {dailyCount} на сегодня
            </span>
            <button
              type="button"
              className="puzzle-daily-note-btn"
              onClick={openDailyPuzzles}
              disabled={Boolean(currentPuzzle?.daily) && !nextDailyIndex}
            >
              {currentPuzzle?.daily
                ? nextDailyIndex
                  ? "Следующая задача дня"
                  : "Это последняя"
                : dailyIndexes.length
                  ? "К задаче дня"
                  : "Открыть набор"}
            </button>
          </div>
        )}

        <div className="puzzle-nav-buttons" aria-label="Навигация по задачам">
          <button
            type="button"
            className="puzzle-nav-btn"
            onClick={handlePrevPuzzle}
            disabled={currentIndex === 0}
            aria-label="Предыдущая задача"
          >
            ←
          </button>
          <span className="puzzle-nav-index">
            {navCounter ?? (
              <>
                {currentIndex + 1} <span>/</span> {puzzles.length}
              </>
            )}
          </span>
          <button
            type="button"
            className="puzzle-nav-btn"
            onClick={handleNextPuzzle}
            disabled={currentIndex >= puzzles.length - 1}
            aria-label="Следующая задача"
          >
            →
          </button>
        </div>

        <div className={`puzzle-turn-indicator puzzle-turn-indicator--${sideToMove}`} role="status" aria-live="polite">
          <span className="puzzle-turn-indicator-side" aria-hidden="true" />
          <span className="puzzle-turn-indicator-main">
            Ход {sideToMove === "b" ? "чёрных" : "белых"}
          </span>
          <span className="puzzle-turn-indicator-help">
            Найдите лучший ход за {sideToMove === "b" ? "чёрных" : "белых"}
          </span>
        </div>

        <div className="puzzle-stats-strip">
          <div className="puzzle-stat">
            <span>Осталось ходов</span>
            <strong className="puzzle-moves-left-count">{movesLeft}</strong>
          </div>
          {currentPuzzle && (
            <div className="puzzle-stat">
              <span>Рейтинг задачи</span>
              <strong>{currentPuzzle.rating}</strong>
            </div>
          )}
          <div className="puzzle-stat">
            <span>Текущая серия</span>
            <strong className={streak > 0 ? "puzzle-streak-value--hot" : ""}>
              🔥 {streak}
            </strong>
          </div>
        </div>

        {showModeSwitcher && (
          <section className="puzzle-mode-card" aria-label="Режим задач">
            <div className="puzzle-mode-card-heading">
              <span>Режим</span>
              <strong>{adaptiveMode ? "Персональный подбор" : "Общий набор"}</strong>
            </div>
            <p>Подбор по вашему уровню и результатам по темам.</p>
            {adaptiveMode &&
              (adaptiveMeta?.playerLevel ||
                currentPuzzle?.adaptive_difficulty != null) && (
                <div className="puzzle-mode-meta">
                  {adaptiveMeta?.playerLevel && (
                    <span className="puzzle-mode-level">
                      {adaptiveMeta.playerLevel.provisional
                        ? "Предварительный уровень"
                        : "Ваш уровень"}
                      : {adaptiveMeta.playerLevel.title}
                    </span>
                  )}
                  {currentPuzzle?.adaptive_difficulty != null && (
                    <span className="puzzle-mode-difficulty">
                      Сложность {currentPuzzle.adaptive_difficulty} из 3
                    </span>
                  )}
                </div>
              )}
            <button
              type="button"
              onClick={() => navigate(adaptiveMode ? "/puzzles?mode=all" : "/puzzles")}
            >
              {adaptiveMode ? "Перейти к общему набору" : "Включить персональный подбор"}
            </button>
          </section>
        )}

        {!adaptiveMode && requestedTopic && (
          <div className="learning-topic-filter">
            Практика по теме
            <strong>
              {requestedTopic.icon} {requestedTopic.title}
            </strong>
            <button type="button" onClick={() => navigate("/puzzles?mode=all")}>
              Все задачи
            </button>
          </div>
        )}

        {!adaptiveMode && ratingMin != null && (
          <div className="learning-topic-filter">
            Подбор по рейтингу
            <strong>От {ratingMin}</strong>
            <button type="button" onClick={() => navigate("/puzzles?mode=all")}>
              Все задачи
            </button>
          </div>
        )}

        {relatedCourseTopic && (
          <button
            type="button"
            className="learning-crosslink learning-crosslink--compact"
            onClick={() =>
              navigate(
                `/training?module=${encodeURIComponent(relatedCourseTopic.slug)}`,
              )
            }
          >
            Пройти урок по теме
          </button>
        )}

      </div>

      <div className="puzzle-board-section">
        <div className={`puzzle-board-wrapper ${puzzleSolved ? "puzzle-board-wrapper--solved" : ""}`} data-logo-anchor>
          <div
            className="puzzle-board-surface"
            onMouseDown={handleBoardMouseDown}
          >
            <ReactChessboard
              id={boardId}
              position={fen}
              onPieceDrop={handleBoardPieceDrop}
              onPieceDragBegin={handlePieceDragBegin}
              onPieceDragEnd={handlePieceDragEnd}
              onPromotionCheck={() => false}
              onSquareClick={onSquareClick}
              onSquareRightClick={toggleCircle}
              boardWidth={boardWidth}
              animationDuration={200}
              boardOrientation={boardOrientation}
              showPromotionDialog={false}
              showBoardNotation={true}
              customNotationStyle={{
                fontSize: "12px",
                fontFamily: "var(--font-ui)",
                fontWeight: "500",
                color: "#4a3220",
              }}
              areArrowsAllowed={true}
              customArrows={boardArrows}
              customArrowColor="rgba(0, 150, 50, 0.85)"
              customPieces={customPieces}
              customBoardStyle={{
                borderRadius: "15px",
                backgroundImage:
                  "linear-gradient(0deg, rgba(74, 178, 45, 0.43) 0%, rgba(74, 178, 45, 0.43) 100%), url(/textures/green-marble.png)",
                backgroundPosition: "-0.111px 0px",
                backgroundSize: "100.027% 100%",
                backgroundRepeat: "no-repeat",
                backgroundColor: "lightgray",
              }}
              customDarkSquareStyle={{
                boxShadow:
                  "inset 1px 0 0 rgba(226, 213, 124, 0.5), inset 0 1px 0 rgba(226, 213, 124, 0.5)",
                backgroundColor: "rgba(223, 239, 252, 0.20)",
              }}
              customLightSquareStyle={{
                boxShadow:
                  "inset 1px 0 0 rgba(226, 213, 124, 0.5), inset 0 1px 0 rgba(226, 213, 124, 0.5)",
                backgroundImage: "url(/textures/white-marble.png)",
                backgroundPosition: "50%",
                backgroundSize: "cover",
                backgroundRepeat: "no-repeat",
                backgroundColor: "rgba(255, 255, 255, 0.75)",
              }}
              customSquareStyles={customSquareStyles}
            />
            <BoardAnnotationCircles
              squares={circles}
              boardWidth={boardWidth}
              flipped={boardOrientation === "black"}
            />
            {dragGhost}
            {moveError && (
              <div className="puzzle-move-error" role="alert">
                <span className="puzzle-move-error-icon" aria-hidden="true">
                  !
                </span>
                <span>{moveError}</span>
              </div>
            )}
          </div>
          {pendingPromotion && (
            <PromotionDialog
              color={pendingPromotion.color}
              onSelect={handlePromotionChoice}
              onCancel={() => setPendingPromotion(null)}
            />
          )}
          {puzzleSolved && (
            <div className="puzzle-solved-overlay">
              <div className="puzzle-solved-checkmark">✓</div>
              <div className="puzzle-solved-copy">
                <div className="puzzle-solved-text">Задача решена!</div>
                {streak > 0 && (
                  <div className="puzzle-solved-streak">
                    🔥 Серия: {streak}
                  </div>
                )}
                {isLastPuzzle ? (
                  <>
                    <div className="puzzle-solved-hint">
                      Вы прошли последнюю задачу набора.
                    </div>
                    <div className="puzzle-solved-actions">
                      {nextTopic && (
                        <button
                          type="button"
                          className="learning-crosslink puzzle-complete-primary"
                          onClick={handleNextTopic}
                        >
                          Следующая тема: {nextTopic.icon} {nextTopic.title}
                        </button>
                      )}
                      <button
                        type="button"
                        className="learning-crosslink puzzle-complete-secondary"
                        onClick={handleGoToLessons}
                      >
                        К урокам
                      </button>
                    </div>
                  </>
                ) : (
                  <div className="puzzle-solved-hint">
                    Следующая задача откроется автоматически…
                  </div>
                )}
              </div>
            </div>
          )}
        </div>

        <div className="puzzle-controls">
          <button
            className="puzzle-ctrl-btn puzzle-ctrl-btn--restart"
            onClick={handleRestartPuzzle}
          >
            Сброс
          </button>
          <button
            className="puzzle-ctrl-btn puzzle-ctrl-btn--solution"
            onClick={handleShowSolution}
            disabled={showSolution}
          >
            Посмотреть решение
          </button>
          <button
            className="puzzle-ctrl-btn puzzle-ctrl-btn--hint"
            onClick={handleShowHint}
          >
            Подсказка
          </button>
        </div>
      </div>

      {chatCollapsed ? (
        <div
          className="puzzle-chat-section puzzle-chat-section--collapsed"
          ref={chatPanelRef}
        >
          <ChatCollapsedStrip onExpand={() => setChatCollapsed(false)} />
        </div>
      ) : (
        <div className="puzzle-chat-section" ref={chatPanelRef}>
          <div className="chat-header">
            <div className="chat-avatar">
              <span className="chat-avatar-glyph" aria-hidden="true">♘</span>
            </div>
            <div className="chat-title-block">
              <h2 className="chat-panel-title">Шахматный гуру</h2>
            </div>
            <button
              type="button"
              className="chat-collapse-btn"
              onClick={() => setChatCollapsed(true)}
              title="Свернуть чат"
              aria-label="Свернуть чат"
              aria-expanded={true}
            >
              <ChatCollapseIcon />
            </button>
          </div>

          <div
            className="chat-messages"
            ref={chatMessagesRef}
            role="log"
            aria-live="polite"
            aria-relevant="additions"
          >
            {chatMessages.map((msg, i) => (
              <div
                className={`chat-msg ${msg.role === "user" ? "user" : ""}`}
                key={i}
              >
                <div className={`msg-avatar ${msg.role === "ai" ? "msg-avatar--ai" : ""}`}>
                  {msg.role === "user" ? "♟" : "♞"}
                </div>
                <div className="msg-content">
                  <div
                    className="msg-body"
                    dangerouslySetInnerHTML={{ __html: formatMarkdown(msg.text) }}
                  />
                  {msg.fen && (
                    <MiniBoard
                      fen={msg.fen}
                      width={220}
                      lastMove={msg.lastMove}
                      arrows={msg.arrows || null}
                      // Мини-доска в чате повторяет ориентацию большой доски:
                      // иначе та же стрелка подсказки смотрит в другую сторону.
                      orientation={boardOrientation}
                    />
                  )}
                </div>
              </div>
            ))}
            {chatLoading && (
              <div className="chat-msg">
                <div className="msg-avatar msg-avatar--ai">♞</div>
                <div className="msg-body">Думаю...</div>
              </div>
            )}
          </div>

          <div className="chat-input-area">
            <input
              type="text"
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && handleChatSend()}
              placeholder="Введите ваше сообщение..."
            />
            <button onClick={handleChatSend} disabled={chatLoading}>
              ➤
            </button>
          </div>
        </div>
      )}
      <PuzzleRegisterGate open={showRegGate} onRegister={onRegister} />
      </div>
      {previewLocked && puzzles.length > 0 && (
        <PuzzlePreviewGate
          onOpenOnboarding={onOpenOnboarding}
          onLater={handlePreviewLater}
        />
      )}
      <SiteFooter />
    </div>
  );
}
