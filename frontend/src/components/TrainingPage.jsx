import { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import { Chessboard as ReactChessboard } from "react-chessboard";
import { Chess } from "chess.js";
import { useNavigate, useSearchParams } from "react-router-dom";
import {
  checkTrainingTask,
  fetchRatingBandProgress,
  fetchTrainingDue,
  fetchTrainingLesson,
  fetchTrainingModule,
  fetchTrainingModules,
  fetchTrainingProgress,
  fetchTrainingTask,
} from "../api.js";
import SiteFooter from "./SiteFooter.jsx";
import RatingBandProgress from "./RatingBandProgress.jsx";
import useBoardAnnotations from "../useBoardAnnotations.js";
import BoardAnnotationCircles from "./BoardAnnotationCircles.jsx";
import BoardStars from "./BoardStars.jsx";
import { getCheckState, getKingCheckStyle } from "../chessStatus.js";
import { playMoveSound } from "../moveSound.js";
import "./LearningCrossLinks.css";
import "./StarCourse.css";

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
    () => <img src={src} alt="" draggable={false} style={{ width: "100%", height: "100%" }} />,
  ]),
);

// Пауза перед автопереключением на следующее задание после верного
// ответа (мс): достаточно, чтобы прочитать разбор, но не скучно ждать.
const AUTO_ADVANCE_DELAY_MS = 2500;

const ROUTE_TITLES = {
  N: "Маршрут коня", R: "Маршрут ладьи", B: "Маршрут слона",
  Q: "Маршрут ферзя", K: "Маршрут короля", P: "Маршрут пешки",
};

const MODULE_ICONS = {
  pawn: "♙",
  knight: "♘",
  bishop: "♗",
  rook: "♖",
  queen: "♕",
  king: "♔",
  "special-rules": "⚙",
  "check-mate-stalemate": "♚",
  pieces: "♟",
  "king-safety": "♚",
  "endgames": "♔",
  "tactics": "♞",
  "opening-principles": "♜",
  openings: "♘",
};

const TASK_TYPE_LABELS = {
  select_squares: "Выбор клеток",
  make_move: "Ход на доске",
  choose_option: "Выбор ответа",

};

function getApiError(error, fallback) {
  return error?.response?.data?.detail || error?.message || fallback;
}

function formatTaskCount(count) {
  const mod10 = count % 10;
  const mod100 = count % 100;
  if (mod100 >= 11 && mod100 <= 14) return `${count} заданий`;
  if (mod10 === 1) return `${count} задание`;
  if (mod10 >= 2 && mod10 <= 4) return `${count} задания`;
  return `${count} заданий`;
}

/*
 * Тонкий прогресс-бар. Повторяет визуал .progress-meter из ProgressWidget,
 * чтобы процент прохождения выглядел одинаково в профиле и в обучении.
 */
function ProgressBar({ value, label }) {
  const safe = Math.min(100, Math.max(0, Number(value) || 0));

  return (
    <div
      className="training-progress-bar"
      role="progressbar"
      aria-valuenow={Math.round(safe)}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-label={label}
      title={label}
    >
      <span style={{ width: `${safe}%` }} />
    </div>
  );
}

// Как ходит фигура - подсказка для заданий «отметьте все ходы», когда
// в данных курса не задан собственный текст подсказки.
const PIECE_HINTS = {
  P: "Пешка ходит вперёд на одну клетку (из начальной позиции - сразу на две), а бьёт по диагонали вперёд.",
  N: "Конь ходит буквой «Г»: две клетки в одном направлении и одна в перпендикулярном, и перепрыгивает фигуры.",
  B: "Слон ходит по диагоналям на любое число клеток, не перепрыгивая фигуры.",
  R: "Ладья ходит по вертикалям и горизонталям на любое число клеток.",
  Q: "Ферзь ходит как ладья и слон вместе: по вертикали, горизонтали и диагонали.",
  K: "Король ходит на одну клетку в любом направлении.",
};

function getTaskHint(task) {
  if (!task) return "";

  const explicitHint = task.payload?.hint;
  if (typeof explicitHint === "string" && explicitHint.trim()) {
    return explicitHint.trim();
  }

  if (task.task_type === "select_squares") {
    const piece = task.payload?.piece;
    const pieceRule = piece ? PIECE_HINTS[piece] : "";
    const source = task.source_square ? ` с клетки ${task.source_square}` : "";
    if (pieceRule) {
      return `${pieceRule} Перечислите клетки${source}, на которые фигура может пойти или взять.`;
    }
    return `Начните${source}: вспомните форму хода фигуры и учитывайте препятствия и занятые клетки.`;
  }

  if (task.task_type === "make_move") {
    const source = task.source_square
      ? ` Обратите внимание на фигуру на ${task.source_square}.`
      : "";
    return `Сначала проверьте самые естественные легальные ходы: шахи, взятия и прямые угрозы.${source}`;
  }

  if (task.task_type === "collect_stars") {
    return "Цели стоят на месте. Чтобы получить три звезды, выбирайте путь, на котором каждый ход берёт цель.";
  }

  if (task.task_type === "choose_option") {
    return "Сверьтесь с теорией слева и исключите варианты, которые нарушают разобранное в уроке правило.";
  }

  return "Вернитесь к теории урока и разбейте задачу на один простой шаг.";
}

/*
 * Клетки звёзд из payload.apples. Звёзды - неподвижные пешки соперника:
 * сквозь них фигура не проходит, но их можно взять, поэтому на доске
 * задания они стоят реальными фигурами.
 */
function getStarSquares(task) {
  const apples = task?.payload?.apples;
  if (!Array.isArray(apples)) return [];
  const squares = apples.filter(
    (square) => typeof square === "string" && square,
  );
  if (squares.length === 0) return squares;

  // Клетку, уже занятую фигурой из FEN урока, звездой не считаем:
  // иначе пешка перекрыла бы фигуру и позиция стала бы другой.
  let game;
  try {
    game = new Chess(task.fen);
  } catch {
    return squares;
  }
  return squares.filter((square) => !game.get(square));
}

// FEN локальной доски задания: позиция урока плюс пешки соперника на
// клетках звёзд. Клетка, которую движок не принял, просто пропускается
// (put вернёт false) - задание должно остаться решаемым.
function withStarPawns(fen, squares) {
  let game;
  try {
    game = new Chess(fen);
  } catch {
    return fen;
  }
  const starColor = game.turn() === "w" ? "b" : "w";
  for (const square of squares) {
    game.put({ type: "p", color: starColor }, square);
  }
  return game.fen();
}

// Стартовый FEN задания collect_stars: позиция урока плюс звёзды-пешки.
// У остальных заданий звёзд нет.
function initialStarFen(task) {
  if (task?.task_type !== "collect_stars") return null;
  return withStarPawns(task.fen, getStarSquares(task));
}

// FEN для отображения: пешки-звёзды (цвета соперника) с доски
// убираются, потому что на их клетках рисуется пометка BoardStars - как
// кружочки, без фигуры. Собранные звёзды к этому моменту уже исчезли
// вместе со взятием, а своя пешка игрока на клетке звезды остаётся.
function withoutStarPawns(fen, squares) {
  let game;
  try {
    game = new Chess(fen);
  } catch {
    return fen;
  }
  const starColor = game.turn() === "w" ? "b" : "w";
  let removed = false;
  for (const square of squares) {
    const piece = game.get(square);
    if (piece && piece.type === "p" && piece.color === starColor) {
      game.remove(square);
      removed = true;
    }
  }
  return removed ? game.fen() : fen;
}

/*
 * Очередь хода в collect_stars: соперник не отвечает, поэтому после
 * хода игрока очередь возвращается ему. chess.js после хода отдаёт ход
 * другой стороне - переключаем обратно и гасим поле взятия на проходе:
 * оно относилось к уже сделанному ходу.
 */
function keepTurnForPlayer(fen, color) {
  const tokens = fen.split(" ");
  if (tokens.length < 6 || !color) return fen;
  tokens[1] = color;
  tokens[3] = "-";
  return tokens.join(" ");
}

export default function TrainingPage({ user, onRegister }) {
  // Свой id доски - иначе доски делят один dnd-менеджер и мини-доски
  // рисуют у курсора чужую перетаскиваемую фигуру (см. Chessboard.jsx).
  const boardId = useId();
  const dueModalTitleId = useId();

  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const requestedModuleSlug = searchParams.get("module");
  // Deep link на конкретное задание: /training?task=42. Задание несёт
  // только lesson_id, поэтому урок и модуль подтягиваются по нему.
  const requestedTaskId = searchParams.get("task");
  const showBasicCourse = searchParams.get("basics") === "1";

  const [modules, setModules] = useState([]);
  const [dueItems, setDueItems] = useState([]);
  // Цель открытого окна повторений: модуль или конкретный урок.
  // null - окно закрыто.
  const [dueModalTarget, setDueModalTarget] = useState(null);
  // Прогресс курса: modules.items[] несёт счётчики заданий по каждому
  // модулю и его урокам. Грузится отдельно от списка модулей, потому что
  // требует JWT и считается по training_attempts.
  const [progress, setProgress] = useState(null);
  const [selectedModule, setSelectedModule] = useState(null);
  const [lessons, setLessons] = useState([]);
  const [lesson, setLesson] = useState(null);
  const [tasks, setTasks] = useState([]);
  const [taskIndex, setTaskIndex] = useState(0);
  // Выбранная развилка урока дебютов. null - общая линия (задания без
  // payload.branch). Ветка выбирается после её прохождения и дальше
  // фильтрует задания: common + tasks своего branch.
  const [branchId, setBranchId] = useState(null);
  // ID заданий текущего урока, решённые верно. Серверные данные из
  // lessonProgressById.solved_task_ids плюс то, что решено в этой сессии -
  // так дотсы не теряют состояние при переходах внутри урока.
  const [solvedTaskIds, setSolvedTaskIds] = useState(() => new Set());
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [checking, setChecking] = useState(false);
  const [selectedSquares, setSelectedSquares] = useState([]);
  const [selectedOption, setSelectedOption] = useState(null);
  const [moveSource, setMoveSource] = useState(null);
  const [legalMovesForSelected, setLegalMovesForSelected] = useState([]);
  const [taskResult, setTaskResult] = useState(null);
  const [boardFen, setBoardFen] = useState(null);
  const [boardWidth, setBoardWidth] = useState(500);
  const [hintsUsed, setHintsUsed] = useState(0);
  const [hintVisible, setHintVisible] = useState(false);
  // Задание collect_stars: логическая доска со звёздами-пешками и уже
  // сделанные ходы в UCI. Ответ уходит на сервер одним запросом.
  const [starBoardFen, setStarBoardFen] = useState(null);
  const [starMoves, setStarMoves] = useState([]);
  // Подсказка после хода мимо звезды (см. STAR_MISS_HINT).
  const [starMoveHint, setStarMoveHint] = useState(null);
  // Зеркало starBoardFen для двух быстрых ходов подряд: состояние
  // обновится только к следующему рендеру, а второй ход обязан
  // считаться от уже изменённой позиции.
  const starFenRef = useRef(null);
  const taskStartedAtRef = useRef(Date.now());
  const openingModuleRef = useRef(null);
  // Какое задание уже открыто по deep link: защищает от повторного запуска
  // эффекта (StrictMode, обновление user/модулей) и зацикливания navigate.
  const openingTaskRef = useRef(null);
  // Слаг модуля, который реально открыт сейчас. Нужен против гонки в
  // backToModules: navigate("/training") + setSelectedModule(null) могут
  // отрендериться раньше, чем обновится searchParams, и эффект автооткрытия
  // видит stale-slug при пустом selectedModule - и тут же открывает модуль
  // заново (первый клик «съедается», срабатывает только второй).
  // С этим ref stale-рендер пропускается: слаг равен отображаемому.
  const displayedSlugRef = useRef(null);
  const dueModalCloseRef = useRef(null);

  // Память скролла: три ветки рендера (grid/lessons/lesson) - три разных
  // DOM-узла, при переходе контейнер перемонтируется и scrollTop слетает
  // в 0. Запоминаем позицию перед уходом, восстанавливаем при монтировании.
  const pageRef = useRef(null);
  const branchScrollRef = useRef({ grid: 0, lessons: 0, lesson: 0 });

  const saveBranchScroll = (branch) => {
    const el = pageRef.current;
    if (el) branchScrollRef.current[branch] = el.scrollTop;
  };

  // Развилки урока: общая линия + задания выбранной ветки. У обычных
  // уроков variations пуст, branchId всегда null и visibleTasks === tasks.
  const lessonVariations = useMemo(
    () => (Array.isArray(lesson?.variations) ? lesson.variations : []),
    [lesson],
  );
  const commonTasks = useMemo(
    () => tasks.filter((task) => !task.payload?.branch),
    [tasks],
  );
  const visibleTasks = useMemo(() => {
    if (!branchId) return commonTasks;
    return [
      ...commonTasks,
      ...tasks.filter((task) => task.payload?.branch === branchId),
    ];
  }, [tasks, commonTasks, branchId]);
  const selectedVariation =
    lessonVariations.find((item) => item.id === branchId) || null;
  const commonLineDone =
    commonTasks.length > 0 &&
    commonTasks.every((task) => solvedTaskIds.has(task.id));

  const currentTask = visibleTasks[taskIndex] || null;
  // Доска collect_stars: в starBoardFen лежат пешки-звёзды (по ним
  // считаются законы ходов), а на доску отдаётся тот же FEN без них -
  // звезду рисует слой пометок, а не фигура.
  const starBoard = useMemo(() => {
    if (currentTask?.task_type !== "collect_stars") {
      return { fen: null, logicFen: null, squares: [] };
    }
    const apples = getStarSquares(currentTask);
    // Запасной путь на первый рендер: starBoardFen выставляется эффектом
    // при открытии задания, но доска не должна мигнуть позицией без звёзд.
    const sourceFen = starBoardFen || withStarPawns(currentTask.fen, apples);
    let game;
    try {
      game = new Chess(sourceFen);
    } catch {
      return {
        fen: currentTask.fen,
        logicFen: currentTask.fen,
        squares: apples,
      };
    }
    // Звезда - пешка соперника. Своя пешка игрока, вставшая на
    // клетку собранной звезды, звездой не считается.
    const starColor = game.turn() === "w" ? "b" : "w";
    const squares = apples.filter((square) => {
      const piece = game.get(square);
      return Boolean(
        piece && piece.type === "p" && piece.color === starColor,
      );
    });
    return {
      fen: withoutStarPawns(game.fen(), squares),
      logicFen: game.fen(),
      squares,
    };
  }, [currentTask, starBoardFen]);
  const isStarTask = currentTask?.task_type === "collect_stars";
  const starTotal = isStarTask ? getStarSquares(currentTask).length : 0;
  const collected = starTotal - starBoard.squares.length;
  const allCollected = isStarTask && collected === starTotal;
  const bestStars = Math.max(progress?.stars?.by_task?.[currentTask?.id] ?? 0, taskResult?.details?.stars ?? 0);
  const projectedStars = allCollected && starMoves.length === starTotal ? 3
    : collected * 2 >= starTotal ? 2 : Number(collected > 0);
  const boardPosition =
    starBoard.fen || boardFen || currentTask?.fen || null;
  // Позиция для расчёта законных ходов: у collect_stars со звёздами-пешками.
  const logicFen = starBoard.logicFen || boardFen || currentTask?.fen || null;
  const { circles, toggleCircle, handleBoardMouseDown } = useBoardAnnotations({
    fen: boardPosition,
  });
  const checkState = useMemo(
    () => getCheckState(logicFen),
    [logicFen],
  );
  // Следим за конкретным пользователем, а не за объектом целиком:
  // обновление профиля (идентичный id) не должно перезагружать курс.
  const userId = user?.id ?? null;

  // Быстрый доступ к прогрессу: по слагу модуля и по id урока.
  const moduleProgressBySlug = useMemo(() => {
    const map = new Map();
    for (const item of progress?.modules?.items || []) {
      map.set(item.slug, item);
    }
    return map;
  }, [progress]);

  const [finalInvite, setFinalInvite] = useState(null);
  const moduleComplete = moduleProgressBySlug.get(selectedModule?.slug)?.completed;
  useEffect(() => {
    let cancelled = false;
    setFinalInvite(null);
    if (!userId || !moduleComplete) return;
    fetchRatingBandProgress().then(({ final_access: access }) => {
      if (!cancelled && access?.unlocked && access.modules.some(m => m.slug === selectedModule.slug)) {
        setFinalInvite(access.elo);
      }
    }).catch(() => {}); // Доступ к урокам не зависит от загрузки турнира.
    return () => { cancelled = true; };
  }, [userId, selectedModule?.slug, moduleComplete]);

  const finalButton = finalInvite && (
    <button type="button" className="training-next-btn" onClick={() => navigate("/play?mode=tournament")}>
      Финал открыт · Бот {finalInvite} Elo →
    </button>
  );

  // Просроченные повторения, разложенные по модулям: на карточке модуля
  // показываем красный «!» только там, где действительно есть что повторять.
  const dueByModuleSlug = useMemo(() => {
    const map = new Map();
    for (const item of dueItems) {
      const slug = item?.module?.slug;
      if (!slug) continue;
      const list = map.get(slug);
      if (list) list.push(item);
      else map.set(slug, [item]);
    }
    return map;
  }, [dueItems]);

  // То же самое по урокам: внутри модуля «!» стоит над теми уроками,
  // в которых остались задания к повторению.
  const dueByLessonId = useMemo(() => {
    const map = new Map();
    for (const item of dueItems) {
      const lessonId = item?.lesson?.id;
      if (lessonId == null) continue;
      const key = String(lessonId);
      const list = map.get(key);
      if (list) list.push(item);
      else map.set(key, [item]);
    }
    return map;
  }, [dueItems]);

  const dueModalItems = useMemo(() => {
    if (!dueModalTarget) return [];
    if (dueModalTarget.kind === "module") {
      return dueByModuleSlug.get(dueModalTarget.slug) || [];
    }
    return dueByLessonId.get(String(dueModalTarget.lessonId)) || [];
  }, [dueModalTarget, dueByModuleSlug, dueByLessonId]);

  const dueModalModule = dueModalTarget
    ? modules.find(
        (module) =>
          dueModalTarget.kind === "module" &&
          module.slug === dueModalTarget.slug,
      ) ||
      dueModalItems[0]?.module ||
      (dueModalTarget.kind === "lesson" ? selectedModule : null)
    : null;

  const dueModalLesson =
    dueModalTarget?.kind === "lesson"
      ? lessons.find(
          (item) => String(item.id) === String(dueModalTarget.lessonId),
        ) ||
        dueModalItems[0]?.lesson ||
        null
      : null;

  // Конь-маршрутчик на тропинке модулей: сидит над первым непройденным
  // доступным модулем. При нулевом прогрессе, в том числе до заполнения
  // анкеты, конь остаётся у начала пути; если незавершённых доступных модулей
  // нет после прогресса, он отдыхает у последнего.
  const currentModuleIndex = useMemo(() => {
    if (modules.length === 0) return -1;
    const index = modules.findIndex((module) => {
      if (!module.enabled || module.locked) return false;
      const moduleProgress = moduleProgressBySlug.get(module.slug);
      if (!moduleProgress || !moduleProgress.tasks_total) return true;
      return moduleProgress.tasks_solved < moduleProgress.tasks_total;
    });
    if (index !== -1) return index;

    const hasSolvedCourseTasks = modules.some((module) =>
      Number(moduleProgressBySlug.get(module.slug)?.tasks_solved || 0) > 0,
    );
    return hasSolvedCourseTasks ? modules.length - 1 : 0;
  }, [modules, moduleProgressBySlug]);

  const modulesPathRef = useRef(null);
  const moduleNodeRefs = useRef(new Map());
  const [knightPos, setKnightPos] = useState(null);
  const [knightHops, setKnightHops] = useState(0);
  const [knightInstant, setKnightInstant] = useState(false);
  const prevKnightIndexRef = useRef(null);
  // Над каким модулем конь остался, когда ушли с сетки (открыли урок).
  // Нужно, чтобы по возвращении проиграть пропущенный прыжок.
  const gridLeaveIndexRef = useRef(null);
  const currentModuleIndexRef = useRef(currentModuleIndex);

  useEffect(() => {
    currentModuleIndexRef.current = currentModuleIndex;
  });

  const measureKnightNode = useCallback(
    (index) => {
      const module = modules[index];
      const node = module ? moduleNodeRefs.current.get(module.id) : null;
      if (!node) return null;
      const size = 88;
      return {
        top: node.offsetTop - size - 10,
        left: node.offsetLeft + node.offsetWidth / 2 - size / 2,
      };
    },
    [modules],
  );

  const placeKnight = useCallback(() => {
    setKnightPos(measureKnightNode(currentModuleIndex));
  }, [measureKnightNode, currentModuleIndex]);

  useEffect(() => {
    if (
      prevKnightIndexRef.current !== null &&
      prevKnightIndexRef.current !== currentModuleIndex
    ) {
      // Индекс сменился - конь прыгает (перезапуск анимации через key).
      setKnightHops((hops) => hops + 1);
    }
    prevKnightIndexRef.current = currentModuleIndex;
    placeKnight();
    // Шрифты могут чуть сдвинуть раскладку после замера - перемерить.
    const timer = setTimeout(placeKnight, 500);
    return () => clearTimeout(timer);
  }, [currentModuleIndex, placeKnight]);

  useEffect(() => {
    window.addEventListener("resize", placeKnight);
    return () => window.removeEventListener("resize", placeKnight);
  }, [placeKnight]);

  const lessonProgressById = useMemo(() => {
    const map = new Map();
    for (const item of progress?.modules?.items || []) {
      for (const lessonItem of item.lessons || []) {
        map.set(lessonItem.id, lessonItem);
      }
    }
    return map;
  }, [progress]);

  // Дуолинго-раскладка: уроки группируются в разделы (section_title),
  // внутри - узлы тропинки со сквозной нумерацией. Состояние узла:
  // done - все задания решены, current - первый нерешённый, todo - остальные.
  // Запирания нет: все узлы открыты, цвет лишь подсказывает порядок.
  const lessonSections = useMemo(() => {
    let foundCurrent = false;
    let globalIndex = 0;
    const sections = [];
    for (const item of lessons) {
      const title = item.section_title || null;
      let section = sections[sections.length - 1];
      if (!section || section.title !== title) {
        section = {
          key: `${title ?? "plain"}-${sections.length}`,
          title,
          lessons: [],
          done: 0,
        };
        sections.push(section);
      }
      const lessonProgress = lessonProgressById.get(item.id);
      const done =
        !!lessonProgress &&
        lessonProgress.tasks_total > 0 &&
        lessonProgress.tasks_solved >= lessonProgress.tasks_total;
      let state = "todo";
      if (done) {
        state = "done";
        section.done += 1;
      } else if (!foundCurrent) {
        state = "current";
        foundCurrent = true;
      }
      section.lessons.push({
        item,
        state,
        progress: lessonProgress,
        globalIndex: globalIndex++,
      });
    }
    return sections;
  }, [lessons, lessonProgressById]);

  useEffect(() => {
    let cancelled = false;

    async function loadModules() {
      try {
        setLoading(true);
        setError(null);
        const data = await fetchTrainingModules();
        if (!cancelled) setModules(data.modules || []);
      } catch (err) {
        if (!cancelled) {
          setError(getApiError(err, "Не удалось загрузить учебные модули."));
          setModules([]);
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    async function loadDue() {
      try {
        const data = await fetchTrainingDue(100);
        if (!cancelled) setDueItems(data.items || []);
      } catch {
        // Просроченные повторения - вспомогательная секция:
        // её сбой не должен ломать загрузку курса.
        if (!cancelled) setDueItems([]);
      }
    }

    async function loadProgress() {
      try {
        const data = await fetchTrainingProgress();
        if (!cancelled) setProgress(data || null);
      } catch {
        // Без прогресса курс всё равно читается - просто не показываем бары.
        if (!cancelled) setProgress(null);
      }
    }

    if (!userId) {
      // Гость: вместо списка показывается заглушка «после регистрации».
      // Сбрасываем состояние при выходе/переключении аккаунта, иначе после
      // входа останутся старые данные (пустой список или гостевой 401).
      setModules([]);
      setDueItems([]);
      setDueModalTarget(null);
      setProgress(null);
      setSelectedModule(null);
      setLessons([]);
      setLesson(null);
      setTasks([]);
      setTaskIndex(0);
      setBranchId(null);
      setError(null);
      setLoading(false);
      return;
    }

    loadModules();
    loadDue();
    loadProgress();

    // После каждого верного ответа страница сама шлёт это событие -
    // перечитываем прогресс и повторения, чтобы бары и значки обновились
    // без перезахода.
    const refreshProgress = () => {
      loadProgress();
      loadDue();
    };
    window.addEventListener("sfedu-progress-updated", refreshProgress);

    return () => {
      cancelled = true;
      window.removeEventListener("sfedu-progress-updated", refreshProgress);
    };
  }, [userId]);

  // Окно повторений: закрытие по Escape, блокировка прокрутки страницы
  // под оверлеем и фокус на кнопке закрытия.
  useEffect(() => {
    if (!dueModalTarget) return undefined;

    const handleKeyDown = (event) => {
      if (event.key === "Escape") setDueModalTarget(null);
    };
    document.addEventListener("keydown", handleKeyDown);

    const page = pageRef.current;
    const previousOverflow = page?.style.overflowY;
    if (page) page.style.overflowY = "hidden";
    dueModalCloseRef.current?.focus();

    return () => {
      document.removeEventListener("keydown", handleKeyDown);
      if (page) page.style.overflowY = previousOverflow || "";
    };
  }, [dueModalTarget]);

  // Повторение могло быть выполнено, пока окно открыто: если список
  // опустел, закрываем окно, чтобы не осталось пустой модалки.
  useEffect(() => {
    if (dueModalTarget && dueModalItems.length === 0) setDueModalTarget(null);
  }, [dueModalTarget, dueModalItems.length]);

  useEffect(() => {
    const updateSize = () => {
      const isMobile = window.matchMedia("(max-width: 760px)").matches;
      const isDesktop = window.matchMedia("(min-width: 1101px)").matches;
      const boardColumn = document.querySelector(".training-board-column");
      const availableWidth = Math.max(
        0,
        (boardColumn?.clientWidth || window.innerWidth - 24) - 30,
      );
      const branchBanner = boardColumn?.querySelector(".training-branch-banner");
      const boardColumnOverhead = branchBanner
        ? branchBanner.offsetHeight + 54
        : 42;
      const availableHeight = isDesktop && boardColumn?.clientHeight
        ? Math.max(320, boardColumn.clientHeight - boardColumnOverhead)
        : Math.max(320, window.innerHeight - 180);
      const maxBoardWidth = isMobile ? 540 : 690;
      setBoardWidth(
        Math.max(
          isMobile ? 240 : 320,
          Math.min(maxBoardWidth, availableWidth, availableHeight),
        ),
      );
    };

    updateSize();
    window.addEventListener("resize", updateSize);
    return () => window.removeEventListener("resize", updateSize);
  }, [branchId, selectedModule?.slug, lesson?.id]);

  useEffect(() => {
    if (!currentTask) return;
    setSelectedSquares([]);
    setSelectedOption(null);
    setMoveSource(null);
    setLegalMovesForSelected([]);
    setTaskResult(null);
    setBoardFen(currentTask.fen);
    setHintsUsed(0);
    setHintVisible(false);
    const starFen = initialStarFen(currentTask);
    setStarMoves([]);
    setStarBoardFen(starFen);
    starFenRef.current = starFen;
    setStarMoveHint(null);
    taskStartedAtRef.current = Date.now();
  }, [currentTask?.id]);

  // Автопереключение после верного ответа: даём время прочитать разбор
  // и переходим к следующему заданию. На последнем задании таймер не
  // ставим - показывается блок «Урок завершён». Ручной переход (кнопка
  // «Следующее задание», дотсы) меняет taskIndex → таймер отменяется,
  // а новый урок сбрасывает taskResult в эффекте выше.
  useEffect(() => {
    if (isStarTask || !taskResult?.correct) return undefined;
    if (taskIndex >= visibleTasks.length - 1) return undefined;

    const timer = setTimeout(() => {
      setTaskIndex((index) => index + 1);
    }, AUTO_ADVANCE_DELAY_MS);

    return () => clearTimeout(timer);
  }, [isStarTask, taskResult?.correct, taskIndex, visibleTasks.length]);

  // Сначала проверяем анкету, затем игровой рейтинг.
  const lockedModuleHint = useCallback(
    (module) => {
      if (user && user.onboarding_completed === false) {
        return "Модуль откроется после заполнения анкеты";
      }
      return user?.elo == null
        ? `Начните турнир. Для модуля нужен Elo ${module.required_elo}+`
        : `Откроется с Elo ${module.required_elo}+`;
    },
    [user?.elo, user?.onboarding_completed],
  );

  const openModule = useCallback(async (module) => {
    if (!module.enabled) return;
    if (module.locked) {
      if (user && user.onboarding_completed === false) {
        setError("Обучение откроется после заполнения анкеты.");
        return;
      }
      setError(
        user?.elo == null
          ? `Начните турнир. Для модуля нужен рейтинг Elo ${module.required_elo} и выше.`
          : `Модуль откроется при рейтинге Elo ${module.required_elo} и выше.`,
      );
      return;
    }

    // Единая воронка открытия (эффект по URL, openDueItem): фиксируем,
    // что показываем именно этот модуль, до асинхронной загрузки.
    displayedSlugRef.current = module.slug;
    // Уходим с сетки - запоминаем её скролл для возврата.
    saveBranchScroll("grid");

    try {
      setLoading(true);
      setError(null);
      const data = await fetchTrainingModule(module.slug);
      setSelectedModule(data.module);
      setLessons(data.lessons || []);
      setLesson(null);
      setTasks([]);
      setTaskIndex(0);
      setBranchId(null);
    } catch (err) {
      setError(getApiError(err, "Не удалось открыть учебный модуль."));
    } finally {
      setLoading(false);
    }
    // Текст ошибки зависит от наличия Elo и анкеты, поэтому подписка на них.
  }, [user?.elo, user?.onboarding_completed]);

  useEffect(() => {
    // При deep link на задание модуль открывает отдельный эффект ниже:
    // здесь он мог бы стартовать раньше и перетереть выбранное задание.
    if (requestedTaskId) return;
    if (!requestedModuleSlug || modules.length === 0) return;
    if (selectedModule?.slug === requestedModuleSlug) return;
    if (requestedModuleSlug === displayedSlugRef.current) return;
    if (openingModuleRef.current === requestedModuleSlug) return;

    const module = modules.find(
      (item) => item.slug === requestedModuleSlug && item.enabled,
    );
    if (!module) return;

    openingModuleRef.current = requestedModuleSlug;
    openModule(module).finally(() => {
      openingModuleRef.current = null;
    });
  }, [modules, openModule, requestedModuleSlug, requestedTaskId, selectedModule?.slug]);

  // Deep link на задание. Задание отдаёт lesson_id; урок - module_id;
  // модуль берём из уже загруженного списка, чтобы заодно проверить
  // enabled/locked и взять slug для URL.
  useEffect(() => {
    if (!requestedTaskId) {
      openingTaskRef.current = null;
      return;
    }
    if (modules.length === 0) return;
    if (openingTaskRef.current === requestedTaskId) return;
    openingTaskRef.current = requestedTaskId;

    (async () => {
      try {
        setLoading(true);
        setError(null);
        const taskData = await fetchTrainingTask(requestedTaskId);
        const task = taskData.task;
        if (!task?.lesson_id) {
          throw new Error("Задание не привязано к уроку.");
        }

        const lessonData = await fetchTrainingLesson(task.lesson_id);
        const module = modules.find(
          (item) => item.id === lessonData.lesson?.module_id,
        );
        if (!module || !module.enabled) {
          throw new Error("Модуль задания больше недоступен.");
        }
        if (module.locked) {
          setError(
            user?.elo == null
              ? `Начните турнир. Для модуля нужен рейтинг Elo ${module.required_elo} и выше.`
              : `Модуль откроется при рейтинге Elo ${module.required_elo} и выше.`,
          );
          return;
        }

        const moduleData = await fetchTrainingModule(module.slug);
        const lessonTasks = lessonData.tasks || [];
        /*
         * Уроки дебютов состоят из общей линии и веток. visibleTasks на
         * странице - это общая линия плюс задания выбранной ветки, поэтому
         * номер задания считаем по тому же списку, а ветку открываем сразу.
         */
        const branch = task.payload?.branch || null;
        const visibleList = branch
          ? [
              ...lessonTasks.filter((item) => !item.payload?.branch),
              ...lessonTasks.filter((item) => item.payload?.branch === branch),
            ]
          : lessonTasks.filter((item) => !item.payload?.branch);
        const index = visibleList.findIndex(
          (item) => String(item.id) === String(task.id),
        );

        // URL держим в согласии с состоянием: без module= эффект
        // синхронизации ниже сбросил бы только что открытый модуль.
        displayedSlugRef.current = module.slug;
        navigate(
          `/training?module=${encodeURIComponent(module.slug)}&task=${encodeURIComponent(task.id)}`,
          { replace: true },
        );
        saveBranchScroll("grid");
        branchScrollRef.current.lesson = 0;

        setSelectedModule(moduleData.module);
        setLessons(moduleData.lessons || []);
        setLesson(lessonData.lesson);
        setTasks(lessonTasks);
        setTaskIndex(index < 0 ? 0 : index);
        setBranchId(branch);
      } catch (err) {
        setError(getApiError(err, "Не удалось открыть задание по ссылке."));
      } finally {
        setLoading(false);
      }
    })();
  }, [modules, navigate, requestedTaskId, user?.elo]);

  // Стрелка браузера назад: URL вернулся на /training без ?module=,
  // а состояние ещё держит открытый модуль - сбрасываем как backToModules.
  // Заодно сбрасываем displayedSlugRef: раз слага нет в адресе, повторный
  // заход на тот же модуль (вперёд/карточка) должен открывать его заново.
  useEffect(() => {
    if (requestedModuleSlug) return;
    displayedSlugRef.current = null;
    if (!selectedModule) return;
    setSelectedModule(null);
    setLessons([]);
    setLesson(null);
    setTasks([]);
    setTaskIndex(0);
    setBranchId(null);
    setError(null);
  }, [requestedModuleSlug, selectedModule]);

  const openLesson = useCallback(async (lessonId, opts = {}) => {
    // Ссылка на конкретное задание (?task=) ведёт в старый урок: после
    // явного выбора другого урока её нужно убрать из адреса.
    if (requestedTaskId && selectedModule?.slug) {
      navigate(`/training?module=${encodeURIComponent(selectedModule.slug)}`, {
        replace: true,
      });
    }
    // По умолчанию уходим со списка уроков: запоминаем его скролл.
    // openDueItem идёт с сетки (контейнер ещё старый) - ему сохранять
    // "lessons" нельзя, иначе туда запишется чужая позиция.
    if (opts.save !== false) saveBranchScroll("lessons");
    // Новый урок всегда открывается сверху.
    branchScrollRef.current.lesson = 0;
    try {
      setLoading(true);
      setError(null);
      const data = await fetchTrainingLesson(lessonId);
      setLesson(data.lesson);
      setTasks(data.tasks || []);
      setTaskIndex(0);
      setBranchId(null);
    } catch (err) {
      setError(getApiError(err, "Не удалось открыть урок."));
    } finally {
      setLoading(false);
    }
  }, [navigate, requestedTaskId, selectedModule?.slug]);

  // Заполняем решённые задания урока из серверного прогресса.
  // Зависим только от id урока: перезагрузка прогресса после ответа не
  // должна сбрасывать локально добавленные решения.
  useEffect(() => {
    if (!lesson) {
      setSolvedTaskIds(new Set());
      return;
    }
    const lessonProgress = lessonProgressById.get(lesson.id);
    setSolvedTaskIds(new Set(lessonProgress?.solved_task_ids || []));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lesson?.id]);

  // Повторение сразу открывает нужное задание. Сохраняем слаг в URL:
  // иначе эффект синхронизации состояния с query-параметром сбрасывает модуль.
  const openDueItem = useCallback(
    async (item) => {
      const moduleSlug = item?.module?.slug;
      const lessonId = item?.lesson?.id;
      const taskId = item?.task?.id;

      if (!moduleSlug || lessonId == null || taskId == null) {
        setError("Не удалось открыть повторение: данные задания неполные.");
        return;
      }

      displayedSlugRef.current = moduleSlug;
      setDueModalTarget(null);
      navigate(`/training?module=${encodeURIComponent(moduleSlug)}`);
      saveBranchScroll("grid");
      branchScrollRef.current.lesson = 0;

      try {
        setLoading(true);
        setError(null);
        const [moduleData, lessonData] = await Promise.all([
          fetchTrainingModule(moduleSlug),
          fetchTrainingLesson(lessonId),
        ]);
        const module = moduleData.module;
        const lessonTasks = lessonData.tasks || [];
        const dueTaskIndex = lessonTasks.findIndex(
          (task) => String(task.id) === String(taskId),
        );

        if (!module?.enabled) {
          throw new Error("Модуль для этого повторения больше недоступен.");
        }
        if (dueTaskIndex < 0) {
          throw new Error("Задание для повторения больше недоступно в этом уроке.");
        }

        setSelectedModule(module);
        setLessons(moduleData.lessons || []);
        setLesson(lessonData.lesson);
        setTasks(lessonTasks);
        setTaskIndex(dueTaskIndex);
      } catch (err) {
        setError(getApiError(err, "Не удалось открыть задание для повторения."));
      } finally {
        setLoading(false);
      }
    },
    [navigate],
  );

  const backToModules = () => {
    // replace: это действие «назад», а не новый шаг - иначе в истории
    // останется дубль ?module=x, и стрелка браузера будет открывать
    // модуль заново вместо возврата к списку.
    navigate("/training", { replace: true });
    saveBranchScroll("lessons");
    setSelectedModule(null);
    setLessons([]);
    setLesson(null);
    setTasks([]);
    setTaskIndex(0);
    setBranchId(null);
    setError(null);
  };

  const backToLessons = () => {
    // Ссылка вида ?task=N ведёт в конкретное задание: после возврата к
    // списку уроков она неактуальна и мешала бы эффекту deep link.
    if (requestedTaskId && selectedModule?.slug) {
      navigate(`/training?module=${encodeURIComponent(selectedModule.slug)}`, {
        replace: true,
      });
    }
    saveBranchScroll("lesson");
    setLesson(null);
    setTasks([]);
    setTaskIndex(0);
    setBranchId(null);
    setError(null);
  };

  const currentLessonIndex = lessons.findIndex((item) => item.id === lesson?.id);
  const solvedLessonTaskCount = visibleTasks.filter((task) =>
    solvedTaskIds.has(task.id),
  ).length;
  const lessonTaskProgress = visibleTasks.length
    ? (solvedLessonTaskCount / visibleTasks.length) * 100
    : 0;
  const navigateLesson = (delta) => {
    const target = lessons[currentLessonIndex + delta];
    if (target) openLesson(target.id);
  };

  // Какая ветка смонтирована: сетка модулей, тропинка уроков или урок.
  // Зависимости loading/lessons/tasks - контент подтягивается асинхронно:
  // восстанавливаем позицию, когда всё уже на месте. Обновления прогресса
  // эти зависимости не трогают, поэтому скролл посреди урока не дёргается.
  const branch = !selectedModule ? "grid" : !lesson ? "lessons" : "lesson";

  useEffect(() => {
    if (loading) return;
    const el = pageRef.current;
    if (el) el.scrollTop = branchScrollRef.current[branch] || 0;
  }, [branch, loading, lessons.length, tasks.length]);

  // Возврат на сетку модулей: если конь «ушёл» с одного модуля, а вернулся
  // уже при другом текущем (модуль закрыли в уроке, сетка была размонтирована
  // и прыжок увидеть было негде) - проигрываем пропущенное: мгновенно
  // встаём на старый узел, затем планирование + прыг на новый.
  useEffect(() => {
    if (branch !== "grid") return;
    const from = gridLeaveIndexRef.current;
    const to = currentModuleIndexRef.current;
    if (from === null || from === to || from < 0 || to < 0) {
      setKnightInstant(false);
      placeKnight();
      return;
    }
    gridLeaveIndexRef.current = to;
    const startPos = measureKnightNode(from);
    if (!startPos) {
      setKnightInstant(false);
      placeKnight();
      return;
    }
    setKnightInstant(true);
    setKnightPos(startPos);
    const frame = requestAnimationFrame(() =>
      requestAnimationFrame(() => {
        setKnightInstant(false);
        const endPos = measureKnightNode(to);
        if (endPos) setKnightPos(endPos);
        setKnightHops((hops) => hops + 1);
      }),
    );
    return () => cancelAnimationFrame(frame);
    // measure/place намеренно вне зависимостей: повторный прогон только
    // при смене ветки/состава модулей, иначе задвоится с живым эффектом.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [branch, modules.length]);

  // Уход с сетки: запоминаем индекс для будущего replay (см. выше).
  // Читаем живой ref в cleanup - там всегда актуальное значение.
  useEffect(() => {
    if (branch !== "grid") return;
    return () => {
      gridLeaveIndexRef.current = currentModuleIndexRef.current;
    };
  }, [branch]);

  const submitAnswer = useCallback(
    async (answer, moveToApply = null) => {
      if (!currentTask || checking) return null;

      try {
        setChecking(true);
        setError(null);
        const responseTimeMs = Math.max(0, Date.now() - taskStartedAtRef.current);
        const result = await checkTrainingTask(
          currentTask.id,
          answer,
          hintsUsed,
          responseTimeMs,
        );
        setTaskResult(result);
        if (result.correct) {
          // Дотсы урока обновляются сразу; после ответа страница шлёт
          // sfedu-progress-updated, так что бары модулей перечитаются сами.
          setSolvedTaskIds((prev) => {
            const next = new Set(prev);
            next.add(currentTask.id);
            return next;
          });
        }
        window.dispatchEvent(new Event("sfedu-progress-updated"));

        if (result.correct && moveToApply && currentTask.task_type === "make_move") {
          try {
            const game = new Chess(currentTask.fen);
            const move = game.move({
              from: moveToApply.from,
              to: moveToApply.to,
              promotion: "q",
            });
            if (move) {
              playMoveSound();
              setBoardFen(game.fen());
            }
          } catch {
            // Визуальное применение хода не влияет на серверную проверку.
          }
        }

        return result;
      } catch (err) {
        setError(getApiError(err, "Не удалось проверить ответ."));
        return null;
      } finally {
        setChecking(false);
      }
    },
    [checking, currentTask, hintsUsed],
  );

  const handleCheckSquares = () => {
    submitAnswer({ selected_squares: selectedSquares });
  };

  const handleCheckOption = () => {
    if (!selectedOption) return;
    submitAnswer({ option: selectedOption });
  };

  const handleCheckStarMoves = () => {
    if (starMoves.length === 0) return;
    // На сервер уходят только UCI-ходы; SAN хранится лишь для показа.
    submitAnswer({ moves: starMoves.map((move) => move.uci) });
  };

  const playStarMove = useCallback(
    (from, to) => {
      if (currentTask?.task_type !== "collect_stars") return false;
      if (taskResult || checking || allCollected || starMoves.length >= 40) return false;

      const sourceFen = starFenRef.current || initialStarFen(currentTask);

      let game;
      try {
        game = new Chess(sourceFen);
      } catch {
        return false;
      }
      const playerColor = game.turn();
      const required = currentTask.payload?.piece?.toLowerCase();
      if (required && game.get(from)?.type !== required) {
        setStarMoveHint("Используйте фигуру из названия задания.");
        return false;
      }
      const targetPiece = game.get(to);
      // Засчитывается только взятие звезды - пешки соперника.
      const starAtTarget = Boolean(
        targetPiece &&
          targetPiece.type === "p" &&
          targetPiece.color !== playerColor,
      );

      let move;
      try {
        move = game.move({ from, to, promotion: "q" });
      } catch {
        return false;
      }
      if (!move) return false;

      playMoveSound();
      setStarMoveHint(starAtTarget ? null : "Ход без взятия. Теперь максимум за этот маршрут 2 из 3.");
      const nextFen = keepTurnForPlayer(game.fen(), playerColor);
      starFenRef.current = nextFen;
      setStarBoardFen(nextFen);
      setStarMoves((previous) => [
        ...previous,
        {
          uci: `${move.from}${move.to}${move.promotion || ""}`,
          san: move.san,
        },
      ]);
      return true;
    },
    [checking, currentTask, taskResult, allCollected, starMoves.length],
  );

  // Сброс задания: звёзды-пешки ставятся заново из FEN урока, список
  // сделанных ходов очищается.
  const resetStarTask = () => {
    taskStartedAtRef.current = Date.now();
    if (!currentTask) return;
    const fen = initialStarFen(currentTask);
    setStarMoves([]);
    setStarBoardFen(fen);
    starFenRef.current = fen;
    setStarMoveHint(null);
    setMoveSource(null);
    setLegalMovesForSelected([]);
    setTaskResult(null);
  };

  const handleShowTaskHint = () => {
    if (!currentTask || taskResult?.correct) return;
    if (!hintVisible) {
      setHintsUsed((count) => count + 1);
      setHintVisible(true);
    }
  };

  const openPuzzlesForCurrentTopic = () => {
    if (!selectedModule?.slug) return;
    navigate(`/puzzles?topic=${encodeURIComponent(selectedModule.slug)}`);
  };

  const submitMove = useCallback(
    (from, to) => {
      if (!currentTask || taskResult?.correct || checking) return;
      submitAnswer({ move: `${from}${to}` }, { from, to });
      setMoveSource(null);
      setLegalMovesForSelected([]);
    },
    [checking, currentTask, submitAnswer, taskResult?.correct],
  );

  const handlePieceDrop = useCallback(
    (sourceSquare, targetSquare) => {
      if (currentTask?.task_type === "collect_stars") {
        // Ход применяется локально сразу: позицию задания двигает
        // собственное состояние доски, а не ответ сервера.
        playStarMove(sourceSquare, targetSquare);
        setMoveSource(null);
        setLegalMovesForSelected([]);
        return false;
      }
      if (currentTask?.task_type !== "make_move") return false;
      submitMove(sourceSquare, targetSquare);
      // Возвращаем false: доску меняем только после подтверждения backend.
      return false;
    },
    [currentTask?.task_type, playStarMove, submitMove],
  );

  const handleSquareClick = useCallback(
    (square) => {
      if (!currentTask || taskResult?.correct || checking) return;
      if (currentTask.task_type === "collect_stars" && (taskResult || allCollected)) return;

      if (currentTask.task_type === "select_squares") {
        if (square === currentTask.source_square) return;
        setSelectedSquares((previous) =>
          previous.includes(square)
            ? previous.filter((item) => item !== square)
            : [...previous, square],
        );
        return;
      }

      if (
        currentTask.task_type === "make_move" ||
        currentTask.task_type === "collect_stars"
      ) {
        let game;
        try {
          game = new Chess(logicFen);
        } catch {
          return;
        }
        const piece = game.get(square);
        const required = currentTask.task_type === "collect_stars" && currentTask.payload?.piece?.toLowerCase();
        if (required && piece?.color === game.turn() && piece.type !== required) {
          setStarMoveHint("Используйте фигуру из названия задания.");
          return;
        }
        const isOwnPiece = Boolean(piece && piece.color === game.turn());

        if (!moveSource) {
          if (!isOwnPiece) return;
          setMoveSource(square);
          setLegalMovesForSelected(
            game.moves({ square, verbose: true }).map((move) => move.to),
          );
          return;
        }

        if (moveSource === square) {
          setMoveSource(null);
          setLegalMovesForSelected([]);
          return;
        }

        if (isOwnPiece) {
          setMoveSource(square);
          setLegalMovesForSelected(
            game.moves({ square, verbose: true }).map((move) => move.to),
          );
          return;
        }

        if (currentTask.task_type === "collect_stars") {
          playStarMove(moveSource, square);
          setMoveSource(null);
          setLegalMovesForSelected([]);
          return;
        }

        submitMove(moveSource, square);
      }
    },
    [
      checking,
      currentTask,
      logicFen,
      moveSource,
      playStarMove,
      allCollected,
      taskResult,
      submitMove,
      taskResult?.correct,
    ],
  );

  const customSquareStyles = useMemo(() => {
    const styles = {};

    if (currentTask?.source_square) {
      styles[currentTask.source_square] = {
        boxShadow: "inset 0 0 0 4px rgba(201, 169, 110, 0.95)",
      };
    }

    for (const square of selectedSquares) {
      styles[square] = {
        backgroundColor: "rgba(79, 147, 92, 0.55)",
        boxShadow: "inset 0 0 0 3px rgba(47, 92, 54, 0.85)",
      };
    }

    if (moveSource) {
      styles[moveSource] = {
        backgroundColor: "rgba(201, 169, 110, 0.55)",
        boxShadow: "inset 0 0 0 4px rgba(180, 135, 44, 0.95)",
      };
    }

    if (legalMovesForSelected.length > 0 && currentTask) {
      let game = null;
      try {
        // Позиция со звёздами-пешками: на занятую клетку рисуется
        // кольцо взятия, а не точка хода.
        game = new Chess(logicFen);
      } catch {
        game = null;
      }
      for (const square of legalMovesForSelected) {
        const targetPiece = game?.get(square);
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
        // Не затираем подсветку клетки-источника/выбранных клеток:
        // индикатор хода добавляется поверх неё.
        styles[square] = { ...(styles[square] || {}), ...dotStyle };
      }
    }

    /*
     * Шах рисуем поверх остальной подсветки: король должен быть
     * заметен и на клетке-источнике задания, и на последнем ходе.
     */
    if (checkState.kingSquare) {
      styles[checkState.kingSquare] = {
        ...(styles[checkState.kingSquare] || {}),
        ...getKingCheckStyle(checkState.isCheckmate),
      };
    }

    return styles;
  }, [
    checkState,
    currentTask?.source_square,
    legalMovesForSelected,
    logicFen,
    moveSource,
    selectedSquares,
  ]);

  const nextTask = () => {
    // Нельзя перескочить стрелкой через нерешённое задание. Кружочки
    // используют то же правило: открыта только текущая или уже пройденная
    // задача.
    const currentSolved = currentTask && solvedTaskIds.has(currentTask.id);
    if (currentSolved && taskIndex < visibleTasks.length - 1) {
      setTaskIndex((index) => index + 1);
    }
  };

  const selectVariation = (variation) => {
    if (!variation) return;
    // Первое задание ветки идёт сразу после общей линии: доска встанет
    // на позицию после вступительного хода соперника (intro_move).
    setBranchId(variation.id);
    setTaskIndex(commonTasks.length);
    setTaskResult(null);
  };

  if (loading && modules.length === 0 && user) {
    return (
      <div className="training-page training-page--centered" ref={pageRef}>
        <div className="training-loading">Загрузка учебного курса...</div>
      </div>
    );
  }

  if (!user) {
    return (
      <div className="training-page training-page--centered" ref={pageRef}>
        <div className="training-center-wrap">
          <div className="training-register-wall">
            <h1>Обучение доступно после регистрации</h1>
            <p>
              Зарегистрируйтесь, чтобы проходить учебные модули по шахматам
              и сохранять свой прогресс.
            </p>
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

  if (
    !selectedModule &&
    !requestedModuleSlug &&
    !showBasicCourse &&
    Number(user.elo) >= 2000
  ) {
    return (
      <div className="training-page training-page--centered">
        <section className="training-register-wall">
          <div className="training-kicker">Продвинутый уровень</div>
          <RatingBandProgress userId={userId} />
          <h1>Практика для вашего уровня</h1>
          <p>
            Базовый курс объясняет правила и ходы фигур. Для рейтинга от 2000
            начните с тактических задач своего уровня.
          </p>
          <button
            type="button"
            className="training-primary-btn"
            onClick={() => navigate("/puzzles?rating_min=2000")}
          >
            Решать задачи от 2000 →
          </button>
          <button
            type="button"
            className="training-secondary-btn"
            onClick={() => navigate("/training?basics=1")}
          >
            Открыть базовый курс
          </button>
        </section>
      </div>
    );
  }

  if (!selectedModule) {
    const course = progress?.modules;

    return (
      <div
        className="training-page training-page--course"
        ref={pageRef}
      >
        <div className="training-course-layout">
          <main className="training-course-main">
            <section className="training-hero">
              <h1>Обучение шахматам</h1>
              <RatingBandProgress userId={userId} />

              {course && course.total > 0 && (
                <div className="training-course-progress">
                  <div className="training-course-progress__head">
                    <span>
                      Пройдено модулей: {course.completed} из {course.total}
                    </span>
                    <strong>{Math.round(course.percent)}%</strong>
                  </div>
                  <ProgressBar
                    value={course.percent}
                    label={`Прогресс курса: ${Math.round(course.percent)}%`}
                  />
                </div>
              )}
            </section>

            {error && <div className="training-global-error">{error}</div>}

            <div className="training-modules-path" ref={modulesPathRef}>
              {modules.map((module, index) => {
                const moduleProgress = moduleProgressBySlug.get(module.slug);
                const moduleDueItems = dueByModuleSlug.get(module.slug) || [];
                const side = index % 2 === 0 ? "left" : "right";

                return (
                  <div
                    key={module.id}
                    ref={(el) => {
                      if (el) moduleNodeRefs.current.set(module.id, el);
                      else moduleNodeRefs.current.delete(module.id);
                    }}
                    className={`training-module-node-shell training-module-node-shell--${side}`}
                  >
                    {/*
                     * Закрытый модуль виден в программе курса, но не
                     * открывается: доступ задаёт Elo-корзина пользователя.
                     * Подсказку объясняем в title и в плашке внутри.
                     */}
                    <button
                      type="button"
                      className={`training-module-node training-module-node--${side} ${
                        module.enabled ? "" : "training-module-node--disabled"
                      } ${module.locked ? "training-module-node--locked" : ""}`}
                      onClick={() => {
                        if (!module.enabled) return;
                        if (module.locked) {
                          if (user && user.onboarding_completed === false) {
                            setError("Обучение откроется после заполнения анкеты.");
                            return;
                          }
                          setError(
                            user?.elo == null
                              ? `Начните турнир. Для модуля нужен рейтинг Elo ${module.required_elo} и выше.`
                              : `Модуль откроется при рейтинге Elo ${module.required_elo} и выше.`,
                          );
                          return;
                        }
                        navigate(
                          `/training?module=${encodeURIComponent(module.slug)}`,
                        );
                      }}
                      disabled={!module.enabled || module.locked}
                      title={
                        module.locked ? lockedModuleHint(module) : undefined
                      }
                    >
                      <span className="training-module-node-icon" aria-hidden="true">
                        {MODULE_ICONS[module.slug] || "♟"}
                      </span>
                      <span className="training-module-node-main">
                        <span className="training-module-node-title">{module.title}</span>
                        {module.level_label && (
                          <span className="training-module-level">
                            Уровень {module.level_label}
                          </span>
                        )}
                        <span className="training-module-node-description">
                          {module.description}
                        </span>

                        {module.enabled && !module.locked && moduleProgress && (
                          <span className="training-module-progress">
                            <span className="training-module-progress__head">
                              <span>
                                {moduleProgress.tasks_solved} из{" "}
                                {moduleProgress.tasks_total} заданий
                              </span>
                              <strong>{Math.round(moduleProgress.percent)}%</strong>
                            </span>
                            <ProgressBar
                              value={moduleProgress.percent}
                              label={`${module.title}: ${Math.round(moduleProgress.percent)}%`}
                            />
                          </span>
                        )}

                        {/* Счётчик уроков и заданий дублировал строку прогресса
                            выше, поэтому плашку с ним убрали. Для ещё не
                            открытых модулей оставляем статус «Скоро». */}
                        {!module.enabled && (
                          <span className="training-module-meta">Скоро</span>
                        )}
                        {module.enabled && module.locked && (
                          <span className="training-module-meta training-module-meta--locked">
                            🔒 {lockedModuleHint(module)}
                          </span>
                        )}
                      </span>
                    </button>

                    {module.enabled && moduleDueItems.length > 0 && (
                      <button
                        type="button"
                        className="training-module-due-badge"
                        onClick={() =>
                          setDueModalTarget({ kind: "module", slug: module.slug })
                        }
                        aria-label={`Повторить по модулю «${module.title}»: ${formatTaskCount(
                          moduleDueItems.length,
                        )}`}
                        title={`Пора повторить: ${formatTaskCount(moduleDueItems.length)}`}
                      >
                        <span aria-hidden="true">!</span>
                      </button>
                    )}
                  </div>
                );
              })}
              {knightPos && (
                <div
                  className={`training-knight-rider${
                    knightInstant ? " training-knight-rider--instant" : ""
                  }`}
                  style={{ top: knightPos.top, left: knightPos.left }}
                  aria-hidden="true"
                >
                  <span className="training-knight-hop" key={knightHops}>
                    <span className="training-knight-glyph">♘</span>
                  </span>
                </div>
              )}
            </div>
          </main>
        </div>

        {dueModalTarget && dueModalItems.length > 0 && (
          <div
            className="training-due-modal"
            onClick={() => setDueModalTarget(null)}
          >
            <section
              className="training-due-modal-card"
              role="dialog"
              aria-modal="true"
              aria-labelledby={dueModalTitleId}
              onClick={(event) => event.stopPropagation()}
            >
              <button
                type="button"
                className="training-due-modal-close"
                onClick={() => setDueModalTarget(null)}
                aria-label="Закрыть окно повторений"
                ref={dueModalCloseRef}
              >
                ✕
              </button>

              <div className="training-due-modal-head">
                <span className="training-due-modal-kicker">Пора повторить</span>
                <h2 id={dueModalTitleId}>{dueModalModule?.title}</h2>
                <p>
                  {dueModalLesson && (
                    <>
                      Урок «{dueModalLesson.title}».{" "}
                    </>
                  )}
                  {formatTaskCount(dueModalItems.length)} ждут повторения.
                  Это займёт пару минут.
                </p>
              </div>

              <div className="training-due-modal-list">
                {dueModalItems.map((item) => (
                  <button
                    type="button"
                    key={item.review.id}
                    className="training-due-card"
                    onClick={() => openDueItem(item)}
                  >
                    <span className="training-due-card-main">
                      <strong>{item.task.title}</strong>
                      <span>
                        {item.module.title} · {item.lesson.title}
                      </span>
                    </span>
                    <span className="training-due-card-arrow" aria-hidden="true">→</span>
                  </button>
                ))}
              </div>
            </section>
          </div>
        )}

        <SiteFooter />
      </div>
    );
  }

  if (!lesson) {
    return (
      <div className="training-page training-page--lessons" ref={pageRef}>
        <div className="training-toolbar">
          <button type="button" className="training-back-btn" onClick={backToModules}>
            ← Все модули
          </button>
          <button
            type="button"
            className="learning-crosslink"
            onClick={openPuzzlesForCurrentTopic}
          >
            Проверить на пазлах этой темы
          </button>
        </div>

        <section className="training-module-header">
          <div className="training-module-header-icon">
            {MODULE_ICONS[selectedModule.slug] === "♘" ||
            MODULE_ICONS[selectedModule.slug] === "♞" ? (
              <span className="training-module-header-icon__glyph">
                {MODULE_ICONS[selectedModule.slug]}
              </span>
            ) : (
              MODULE_ICONS[selectedModule.slug] || "♟"
            )}
          </div>
          <div>
            <div className="training-kicker">Учебный модуль</div>
            <h1>{selectedModule.title}</h1>
            {selectedModule.level_label && (
              <div className="training-module-level training-module-level--header">
                Уровень {selectedModule.level_label}
              </div>
            )}
            <p>{selectedModule.description}</p>
            {finalButton}
          </div>
        </section>

        {error && <div className="training-global-error">{error}</div>}

        <div className="training-path">
          {lessonSections.map((section) => (
            <div className="training-path-section" key={section.key}>
              {section.title && (
                <div className="training-path-banner">
                  <strong>{section.title}</strong>
                  <span>
                    {section.done} из {section.lessons.length} уроков
                  </span>
                </div>
              )}
              <div className="training-path-nodes">
                {section.lessons.map(({ item, state, progress, globalIndex }) => {
                  const side = globalIndex % 2 === 0 ? "left" : "right";
                  const lessonDueItems =
                    dueByLessonId.get(String(item.id)) || [];

                  return (
                    <div
                      className={`training-path-node-shell training-path-node-shell--${side}`}
                      key={item.id}
                    >
                      <button
                        type="button"
                        className={`training-path-node training-path-node--${state} training-path-node--${side}`}
                        onClick={() => openLesson(item.id)}
                        title={`${item.title}${
                          state === "done"
                            ? " - пройден"
                            : state === "current"
                              ? " - текущий"
                              : ""
                        }`}
                      >
                        <span className="training-path-circle" aria-hidden="true">
                          {state === "done" ? "✓" : globalIndex + 1}
                        </span>
                        <span className="training-path-label">
                          <span className="training-path-title">{item.title}</span>
                          <span className="training-path-meta">
                            {item.task_count}{" "}
                            {item.task_count === 1 ? "задание" : "задания"}
                          </span>
                          {progress && (
                            <span className="training-path-progress-bar">
                              <ProgressBar
                                value={progress.percent}
                                label={`${item.title}: ${progress.tasks_solved} из ${progress.tasks_total}`}
                              />
                            </span>
                          )}
                        </span>
                      </button>

                      {lessonDueItems.length > 0 && (
                        <button
                          type="button"
                          className="training-path-due-badge"
                          onClick={() =>
                            setDueModalTarget({
                              kind: "lesson",
                              lessonId: item.id,
                            })
                          }
                          aria-label={`Повторить по уроку «${item.title}»: ${formatTaskCount(
                            lessonDueItems.length,
                          )}`}
                          title={`Пора повторить: ${formatTaskCount(
                            lessonDueItems.length,
                          )}`}
                        >
                          <span aria-hidden="true">!</span>
                        </button>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          ))}
        </div>
        <SiteFooter />
      </div>
    );
  }

  return (
    <div className="training-page training-page--lesson" ref={pageRef}>
      <div className="training-toolbar training-toolbar--spread">
        <button type="button" className="training-back-btn" onClick={backToLessons}>
          ← Уроки модуля
        </button>
        <button
          type="button"
          className="learning-crosslink"
          onClick={openPuzzlesForCurrentTopic}
        >
          Проверить на пазлах этой темы
        </button>
      </div>

      {error && <div className="training-global-error">{error}</div>}

      <div className="training-lesson-layout">
        <aside className="training-theory-panel">
          <div className="training-kicker">{selectedModule.title}</div>
          <h2>{lesson.title}</h2>
          <p>{lesson.theory}</p>

          <div className="training-theory-navigation">
            <button
              type="button"
              className="training-progress-nav"
              onClick={() => navigateLesson(-1)}
              disabled={currentLessonIndex <= 0}
              aria-label="Предыдущий урок"
              title="Предыдущий урок"
            >
              ←
            </button>
            <span>{currentLessonIndex + 1} / {lessons.length}</span>
            <button
              type="button"
              className="training-progress-nav"
              onClick={() => navigateLesson(1)}
              disabled={currentLessonIndex < 0 || currentLessonIndex >= lessons.length - 1}
              aria-label="Следующий урок"
              title="Следующий урок"
            >
              →
            </button>
          </div>

          <div className="training-lesson-progress">
            <button
              type="button"
              className="training-progress-nav"
              onClick={() => setTaskIndex((index) => Math.max(0, index - 1))}
              disabled={taskIndex <= 0}
              aria-label="Предыдущее задание"
              title="Предыдущее задание"
            >
              ←
            </button>
            {visibleTasks.map((task, index) => {
              const solved = solvedTaskIds.has(task.id);
              // Последовательное прохождение: точка открыта, если задание
              // уже решено, оно первое, или решено предыдущее. Прыгнуть
              // с 1 сразу на 3, не решив 2, нельзя.
              const unlocked =
                index === 0 ||
                solved ||
                solvedTaskIds.has(visibleTasks[index - 1].id);

              return (
                <button
                  type="button"
                  key={task.id}
                  className={[
                    "training-progress-dot",
                    index === taskIndex ? "training-progress-dot--active" : "",
                    solved ? "training-progress-dot--solved" : "",
                    unlocked ? "" : "training-progress-dot--locked",
                  ]
                    .filter(Boolean)
                    .join(" ")}
                  onClick={() => setTaskIndex(index)}
                  disabled={!unlocked}
                  title={`Задание ${index + 1}: ${task.title}${
                    solved
                      ? " - решено"
                      : unlocked
                        ? ""
                        : " - сначала решите предыдущее"
                  }`}
                >
                  {index + 1}
                </button>
              );
            })}
            <button
              type="button"
              className="training-progress-nav"
              onClick={nextTask}
              disabled={
                taskIndex >= visibleTasks.length - 1 ||
                !currentTask ||
                !solvedTaskIds.has(currentTask.id)
              }
              aria-label="Следующее задание"
              title={
                currentTask && !solvedTaskIds.has(currentTask.id)
                  ? "Сначала решите текущее задание"
                  : "Следующее задание"
              }
            >
              →
            </button>
          </div>

          {lessonVariations.length > 0 && (
            <div className="training-variations">
              <div className="training-kicker">Развилка</div>
              <p className="training-variations-lead">
                {commonLineDone
                  ? "Общая линия пройдена. Выберите, как ответит соперник, - и доска покажет ходы этой ветки."
                  : "Сначала пройдите общую линию, затем выберите вариант соперника."}
              </p>
              <div className="training-variation-list">
                {lessonVariations.map((variation) => {
                  const active = variation.id === branchId;
                  return (
                    <button
                      type="button"
                      key={variation.id}
                      className={`training-variation-card${
                        active ? " training-variation-card--active" : ""
                      }`}
                      onClick={() => selectVariation(variation)}
                      disabled={!commonLineDone}
                      aria-pressed={active}
                      title={variation.description || variation.label}
                    >
                      <span className="training-variation-label">
                        {variation.label}
                      </span>
                      {variation.line && (
                        <span className="training-variation-line">
                          {variation.line}
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>
              {selectedVariation?.description && (
                <p className="training-variation-description">
                  {selectedVariation.description}
                </p>
              )}
            </div>
          )}

          {visibleTasks.length > 0 && (
            <div className="training-theory-summary">
              <div className="training-theory-summary-head">
                <span>Прогресс урока</span>
                <strong>
                  {solvedLessonTaskCount} / {visibleTasks.length}
                </strong>
              </div>
              <ProgressBar
                value={lessonTaskProgress}
                label={`Выполнено заданий урока: ${solvedLessonTaskCount} из ${visibleTasks.length}`}
              />
              <p>
                {solvedLessonTaskCount === visibleTasks.length
                  ? "Все задания урока решены. Можно переходить дальше."
                  : "Решайте задания на доске — верные ответы отмечаются в прогрессе."}
              </p>
            </div>
          )}
        </aside>

        <main className="training-board-column">
          {selectedVariation && (
            <div className="training-branch-banner">
              <span className="training-branch-banner-label">
                {selectedVariation.label}
              </span>
              <span className="training-branch-banner-line">
                Соперник сыграл {selectedVariation.intro_san} ·{" "}
                {selectedVariation.line}
              </span>
            </div>
          )}
          {currentTask ? (
            <div className="training-board-wrapper" data-logo-anchor>
              <div
                className="board-annotation-surface"
                style={{ width: boardWidth, height: boardWidth }}
                onMouseDown={handleBoardMouseDown}
              >
                <ReactChessboard
                  id={boardId}
                  position={boardPosition || currentTask.fen}
                  onSquareRightClick={toggleCircle}
                  onPieceDrop={handlePieceDrop}
                  onSquareClick={handleSquareClick}
                  boardWidth={boardWidth}
                  animationDuration={180}
                  boardOrientation="white"
                  showBoardNotation={true}
                  customNotationStyle={{
                    fontSize: "12px",
                    fontFamily: "var(--font-ui)",
                    fontWeight: "500",
                    color: "#4a3220",
                  }}
                  customPieces={customPieces}
                  customSquareStyles={customSquareStyles}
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
                />
                <BoardAnnotationCircles
                  squares={circles}
                  boardWidth={boardWidth}
                />
                <BoardStars
                  squares={starBoard.squares}
                  boardWidth={boardWidth}
                />
              </div>
            </div>
          ) : (
            <div className="training-empty">В этом уроке пока нет заданий.</div>
          )}
        </main>

        <aside className="training-task-panel">
          {currentTask && (
            <>
              {!isStarTask && <div className="training-task-type">
                {TASK_TYPE_LABELS[currentTask.task_type] || "Учебное задание"}
              </div>}
              <h2>{isStarTask ? ROUTE_TITLES[currentTask.payload?.piece] || currentTask.title : currentTask.title}</h2>
              {!isStarTask && <p className="training-task-instruction">{currentTask.instruction}</p>}

              {currentTask.task_type === "select_squares" && (
                <div className="training-selected-summary">
                  <span>Выбрано клеток: {selectedSquares.length}</span>
                  {selectedSquares.length > 0 && (
                    <span className="training-selected-list">
                      {selectedSquares.slice().sort().join(", ")}
                    </span>
                  )}
                </div>
              )}

              {currentTask.task_type === "make_move" && (
                <div className="training-help-text">
                  Перетащите фигуру с выделенного поля или выберите начальную и
                  конечную клетки двумя кликами.
                </div>
              )}

              {isStarTask && (
                <div className="star-round" aria-live="polite">
                  <div className="star-medals" aria-label={`Звёзд: ${projectedStars} из 3`}>
                    {[1,2,3].map(n => <span key={n} className={n <= projectedStars ? "lit" : ""}>★</span>)}
                  </div>
                  <div className="star-facts">
                    <span>Цели <b>{collected}/{starTotal}</b></span>
                    <span>Ходы <b>{starMoves.length}</b></span>
                    <span>Рекорд <b>{bestStars}/3</b></span>
                  </div>
                  <div className="star-slots" aria-hidden="true">
                    {getStarSquares(currentTask).map(sq =>
                      <span key={sq} className={starBoard.squares.includes(sq) ? "" : "taken"}>{sq}</span>)}
                  </div>
                  <p>{taskResult?.feedback || (allCollected ? "Все цели собраны. Сохраните результат."
                    : starMoves.length >= 40 ? "Лимит ходов исчерпан. Завершите попытку."
                    : starMoveHint || `Соберите все цели за ${starTotal} ${starTotal >= 5 ? "ходов" : "хода"}.`)}</p>

                  <details>
                    <summary>Как считается результат</summary>
                    <p>★★★ Все цели без лишних ходов.</p>
                    <p>★★ Хотя бы половина целей или все с лишними ходами.</p>
                    <p>★ Меньше половины, но хотя бы одна цель.</p>
                    <p>Сохраняем лучший результат. Для зачёта соберите всё. В попытке до 40 ходов.</p>
                  </details>
                </div>
              )}

              {currentTask.task_type === "choose_option" && (
                <div className="training-options">
                  {(currentTask.payload?.options || []).map((option) => (
                    <button
                      type="button"
                      key={option.id}
                      className={`training-option-btn ${
                        selectedOption === option.id
                          ? "training-option-btn--selected"
                          : ""
                      }`}
                      onClick={() => {
                        setSelectedOption(option.id);
                        if (!taskResult?.correct) setTaskResult(null);
                      }}
                      disabled={checking || taskResult?.correct}
                    >
                      {option.label}
                    </button>
                  ))}
                </div>
              )}

              {currentTask.task_type === "select_squares" && !taskResult?.correct && (
                <div className="training-actions">
                  <button
                    type="button"
                    className="training-primary-btn"
                    onClick={handleCheckSquares}
                    disabled={checking || selectedSquares.length === 0}
                  >
                    {checking ? "Проверка..." : "Проверить"}
                  </button>
                  <button
                    type="button"
                    className="training-secondary-btn"
                    onClick={() => {
                      setSelectedSquares([]);
                      setTaskResult(null);
                    }}
                    disabled={checking || selectedSquares.length === 0}
                  >
                    Сбросить
                  </button>
                </div>
              )}

              {isStarTask && (
                <div className="training-actions">
                  {!taskResult && <button type="button" className="training-primary-btn"
                    onClick={handleCheckStarMoves} disabled={checking || !starMoves.length}>
                    {checking ? "Проверяем…" : allCollected ? "Сохранить результат" : "Завершить попытку"}
                  </button>}
                  <button type="button" className="training-secondary-btn" onClick={resetStarTask}
                    disabled={checking || !starMoves.length}>
                    {taskResult ? "Сыграть ещё раз" : "Начать заново"}
                  </button>
                </div>
              )}

              {currentTask.task_type === "choose_option" && !taskResult?.correct && (
                <div className="training-actions">
                  <button
                    type="button"
                    className="training-primary-btn"
                    onClick={handleCheckOption}
                    disabled={checking || !selectedOption}
                  >
                    {checking ? "Проверка..." : "Проверить ответ"}
                  </button>
                </div>
              )}

              {!taskResult?.correct && (
                <>
                  <button
                    type="button"
                    className="training-secondary-btn"
                    onClick={handleShowTaskHint}
                    disabled={checking || hintVisible}
                  >
                    {hintVisible ? "Подсказка открыта" : "Подсказка"}
                  </button>
                  {hintVisible && (
                    <div className="training-hint-box">
                      {getTaskHint(currentTask)}
                    </div>
                  )}
                </>
              )}

              {checking && currentTask.task_type === "make_move" && (
                <div className="training-checking">Проверяем ход...</div>
              )}

              {taskResult && !isStarTask && (
                <div
                  className={`training-result ${
                    taskResult.correct
                      ? "training-result--success"
                      : "training-result--error"
                  }`}
                >
                  <strong>{taskResult.correct ? "Верно!" : "Попробуйте ещё раз"}</strong>
                  <span>{taskResult.feedback}</span>
                  <span className="training-result-score">
                    Результат: {Math.round((taskResult.score || 0) * 100)}%
                  </span>
                  {taskResult.correct && taskResult.explanation && (
                    <p>{taskResult.explanation}</p>
                  )}
                  {taskResult.correct && taskIndex < visibleTasks.length - 1 && (
                    <span className="training-auto-hint">
                      Следующее задание откроется автоматически…
                    </span>
                  )}
                </div>
              )}

              {taskResult?.correct && finalButton}
              {taskResult?.correct && taskIndex < visibleTasks.length - 1 && (
                <button type="button" className="training-next-btn" onClick={nextTask}>
                  Следующее задание →
                </button>
              )}

              {taskResult?.correct && taskIndex === visibleTasks.length - 1 && (
                lessonVariations.length > 0 && !branchId ? (
                  <div className="training-lesson-complete">
                    <div className="training-complete-icon">⇉</div>
                    <strong>Общая линия пройдена</strong>
                    <span>
                      Выберите развилку в панели теории - соперник ответит
                      по-разному, и задания пойдут по выбранной ветке.
                    </span>
                  </div>
                ) : (
                  <div className="training-lesson-complete">
                    <div className="training-complete-icon">✓</div>
                    <strong>Урок завершён</strong>
                    <span>
                      {lessonVariations.length > 1
                        ? "Результат сохранён. Другие ветки развилки можно пройти отдельно."
                        : "Результат сохранён. Можно перейти к следующему уроку."}
                    </span>
                    <button type="button" className="training-next-btn" onClick={backToLessons}>
                      К списку уроков
                    </button>
                  </div>
                )
              )}
            </>
          )}
        </aside>
      </div>
      <SiteFooter />
    </div>
  );
}
