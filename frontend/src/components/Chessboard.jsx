import {
  useState,
  useRef,
  useCallback,
  useEffect,
  useMemo,
  forwardRef,
  useId,
  useImperativeHandle,
} from "react";
import { Chessboard as ReactChessboard } from "react-chessboard";
import { Chess } from "chess.js";
import { Link } from "react-router-dom";
import { saveLocalBotGame } from "../localBotGames.js";
import { buildNewGameForfeit } from "../newGameOutcome.js";
import { playMoveSound } from "../moveSound.js";

import { getCheckState, getKingCheckStyle } from "../chessStatus.js";
import { promotionColorForMove } from "../promotion.js";
import useBoardAnnotations from "../useBoardAnnotations.js";
import BoardAnnotationCircles from "./BoardAnnotationCircles.jsx";
import PromotionDialog from "./PromotionDialog.jsx";
import { ClockStrip } from "./ClockPanel.jsx";
import {
  fetchMaiaMove,
  fetchEval,
  fetchCompareMoves,
  saveMoveToDataset,
  fetchExplainMove,
  finishGame,
  reviewGame,
  getAccessToken,
  getStoredUser,
} from "../api.js";

/*
 * id залогиненного пользователя (число) или null для анонима.
 * Ходы и партии анонимов уходят в БД с user_id = NULL.
 * Используем getStoredUser из api.js: ключ хранения - gigachess_user.
 */
function getCurrentUserId() {
  const id = getStoredUser()?.id;
  return Number.isFinite(id) ? id : null;
}

/*
 * Переключатель соперника в колонке доски (см. app.jsx). Он стоит над
 * строкой «шкала + доска» и занимает высоту .main-area, поэтому его
 * блок учитывают и высота колонок истории/чата, и расчёт размера доски.
 * Ищем от колонки доски, а не по всему документу.
 */
function findBoardPicker(stageEl) {
  return stageEl?.querySelector(":scope > .play-mode-picker") ?? null;
}

let gameId = "game_" + Date.now();

/*
 * Имена файлов фигур в public/pieces. Ключи - как в chess.js
 * (piece.type). Нужны, чтобы рисовать иконки съеденного материала
 * и «призрак» фигуры на клетке предхода.
 */
const PIECE_FILE_NAMES = {
  p: "pawn",
  n: "knight",
  b: "bishop",
  r: "rook",
  q: "queen",
  k: "king",
};

/*
 * Небольшая задержка перед выполнением предхода: даём доске
 * проиграть анимацию ответа Maia3, чтобы игрок успел увидеть,
 * на что именно он отвечает.
 */
const PREMOVE_EXECUTION_DELAY = 220;

/*
 * Порядок иконок в плашке перевеса: от пешки к ферзю, как в списке
 * съеденных фигур на chess.com.
 */
const MATERIAL_PIECE_ORDER = ["p", "n", "b", "r", "q"];

/*
 * Начальная позиция: по ней понимаем, что партия только началась -
 * нужно для первого хода Maia3, когда играем чёрными.
 */
const START_POSITION =
  "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

/*
 * Воспроизводим SAN с той позиции, с которой действительно начали игру.
 */
function toUciMoves(sanMoves, startFen) {
  const replay = new Chess(startFen);
  const moves = [];

  for (const san of sanMoves) {
    try {
      const move = replay.move(san);
      if (move) {
        moves.push(move.from + move.to + (move.promotion || ""));
      }
    } catch {
      break;
    }
  }

  return moves;
}

/*
 * Подписи для итогов разбора: что именно произошло с ходами игрока.
 * Порядок - от лучших к худшим, чтобы строка читалась слева направо.
 */
const REVIEW_COUNT_LABELS = [
  ["brilliant", "бриллиантовых"],
  ["best", "лучших"],
  ["excellent", "отличных"],
  ["good", "хороших"],
  ["inaccuracy", "неточностей"],
  ["mistake", "ошибок"],
  ["blunder", "зевков"],
];

function formatAccuracy(accuracy) {
  if (accuracy == null) return "-";
  return `${accuracy.toFixed(1).replace(".", ",")}%`;
}

/*
 * Меньше этого числа оцененных ходов - процент строить рано: на выборке
 * в три-четыре хода он гуляет на несколько пунктов от прогона к прогону,
 * а один ход решает всё. Порог тот же по смыслу, что MIN_SCORED_MOVES
 * в точности по этапам.
 */
const MIN_RELIABLE_MOVES = 8;

const AI_MOVE_DELAY_MS = 450;

/*
 * Описание итога партии для карточки. На мате ход принадлежит
 * проигравшей стороне: если это сторона игрока - поражение, иначе победа.
 */
function describeGameOver(g, playerColor) {
  if (g.isCheckmate()) {
    return g.turn() === playerColor
      ? {
          outcome: "loss",
          reason: `Мат - победили ${playerColor === "w" ? "чёрные" : "белые"}`,
        }
      : { outcome: "win", reason: "Мат! Вы победили" };
  }
  if (g.isStalemate()) {
    return { outcome: "draw", reason: "Пат - ничья" };
  }
  if (g.isThreefoldRepetition()) {
    return { outcome: "draw", reason: "Троекратное повторение - ничья" };
  }
  if (g.isInsufficientMaterial()) {
    return { outcome: "draw", reason: "Недостаточно материала - ничья" };
  }
  if (g.isDrawByFiftyMoves()) {
    return { outcome: "draw", reason: "Правило 50 ходов - ничья" };
  }
  return { outcome: "draw", reason: "Ничья" };
}

function GameReviewSummary({ review }) {
  const counts = review.counts || {};
  const parts = REVIEW_COUNT_LABELS.filter(
    ([key]) => (counts[key] || 0) > 0,
  ).map(([key, label]) => `${label}: ${counts[key]}`);

  /*
   * Подсказка, сколько точности не хватает до следующей звезды:
   * без неё «ноль звёзд» выглядит как поломка, а не как результат.
   * Потолок по результату партии учитываем: за поражение больше одной
   * звезды не дают, и обещать «до 2 звёзд» нельзя.
   */
  const thresholds = review.thresholds || {};
  const stars = Number.isFinite(review.stars) ? review.stars : 0;
  const cap = Number.isFinite(review.star_cap) ? review.star_cap : 3;
  const nextStar = stars < cap ? stars + 1 : null;
  const nextThreshold =
    nextStar !== null && thresholds[String(nextStar)] != null
      ? thresholds[String(nextStar)]
      : null;

  /*
   * Почему звёзд меньше, чем позволяет точность. Без этой строки
   * «1 звезда за 100% точности» выглядит как ошибка подсчёта.
   */
  const capNote =
    stars >= cap && review.outcome === "loss"
      ? "За поражение максимум одна звезда"
      : stars >= cap && review.outcome === "draw"
        ? "За ничью максимум две звезды"
        : null;

  return (
    <div className="gameover-review">
      <div
        className="gameover-stars"
        aria-label={`Оценка партии: ${stars} из 3 звёзд`}
      >
        {[1, 2, 3].map((star) => (
          <span
            key={star}
            className={`gameover-star${
              star <= stars ? " gameover-star--on" : ""
            }`}
            aria-hidden="true"
          >
            ★
          </span>
        ))}
      </div>
      <div className="gameover-review-accuracy">
        Точность: {formatAccuracy(review.accuracy)}
      </div>
      <div className="gameover-review-detail">
        {parts.length > 0 ? parts.join(" · ") : "Ходы игрока не разобраны"}
      </div>
      {nextThreshold !== null && review.accuracy != null && (
        <div className="gameover-review-note">
          До {nextStar} {nextStar === 1 ? "звезды" : "звёзд"} нужно{" "}
          {String(nextThreshold).replace(".", ",")}% точности
        </div>
      )}
      {capNote && <div className="gameover-review-note">{capNote}</div>}
      {review.truncated && (
        <div className="gameover-review-note">
          Разобраны первые {review.moves_analyzed} ходов
        </div>
      )}
      {review.moves_decided > 0 && (
        <div className="gameover-review-note">
          {/*
           * Точность по ходам из решённых позиций не считается: когда
           * партия уже выиграна или проиграна, любой ход сохраняет те же
           * шансы и получает 100 %. Без этой строки «45 % за 17 ходов»
           * выглядит как ошибка подсчёта.
           */}
          В точность вошли {review.moves_scored ?? 0} из{" "}
          {review.moves_analyzed ?? 0} ходов: остальные сделаны в уже
          решённой позиции
        </div>
      )}
      {Number.isFinite(review.moves_scored) &&
        review.moves_scored < MIN_RELIABLE_MOVES && (
          <div className="gameover-review-note">
            {/*
             * Процент по трём-четырём ходам гуляет на несколько пунктов
             * от прогона к прогону: движок ищет 300 мс, и оценка соседних
             * позиций чуть разная. Честнее предупредить, чем показывать
             * «55,8 %» как приговор всей игре.
             */}
            Оценено мало ходов - точность ориентировочная, смотрите на
            разметку ошибок
          </div>
        )}
      <div className="gameover-review-note">
        Оценка каждого хода есть в истории партии - листайте ходы стрелками
      </div>
    </div>
  );
}

const ChessboardComponent = forwardRef(function ChessboardComponent(
  {
    onStateChange,
    chatCollapsed = false,
    active = true,
    clock,
  },
  ref,
) {
  const gameRef = useRef(new Chess());

  /*
   * Уникальный id доски.
   *
   * Все доски react-chessboard на странице делят один dnd-менеджер
   * (библиотека держит его синглтоном на window), а внутренний
   * CustomDragLayer рисует «фигуру под курсором» только тогда, когда
   * item.id совпадает с id доски. По умолчанию id = 0 у всех досок,
   * поэтому при перетаскивании фигуры на главной доске такую же фигуру
   * рисовала и мини-доска из подсказки - фигура «раздваивалась».
   */
  const boardId = useId();

  const [fen, setFen] = useState(gameRef.current.fen());
  const { circles, toggleCircle, handleBoardMouseDown } = useBoardAnnotations({
    fen,
  });
  const [moveHistory, setMoveHistory] = useState([]);
  const [turn, setTurn] = useState("w");

  /*
   * Сколько ходов сделал сам игрок. Нужен для фиксации уровня Maia3:
   * за белых это первый ход партии, за чёрных - второй (первый делает
   * Maia3), поэтому привязываться к длине истории нельзя.
   */
  const [playerMovesPlayed, setPlayerMovesPlayed] = useState(0);

  /*
   * Итог партии для оверлея «Победа / Поражение / Ничья»:
   * null - партия идёт, иначе { outcome: "win"|"loss"|"draw", reason }.
   * Игрок играет выбранной стороной (см. playerColor), поэтому мат при
   * ходе игрока - поражение, мат при ходе соперника - победа.
   */
  const [gameResult, setGameResult] = useState(null);
  const [coinChange, setCoinChange] = useState(null);
  const [resignConfirmOpen, setResignConfirmOpen] = useState(false);
  const [reviewArchiveId, setReviewArchiveId] = useState(null);
  /*
   * Карточку итога можно закрыть кликом по фону, чтобы рассмотреть
   * финальную позицию. Признак хранится отдельно от gameResult: иначе
   * карточка закрывалась бы вместе с кнопкой «Разобрать партию».
   */
  const [resultCardDismissed, setResultCardDismissed] = useState(false);

  const [boardFlipped, setBoardFlipped] = useState(false);
  const [elo, setElo] = useState(1500);

  /*
   * Уровень Maia3 фиксируется после первого хода игрока: за белых это
   * первый ход партии, за чёрных - второй, после ответа Maia3. Иначе
   * можно доиграть на 800 и перед матом поставить 2600, а победа
   * засчитается как победа над 2600.
   */
  const levelLocked = playerMovesPlayed > 0;

  /*
   * Уровень, с которым реально шла партия. Запоминаем его, пока игрок
   * ещё не сделал первый ход; на завершении партии отправляем именно
   * это значение, а не текущее состояние слайдера.
   */
  const gameLevelRef = useRef(elo);

  useEffect(() => {
    if (!levelLocked) {
      gameLevelRef.current = elo;
    }
  }, [levelLocked, elo]);

  /*
   * Сторона игрока: "w" - белые, "b" - чёрные. При открытии главной
   * страницы показываем меню выбора (та же карточка, что и итог партии),
   * поэтому по умолчанию выбраны белые, а меню открыто.
   */
  const [playerColor, setPlayerColor] = useState("w");
  const [sidePickerOpen, setSidePickerOpen] = useState(true);
  const [positionImported, setPositionImported] = useState(false);
  const [newGameSubmitting, setNewGameSubmitting] = useState(false);
  const [newGameError, setNewGameError] = useState("");
  const newGameSubmittingRef = useRef(false);

  const [isAiThinking, setIsAiThinking] = useState(false);
  const [maiaError, setMaiaError] = useState("");

  const [lastMove, setLastMove] = useState(null);

  const [positionSnapshots, setPositionSnapshots] = useState([]);
  const [viewIndex, setViewIndex] = useState(-1);
  const [isViewMode, setIsViewMode] = useState(false);

  const [selectedSquare, setSelectedSquare] = useState(null);
  const [legalMovesForSelected, setLegalMovesForSelected] = useState([]);

  /*
   * Превращение пешки ждёт выбора фигуры: { from, to, color }.
   * Свой диалог вместо встроенного в react-chessboard нужен потому,
   * что встроенный открывается только при перетаскивании - при ходе
   * кликами пешка молча становилась ферзём.
   */
  const [pendingPromotion, setPendingPromotion] = useState(null);

  /*
   * Клетка и фигура, с которой началось перетаскивание: { square, piece }.
   * react-chessboard прячет фигуру на исходной клетке (opacity: 0),
   * поэтому подсвечиваем её и рисуем полупрозрачного «призрака».
   */
  const [dragFrom, setDragFrom] = useState(null);

  /*
   * Предход: ход, который игрок ставит заранее, пока думает Maia3.
   * Храним максимум один предход - новый заменяет предыдущий.
   *
   * Ref нужен для отложенного выполнения: к моменту ответа Maia3
   * замыкание эффекта может содержать устаревшее состояние.
   */
  const [premove, setPremove] = useState(null);
  const premoveRef = useRef(null);

  const [boardWidth, setBoardWidth] = useState(560);
  const boardBoxRef = useRef(null);

  const [evalScore, setEvalScore] = useState(null);

  /*
   * Запрос оценки позиции у движка. Оценка приходит от лица белых,
   * поэтому ни доска, ни шкала её не пересчитывают. Ответ без оценки
   * (движок недоступен) старое значение не затирает.
   */
  const fetchEvalForPosition = useCallback((positionFen) => {
    fetchEval(positionFen)
      .then((data) => {
        if (data.evaluation) {
          setEvalScore(data.evaluation);
        }
      })
      .catch(() => {});
  }, []);

  /*
   * Разбор партии по запросу: до нажатия кнопки ничего не считаем.
   * review - ответ сервера (звёзды, точность, счётчики ходов),
   * reviewError - текст ошибки, reviewLoading - идёт разбор.
   */
  const [review, setReview] = useState(null);
  const [reviewError, setReviewError] = useState("");
  const [reviewLoading, setReviewLoading] = useState(false);
  // Разбор только что пришёл: доску нужно вернуть к начальной позиции,
  // чтобы ходы листались сначала, а не с финальной позиции партии.
  const resetForReviewRef = useRef(false);

  /*
   * Две независимые стрелки:
   *
   * Stockfish -> объективно лучший ход.
   * Maia3     -> ход, который выбрал бы человек заданного Elo.
   */
  const [stockfishArrow, setStockfishArrow] = useState(null);
  const [maiaArrow, setMaiaArrow] = useState(null);

  const [isComparing, setIsComparing] = useState(false);

  /*
   * Идентификатор текущей партии для серверного учёта подсказок.
   * Сервер сам считает, сколько подсказок выдано в этой партии:
   * клиент присылает только uid, а число берёт из ответа. Новый uid
   * создаётся при каждой новой партии и при загрузке чужого FEN,
   * поэтому счётчик не перетекает из партии в партию.
   */
  const gameUidRef = useRef(null);
  const [hintsUsed, setHintsUsed] = useState(0);
  const [hintsLimited, setHintsLimited] = useState(false);
  // Лимит приходит с сервера вместе со счётчиком: в интерфейсе не
  // должно быть своей копии этого числа.
  const [hintLimit, setHintLimit] = useState(3);

  const newGameUid = useCallback(() => {
    const uid =
      typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
        ? crypto.randomUUID()
        : `g${Date.now().toString(36)}${Math.random().toString(36).slice(2, 10)}`;
    gameUidRef.current = uid;
    setHintsUsed(0);
    setHintsLimited(false);
    if (typeof onStateChange === "function") {
      // Новая партия - новый счётчик: строка о подсказках прошлой
      // партии в чате не должна переходить в эту.
      onStateChange((prev) => ({ ...prev, hintUsage: null }));
    }
    return uid;
  }, [onStateChange]);

  const ensureGameUid = useCallback(() => gameUidRef.current || newGameUid(), [newGameUid]);

  /*
   * Номер партии для отложенного ответа Maia3: если начали новую партию
   * или загрузили другой FEN, пока движок думал, пришедший ход уже
   * неактуален и применяться не должен.
   */
  const gameGenRef = useRef(0);

  /*
   * Первый ход Maia3 при игре за чёрных запускаем один раз на партию:
   * иначе повторные рендеры дёргали бы движок заново.
   */
  const aiFirstMoveGenRef = useRef(-1);
  const keepPositionOnSidePickRef = useRef(false);

  /*
   * Ключ доски. react-chessboard держит позицию в своём внутреннем
   * состоянии (currentPosition) и обновляет её эффектом от пропа position
   * через анимацию длиной animationDuration. При резкой внешней смене
   * позиции (новая партия после мата, загрузка FEN) это состояние может
   * остаться от прежней позиции - фигуры не обновляются. Смена key
   * пересоздаёт доску, и она монтируется сразу с нужной позицией
   * (currentPosition берётся из пропа при монтировании).
   */
  const [boardKey, setBoardKey] = useState(0);

  const game = gameRef.current;

  /*
   * Сдаться можно только после того, как игрок сделал хотя бы один ход.
   * Во время ответа Maia кнопка временно недоступна, чтобы не сохранять
   * полупартию ровно в момент применения ответа движка. Если Maia вернула
   * ошибку, сдача снова разрешена — пользователь не должен застревать.
   */
  const canResign =
    playerMovesPlayed > 0 &&
    !gameResult &&
    !sidePickerOpen &&
    !isViewMode &&
    !isAiThinking &&
    (game.turn() === playerColor || Boolean(maiaError));

  /*
   * Шах и мат считаем по отображаемому FEN: при листании истории
   * доска показывает произвольный кадр партии, и подсветка должна
   * соответствовать именно ему.
   */
  const checkState = useMemo(() => getCheckState(fen), [fen]);

  /*
   * ============================================================
   * ПРЕДХОДЫ
   * ============================================================
   *
   * Предход проверяется только по геометрии фигуры: занятость клеток
   * и шахи на момент постановки не учитываются. Иначе нельзя было бы
   * поставить типовой предход-перебой на клетку, где сейчас стоит своя
   * фигура, или ход пешкой, путь которой пока перекрыт.
   *
   * Окончательную легальность проверяет chess.js после ответа Maia3:
   * если ход невозможен, processPlayerMove вернёт false и предход
   * будет снят.
   */
  const setPremoveMove = useCallback((next) => {
    premoveRef.current = next;
    setPremove(next);
  }, []);

  const clearPremove = useCallback(() => {
    premoveRef.current = null;
    setPremove(null);
  }, []);

  const isPremoveGeometryLegal = useCallback(
    (from, to) => {
      if (!from || !to || from === to) return false;

      const piece = game.get(from);

      if (!piece || piece.color !== playerColor) return false;

      /*
       * Короля нельзя «съесть» ни в каком предходе: такая клетка
       * не может быть целью нормального хода.
       */
      const targetPiece = game.get(to);
      if (targetPiece?.type === "k") return false;

      const dx = to.charCodeAt(0) - from.charCodeAt(0);
      const dy = Number(to[1]) - Number(from[1]);
      const absX = Math.abs(dx);
      const absY = Math.abs(dy);

      switch (piece.type) {
        case "p": {
          const direction = piece.color === "w" ? 1 : -1;
          const startRank = piece.color === "w" ? "2" : "7";

          if (dx === 0 && dy === direction) return true;

          if (
            dx === 0 &&
            dy === 2 * direction &&
            from[1] === startRank
          ) {
            return true;
          }

          return absX === 1 && dy === direction;
        }
        case "n":
          return (
            (absX === 1 && absY === 2) ||
            (absX === 2 && absY === 1)
          );
        case "b":
          return absX === absY && absX > 0;
        case "r":
          return (dx === 0 || dy === 0) && absX + absY > 0;
        case "q":
          return (
            (dx === 0 || dy === 0 || absX === absY) &&
            absX + absY > 0
          );
        case "k": {
          if (absX <= 1 && absY <= 1 && absX + absY > 0) {
            return true;
          }

          /*
           * Рокировка: только с начальной клетки короля и только
           * при сохранённом праве на неё. Саму возможность рокировки
           * (пути, шах) окончательно проверит chess.js.
           */
          if (absY !== 0 || absX !== 2) return false;

          const rank = piece.color === "w" ? "1" : "8";
          if (from !== `e${rank}`) return false;

          const kingSide = to === `g${rank}`;
          const queenSide = to === `c${rank}`;

          if (!kingSide && !queenSide) return false;

          const castling =
            game.fen().split(" ")[2] || "-";
          const right =
            piece.color === "w"
              ? kingSide
                ? "K"
                : "Q"
              : kingSide
                ? "k"
                : "q";

          return castling.includes(right);
        }
        default:
          return false;
      }
    },
    [game, playerColor],
  );

  const isPremoveKingDestinationSafe = useCallback((from, to) => {
    const piece = game.get(from);
    if (!piece || piece.type !== "k") return true;
    const fenParts = game.fen().split(" ");
    fenParts[1] = piece.color;
    const probe = new Chess(fenParts.join(" "));
    const move = probe.move({ from, to, promotion: "q" });
    if (!move) return false;
    return !probe.isAttacked(to, piece.color === "w" ? "b" : "w");
  }, [game]);

  /*
   * Все клетки, куда геометрически может пойти выбранная фигура.
   * Используется для подсветки кликового предхода.
   */
  const getPremoveTargets = useCallback(
    (from) => {
      const targets = [];

      for (let file = 0; file < 8; file += 1) {
        for (let rank = 1; rank <= 8; rank += 1) {
          const to = "abcdefgh"[file] + rank;
          const targetPiece = game.get(to);

          /*
           * Клик по своей фигуре - это выбор другой фигуры,
           * а не взятие. Кольцо на такой клетке только путало бы;
           * перебой мышью всё равно ставится перетаскиванием.
           */
          if (targetPiece?.color === playerColor) continue;

          if (isPremoveGeometryLegal(from, to) && isPremoveKingDestinationSafe(from, to)) {
            targets.push(to);
          }
        }
      }

      return targets;
    },
    [game, playerColor, isPremoveGeometryLegal, isPremoveKingDestinationSafe],
  );

  useEffect(() => {
    if (typeof onStateChange === "function") {
      onStateChange((prev) => ({
        ...prev,
        boardFlipped,
      }));
    }
  }, [boardFlipped, onStateChange]);

  /*
   * Фиксация уровня Maia3 тоже живёт в общем состоянии страницы:
   * чипы уровней отрисовываются в левой колонке, вне доски.
   */
  useEffect(() => {
    if (typeof onStateChange === "function") {
      onStateChange((prev) => ({
        ...prev,
        levelLocked,
      }));
    }
  }, [levelLocked, onStateChange]);

  useEffect(() => {
    if (!boardBoxRef.current) return;

    const el = boardBoxRef.current;
    const wrapper = el.closest(".board-wrapper");
    const mainEl = document.querySelector(".main-area");
    /*
     * Переключатель соперника стоит в колонке доски над карточкой.
     * Колонки истории и чата начинаются от верха .main-area, поэтому
     * в их высоту должен входить и этот блок - иначе низы разъедутся
     * с низом доски.
     */
    const pickerEl = findBoardPicker(wrapper?.closest(".board-stage"));

    const report = () => {
      if (typeof onStateChange === "function") {
        onStateChange((prev) => ({
          ...prev,
          boardHeight: el.offsetHeight,
        }));
      }

      /*
       * История и чат должны быть той же высоты, что и карточка доски.
       * Высота карточки зависит от размера доски и внутренних панелей,
       * поэтому передаём её в CSS через переменную, а не дублируем
       * в правилах.
       */
      if (mainEl && wrapper) {
        const wrapperRect = wrapper.getBoundingClientRect();
        const pickerOffset = pickerEl
          ? Math.max(
              0,
              Math.round(wrapperRect.top - pickerEl.getBoundingClientRect().top),
            )
          : 0;
        mainEl.style.setProperty(
          "--play-panel-height",
          `${Math.round(wrapperRect.height) + pickerOffset}px`,
        );
      }
    };

    report();

    const ro = new ResizeObserver(report);
    ro.observe(el);
    if (wrapper) ro.observe(wrapper);
    if (pickerEl) ro.observe(pickerEl);

    return () => ro.disconnect();
  }, [onStateChange]);

  /*
   * Размер доски.
   */
  const updateBoardSize = useCallback(() => {
    const isMobile = window.matchMedia("(max-width: 760px)").matches;
    const isStacked = window.matchMedia("(max-width: 1450px)").matches;
    /*
     * Должно совпадать с media-query в style.css: на широком экране
     * высота игрового блока ограничена раскладкой, и его clientHeight
     * остаётся доступной высотой для доски.
     * В остальных случаях страница прокручивается, и высоту берём
     * от скролл-контейнера.
     */
    const isFixedPageHeight =
      !isStacked && window.matchMedia("(min-height: 620px)").matches;

    /*
     * Ширину берём у самой колонки доски, а не вычитаем чат из окна.
     * Колонка забирает всё место, оставшееся от истории, шкалы и чата,
     * и её ширина не зависит от размера доски (flex-basis: 0 в CSS).
     * Поэтому первый замер сразу совпадает с итоговой раскладкой и доска
     * не ждёт, пока чат свернут и развернут.
     */
    const boardChromeW = isMobile ? 22 : 66; // карточка (22 mobile / 38 desktop) + паддинги колонки
    const mainEl = document.querySelector(".main-area");
    const boardSectionEl = document.querySelector(".board-section");
    const boardStageEl = document.querySelector(".board-stage");
    const chatEl = document.querySelector(".chat-section");
    const containerW = mainEl?.clientWidth || window.innerWidth;

    /*
     * Пока чат едет, его текущая ширина ещё не итоговая. Целевую ширину
     * пишет ChatPanel в data-атрибут, а разницу переносим на колонку
     * доски: так доска сразу получает финальный размер и плавно
     * переезжает вместе с чатом, без скачка в конце анимации.
     */
    let chatTargetW = chatEl ? chatEl.getBoundingClientRect().width : 0;
    if (chatEl?.classList.contains("chat-section--sliding")) {
      const targetW = parseFloat(chatEl.dataset.chatTargetWidth);
      if (targetW > 0) {
        chatTargetW = targetW;
      }
    }

    const sizingArea = isStacked ? boardSectionEl : boardStageEl;
    const sectionW = sizingArea
      ? sizingArea.clientWidth +
        (chatEl ? chatEl.getBoundingClientRect().width - chatTargetW : 0)
      : containerW;
    const evalAndGapW = isStacked ? 0 : 38 + 12;
    const availW = isStacked
      ? containerW - boardChromeW
      : sectionW - boardChromeW - evalAndGapW;

    /*
     * Высота - замером живых элементов, а не гаданием по window.
     * На десктопе высота .main-area задаётся общей строкой панелей,
     * где чат имеет верхний предел (см. style.css). Поэтому clientHeight
     * без нижнего padding отражает доступное место доски и не меняется
     * из-за увеличенного viewport по высоте.
     *
     * Когда страница прокручивается (stacked-раскладка или низкое
     * окно), оставляем прежний запас в 22px от скролл-контейнера.
     *
     * Из доступной высоты вычитаем всё, что лежит в карточке доски
     * кроме самой доски: верхнюю панель, кнопки, ФЕН-панель, паддинги
     * и рамку. Именно замером, потому что их высота зависит от темы и
     * дополнительных элементов вокруг поля.
     *
     * Через scrollHeight, а не offsetHeight: когда содержимого больше,
     * чем места, карточка сжимается по высоте колонки и offsetHeight
     * перестаёт отражать реальную высоту содержимого.
     */
    const boardBox = boardBoxRef.current;
    const boardSection = boardBox
      ? boardBox.closest(".board-section")
      : null;

    /*
     * Карточка доски и строка кнопок - соседние элементы внутри
     * .board-section, поэтому хром считаем по всей секции: так высота
     * кнопок под рамкой тоже вычитается из доступного места и доска
     * не вылезает за экран.
     */
    const measuredChrome =
      boardSection && boardBox
        ? boardSection.getBoundingClientRect().height -
          boardBox.getBoundingClientRect().height
        : 0;

    // Минимум - панель противника + строка кнопок + рамка с паддингами,
    // когда доска ещё не разложена.
    const chromeH = measuredChrome > 0 ? measuredChrome : 150;
    const pageViewport = mainEl?.parentElement;

    /*
     * В колонке доски над строкой «шкала + доска» стоит переключатель
     * соперника. В хром .board-section он не входит, но высоту
     * .main-area тоже занимает: вычитаем его блок (высоту вместе с
     * зазором до доски), иначе строка кнопок уезжает под футер.
     */
    const pickerEl = findBoardPicker(boardStageEl);
    const pickerBlockH =
      pickerEl && boardSectionEl
        ? Math.max(
            0,
            Math.round(
              boardSectionEl.getBoundingClientRect().top -
                pickerEl.getBoundingClientRect().top,
            ),
          )
        : 0;

    /*
     * На десктопе при фиксированной высоте .main-area уже занимает
     * ровно доступное место, поэтому берём его фактическую высоту.
     * Когда страница прокручивается, оставляем прежний расчёт
     * от скролл-контейнера.
     */
    let availableHeight;
    if (isFixedPageHeight && mainEl) {
      const mainStyle = window.getComputedStyle(mainEl);
      availableHeight =
        mainEl.clientHeight -
        (parseFloat(mainStyle.paddingBottom) || 0) -
        pickerBlockH;
    } else {
      const viewportH = pageViewport
        ? pageViewport.clientHeight - 22
        : (mainEl?.clientHeight || window.innerHeight) - 12;
      /*
       * На широком экране (низкое окно со страховочной прокруткой)
       * переключатель всё равно живёт в колонке доски и занимает
       * высоту вьюпорта: без этой поправки доска получалась на ~120px
       * выше нужного и на границе 620px скакала. В одноколоночной
       * раскладке (≤1450px) переключатель - отдельная строка сетки,
       * там оставляем прежний запас в 22px.
       */
      availableHeight = isStacked ? viewportH : viewportH - pickerBlockH;
    }
    const availH = availableHeight - chromeH;

    const size = Math.round(Math.min(availW, availH));

    const maxBoardWidth = isMobile ? 720 : isStacked ? 860 : 1150;
    setBoardWidth(Math.max(isMobile ? 240 : 260, Math.min(size, maxBoardWidth)));
  }, []);

  useEffect(() => {
    updateBoardSize();

    window.addEventListener("resize", updateBoardSize);

    /*
     * Топбар, футер, подгрузка шрифтов и анимация чата меняют ширину
     * или высоту колонки уже после первого замера - пересчитываем по
     * изменению .main-area и самой колонки доски. Петли нет: ширина
     * колонки задана флексом и от размера доски не зависит.
     */
    const mainEl = document.querySelector(".main-area");
    const boardSectionEl = document.querySelector(".board-section");
    const boardStageEl = document.querySelector(".board-stage");
    let observer;

    if (mainEl && typeof ResizeObserver !== "undefined") {
      observer = new ResizeObserver(() => {
        /*
         * Пока чат анимируется, колонка пересчитывается каждый кадр,
         * и замеры в этот момент врут. Окончательный размер посчитает
         * таймер ниже, когда анимация закончится.
         */
        if (document.querySelector(".chat-section--sliding")) {
          return;
        }

        updateBoardSize();
      });
      observer.observe(mainEl);
      if (boardStageEl) observer.observe(boardStageEl);
      if (boardSectionEl) observer.observe(boardSectionEl);
    }

    // Чат едет 340 мс; после этого раскладка устоялась.
    const settleTimer = window.setTimeout(updateBoardSize, 380);

    return () => {
      window.removeEventListener("resize", updateBoardSize);
      window.clearTimeout(settleTimer);

      if (observer) {
        observer.disconnect();
      }
    };
  }, [updateBoardSize, chatCollapsed]);

  const updateStatus = useCallback(() => {
    const g = gameRef.current;
    setTurn(g.turn());
  }, []);

  /*
   * Автосохранение завершённой партии: как только на доске
   * мат / пат / ничья, отправляем всю партию в /api/game/finish -
   * бэкенд в фоне классифицирует ходы через Stockfish и
   * сохраняет games + game_moves.
   */
  const finishSentRef = useRef(false);

  /*
   * Показать карточку итога сразу после хода. Раньше карточка зависела
   * только от эффекта на moveHistory: если эффект по какой-то причине
   * не срабатывал, партия визуально «не заканчивалась». Теперь состояние
   * выставляется прямо в момент хода, а эффект ниже отвечает только
   * за отправку партии на сервер.
   */
  const showGameOverCard = useCallback(() => {
    const g = gameRef.current;

    if (!g || !g.isGameOver()) return;

    /*
     * Признак закрытия карточки здесь НЕ сбрасываем: иначе она снова
     * всплывала бы над доской, когда при разборе листаешь до последнего
     * хода. Новую партию и так открывает handleNewGame.
     */
    setGameResult((current) => current ?? describeGameOver(g, playerColor));
  }, [playerColor]);

  useEffect(() => {
    if (!moveHistory || moveHistory.length === 0) {
      finishSentRef.current = false;
      return;
    }

    const g = gameRef.current;

    if (!g || !g.isGameOver()) return;

    // Карточку показываем независимо от того, отправлена ли партия.
    showGameOverCard();

    if (finishSentRef.current) return;

    /*
     * Итог этой партии считаем обработанным: отправка на сервер идёт
     * один раз, чтобы повторный рендер не создал дубль партии.
     */
    finishSentRef.current = true;

    if (g.isCheckmate() && g.turn() !== playerColor && typeof onStateChange === "function") {
      onStateChange((prev) => ({
        ...prev,
        maiaVictory: {
          id: `${gameGenRef.current}-${Date.now()}`,
          elo: gameLevelRef.current ?? elo,
          userId: getCurrentUserId(),
        },
      }));
    }

    let result = "*";
    let status = "game_over";

    if (g.isCheckmate()) {
      status = "checkmate";
      result = g.turn() === "w" ? "0-1" : "1-0";
    } else if (g.isStalemate()) {
      status = "stalemate";
      result = "1/2-1/2";
    } else {
      status = "draw";
      result = "1/2-1/2";
    }

    /*
     * Партию отправляем, только если ходы разворачиваются из начальной
     * позиции: после загрузки FEN история начинается с середины и
     * повтор собрать нельзя.
     */
    const uciMoves = toUciMoves(moveHistory, startFenRef.current);

    if (uciMoves.length === 0 || uciMoves.length !== moveHistory.length) return;

    const archiveId = `${Date.now()}-${gameGenRef.current}`;
    saveLocalBotGame({
      id: archiveId,
      userId: getCurrentUserId(),
      pgn: g.pgn(),
      playedAt: new Date().toISOString(),
      playerColor,
      elo: gameLevelRef.current ?? elo,
      result,
    });
    setReviewArchiveId(archiveId);

    const finishGeneration = gameGenRef.current;
    finishGame({
      moves: uciMoves,
      elo: gameLevelRef.current ?? elo,
      engine: "maia3",
      result,
      status,
      playerColor,
      gameUid: gameUidRef.current,
      startFen: startFenRef.current === START_POSITION ? null : startFenRef.current,
    }).then((data) => {
      if (finishGeneration === gameGenRef.current) setCoinChange(Number(data.gigacoins_earned || 0));
    }).catch(() => {
      if (finishGeneration === gameGenRef.current) setCoinChange("unavailable");
    });
  }, [moveHistory, fen, elo, playerColor, onStateChange, showGameOverCard]);

  /*
   * Добровольная сдача партии.
   *
   * chess.js не считает сдачу шахматным окончанием позиции, поэтому
   * результат фиксируем отдельно: останавливаем взаимодействие с доской,
   * инвалидируем отложенный/текущий запрос Maia и вручную отправляем
   * /api/game/finish со статусом "resigned".
   */
  /*
   * Просрочка на часах. Сдаваться серверу не нужно отдельным статусом:
   * "timeout" проверяется по реплею так же, как "resigned", а победа по
   * таймауту не даёт монет - для этого серверу достаточно статуса.
   */
  const handleFlagFall = useCallback(
    (side) => {
      if (finishSentRef.current || gameResult) return;
      finishSentRef.current = true;

      const playerLost = side === "player";
      const result = playerLost
        ? (playerColor === "w" ? "0-1" : "1-0")
        : (playerColor === "w" ? "1-0" : "0-1");
      const uciMoves = toUciMoves(moveHistory);
      if (uciMoves.length === 0 || uciMoves.length !== moveHistory.length) return;

      finishGame({
        moves: uciMoves,
        elo: gameLevelRef.current ?? elo,
        engine: "maia3",
        result,
        status: "timeout",
        playerColor,
        gameUid: gameUidRef.current,
        startFen: startFenRef.current === START_POSITION ? null : startFenRef.current,
      })
        .then((data) => setCoinChange(Number(data.gigacoins_earned || 0)))
        .catch(() => setCoinChange("unavailable"));

      setGameResult({
        outcome: playerLost ? "loss" : "win",
        reason: playerLost ? "Время вышло" : "У Maia3 упал флаг",
      });
    },
    [gameResult, playerColor, moveHistory, elo],
  );

  /*
   * Просрочку обрабатывает доска (у неё партия и серверная отправка),
   * часы только сообщают о нуле: регистрируем обработчик в сторе.
   */
  useEffect(() => {
    clock?.setFlagHandler(handleFlagFall);
  }, [clock, handleFlagFall]);

  /*
   * Пауза часов по причинам: итог партии, просмотр истории и уход со
   * страницы. Причина снимается - отсчёт продолжается сам, поэтому
   * после возврата из просмотра ходов часы снова идут.
   */
  useEffect(() => {
    if (gameResult) clock?.suspend("game");
  }, [gameResult, clock]);

  useEffect(() => {
    if (isViewMode) clock?.suspend("view");
    else clock?.resume("view");
  }, [isViewMode, clock]);

  useEffect(() => {
    if (!active) clock?.suspend("inactive");
    else clock?.resume("inactive");
  }, [active, clock]);

  const handleResign = useCallback(() => {
    if (!canResign) return;
    setResignConfirmOpen(false);

    gameGenRef.current += 1;
    finishSentRef.current = true;

    clearPremove();
    setIsAiThinking(false);
    setMaiaError("");
    setDragFrom(null);
    setSelectedSquare(null);
    setLegalMovesForSelected([]);
    setPendingPromotion(null);
    setStockfishArrow(null);
    setMaiaArrow(null);
    setIsComparing(false);

    setReview(null);
    setReviewError("");
    setReviewLoading(false);
    setReviewArchiveId(null);

    setGameResult({
      outcome: "loss",
      reason: "Вы сдались — победа Maia3",
    });
    setResultCardDismissed(false);

    const result = playerColor === "w" ? "0-1" : "1-0";
    const uciMoves = toUciMoves(moveHistory, startFenRef.current);

    if (uciMoves.length === 0 || uciMoves.length !== moveHistory.length) {
      return;
    }

    const archiveId = `${Date.now()}-${gameGenRef.current}`;
    const resignGeneration = gameGenRef.current;
    saveLocalBotGame({
      id: archiveId,
      userId: getCurrentUserId(),
      pgn: game.pgn(),
      playedAt: new Date().toISOString(),
      playerColor,
      elo: gameLevelRef.current ?? elo,
      result,
    });
    setReviewArchiveId(archiveId);

    finishGame({
      moves: uciMoves,
      elo: gameLevelRef.current ?? elo,
      engine: "maia3",
      result,
      status: "resigned",
      playerColor,
      gameUid: gameUidRef.current,
      startFen: startFenRef.current === START_POSITION ? null : startFenRef.current,
    }).then((data) => {
      if (resignGeneration === gameGenRef.current) setCoinChange(Number(data.gigacoins_earned || 0));
    }).catch(() => {
      if (resignGeneration === gameGenRef.current) {
        setCoinChange("unavailable");
        setReviewError("Вы сдались. Партия сохранена на этом устройстве, но не отправлена на сервер.");
      }
    });
  }, [
    canResign,
    clearPremove,
    elo,
    game,
    moveHistory,
    playerColor,
  ]);

  /*
   * Разбор партии по кнопке в итоговой карточке. Считает сервер:
   * Stockfish проходится по ходам игрока и возвращает точность,
   * звёзды и счётчики удачных/плохих ходов.
   */
  const handleReviewGame = useCallback(() => {
    if (reviewLoading) return;

    const uciMoves = toUciMoves(moveHistory, startFenRef.current);

    if (uciMoves.length === 0) {
      setReviewError("Партию, начатую с загруженной позиции, разобрать нельзя");
      return;
    }

    setReviewError("");
    setReviewLoading(true);

    /*
     * Разбор обычно занимает ~24 секунды (у очень длинных партий дольше).
     * Если за это время начали новую партию или загрузили FEN, ответ уже
     * не про текущую партию: сверяем номер поколения и молча выбрасываем его.
     */
    const gen = gameGenRef.current;

    reviewGame(uciMoves, playerColor, startFenRef.current === START_POSITION ? null : startFenRef.current)
      .then((data) => {
        if (gen === gameGenRef.current) {
          resetForReviewRef.current = true;
          setReview(data);
        }
      })
      .catch((error) => {
        if (gen !== gameGenRef.current) return;

        const detail = error?.response?.data?.detail;
        setReviewError(
          typeof detail === "string" && detail
            ? detail
            : "Не удалось разобрать партию, попробуйте ещё раз",
        );
      })
      .finally(() => {
        if (gen === gameGenRef.current) {
          setReviewLoading(false);
        }
      });
  }, [moveHistory, playerColor, reviewLoading]);

  /*
   * Кнопка под доской. Открывает карточку итога и сразу запускает разбор,
   * если он ещё не готов: карточку можно случайно закрыть кликом по фону,
   * и раньше вместе с ней пропадала единственная кнопка разбора.
   */
  const openReviewCard = useCallback(() => {
    setResultCardDismissed(false);
    if (!review && !reviewLoading) {
      handleReviewGame();
    }
  }, [review, reviewLoading, handleReviewGame]);

  /*
   * Пересчитываем FEN позиции по истории SAN.
   */
  const getFenForIndex = useCallback(
    (index) => {
      const START_FEN =
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

      if (index === -1) return START_FEN;

      const tempGame = new Chess();

      for (let i = 0; i <= index; i++) {
        if (moveHistory[i]) {
          tempGame.move(moveHistory[i]);
        }
      }

      return tempGame.fen();
    },
    [moveHistory],
  );

  /*
   * Добавление хода в историю.
   */
  const buildMoveHistory = useCallback(
    (newMoveSan) => {
      setMoveHistory((prev) => {
        const safePrev = prev || [];

        const validHistory =
          viewIndex === -1
            ? safePrev
            : safePrev.slice(0, viewIndex + 1);

        return [...validHistory, newMoveSan];
      });
    },
    [viewIndex],
  );

  /*
   * Снимок позиции.
   */
  const takeSnapshot = useCallback(() => {
    setPositionSnapshots((prev) => {
      const safePrev = prev || [];

      const validSnapshots =
        viewIndex === -1
          ? safePrev
          : safePrev.slice(0, viewIndex + 2);

      return [...validSnapshots, game.fen()];
    });

    setViewIndex(-1);
    setIsViewMode(false);
  }, [viewIndex, game]);

  /*
   * Навигация по истории партии.
   */
  /*
   * Оценка просматриваемой позиции из разбора. Разбор приходит
   * с оценкой после каждого полухода, поэтому при листании партии
   * шкала показывает ту же цифру, что и подпись хода в истории,
   * и не ходит в движок заново.
   */
  const applyReviewEval = useCallback(
    (index) => {
      if (!review || !Array.isArray(review.plies)) return;

      if (index < 0) {
        setEvalScore({ type: "cp", value: 0 });
        return;
      }

      const ply = review.plies[index];

      if (!ply) return;

      if (ply.mate != null) {
        setEvalScore({ type: "mate", value: ply.mate });
        return;
      }

      if (ply.eval_cp != null) {
        setEvalScore({ type: "cp", value: Math.round(ply.eval_cp) });
      }
    },
    [review],
  );

  /*
   * Показ позиции после хода с индексом index (-1 - начальная).
   * Единая точка входа и для клика по ходу в истории, и для стрелок:
   * доска, подсветка последнего хода, оценка из разбора и режим
   * просмотра меняются вместе.
   */
  const startFenRef = useRef(START_POSITION);
  const viewIndexRef = useRef(-1);
  const isViewModeRef = useRef(false);
  const setView = useCallback((index) => {
    const live = index < 0;
    viewIndexRef.current = live ? -1 : index;
    isViewModeRef.current = !live;
    setViewIndex(live ? -1 : index);
    setIsViewMode(!live);
  }, []);

  const showPosition = useCallback(
    (index) => {
      const history = moveHistory;

      const replay = new Chess(startFenRef.current);
      let from = null;
      let to = null;

      for (let i = 0; i <= index; i++) {
        if (!history[i]) continue;

        try {
          const played = replay.move(history[i]);

          if (played) {
            from = played.from;
            to = played.to;
          }
        } catch {
          break;
        }
      }

      const nextFen = replay.fen();

      setFen(nextFen);
      setLastMove(from && to ? { from, to } : null);
      setSelectedSquare(null);
      setLegalMovesForSelected([]);
      /*
       * Позиция на доске сменилась - отложенный выбор превращения
       * относился к другой позиции и применился бы к просматриваемой.
       */
      setPendingPromotion(null);
      applyReviewEval(index);

      setStockfishArrow(null);
      setMaiaArrow(null);

      if (index >= history.length - 1) {
        setView(-1);
      } else {
        setView(index);

        /*
         * Игрок отматывает партию назад, чтобы её пересмотреть: плашки
         * «итог партии» и «За кого играем?» закрываем, иначе они
         * закрывают доску и мешают смотреть ходы. Итог при этом
         * сохраняется - кнопка «Разобрать партию» остаётся доступной.
         */
        setResultCardDismissed(true);
        setSidePickerOpen(false);
      }
    },
    [moveHistory, applyReviewEval, setView],
  );

  /*
   * Разбор пришёл: показываем доску в начальной позиции, чтобы листать
   * партию с первого хода. Раньше доска оставалась на финальной позиции,
   * и разбор начинался с конца.
   */
  useEffect(() => {
    if (!review || !resetForReviewRef.current) return;

    resetForReviewRef.current = false;
    showPosition(-1);
  }, [review, showPosition]);

  /*
   * «Разбор по ходам»: закрываем карточку итога и всегда возвращаемся
   * к началу партии - даже если разбор был открыт повторно с середины.
   */
  const openReviewMoves = useCallback(() => {
    setResultCardDismissed(true);
    if (review) {
      showPosition(-1);
    }
  }, [review, showPosition]);

  const onNavigate = useCallback(
    (direction) => {
      /*
       * Явный переход по истории важнее предложения новой игры:
       * если меню выбора стороны открыто, закрываем его и продолжаем
       * навигацию, чтобы можно было пересмотреть партию.
       */
      if (sidePickerOpen) setSidePickerOpen(false);

      /*
       * Переход по истории меняет позицию на доске. Предход,
       * поставленный к текущей партии, к просматриваемому кадру
       * отношения не имеет.
       */
      clearPremove();
      setSelectedSquare(null);
      setLegalMovesForSelected([]);

      const history = moveHistory;

      if (history.length === 0) return;

      if (typeof direction === "number") {
        showPosition(direction);
        return;
      }

        let currentIndex = isViewModeRef.current
          ? viewIndexRef.current
          : history.length - 1;

      if (direction === "first") {
        currentIndex = -1;
      } else if (direction === "prev") {
        currentIndex = Math.max(-1, currentIndex - 1);
      } else if (direction === "next") {
        currentIndex = Math.min(
          history.length - 1,
          currentIndex + 1,
        );
      } else if (direction === "last") {
        currentIndex = history.length - 1;
      }

      showPosition(currentIndex);
    },
    [
      moveHistory,
      isViewMode,
      viewIndex,
      sidePickerOpen,
      clearPremove,
      showPosition,
    ],
  );

  /*
   * Листание партии стрелками, как на Lichess. Включается после
   * завершения партии или при открытом меню выбора стороны, если ходы
   * уже есть (иначе перехватывало бы прокрутку во время игры и гасило
   * стартовое меню), и не трогает поля ввода - прежде всего поле чата.
   */
  useEffect(() => {
    if (!active || (!gameResult && !(sidePickerOpen && moveHistory.length > 0))) {
      return undefined;
    }

    const onKeyDown = (event) => {
      if (event.altKey || event.ctrlKey || event.metaKey) return;

      const target = event.target;

      if (
        target &&
        (target.isContentEditable ||
          ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName))
      ) {
        return;
      }

      if (event.key === "ArrowLeft") {
        event.preventDefault();
        onNavigate("prev");
      } else if (event.key === "ArrowRight") {
        event.preventDefault();
        onNavigate("next");
      } else if (event.key === "Home") {
        event.preventDefault();
        onNavigate("first");
      } else if (event.key === "End") {
        event.preventDefault();
        onNavigate("last");
      }
    };

    window.addEventListener("keydown", onKeyDown);

    return () => window.removeEventListener("keydown", onKeyDown);
  }, [active, gameResult, sidePickerOpen, moveHistory.length, onNavigate]);

  /*
   * Новая игра.
   */
  const handleNewGame = useCallback((color = playerColor) => {
    clearPremove();
    game.reset();

    /*
     * Новая партия - новый серверный счётчик подсказок: подсказки
     * прошлой партии не должны обнулять зачёт этой.
     */
    newGameUid();

    /*
     * Новая партия - часы с нуля, идут с первого хода. Сторону
     * передаём параметром: setPlayerColor и вызов идут в одном
     * обработчике, и playerColor ещё старый.
     */
    clock?.reset(color === "w" ? "player" : "ai");

    const startFen = game.fen();
    startFenRef.current = startFen;

    /*
     * Партия начата заново: отложенный ответ движка больше не применять,
     * а доску пересоздать - иначе react-chessboard может оставить
     * на ней прежнюю позицию.
     */
    gameGenRef.current += 1;
    setBoardKey((key) => key + 1);

    setFen(startFen);
    setMoveHistory([]);
    setPlayerMovesPlayed(0);
    setPositionImported(false);
    setGameResult(null);
    setCoinChange(null);
    setReviewArchiveId(null);
    setResultCardDismissed(false);
    setPositionSnapshots([startFen]);

    setViewIndex(-1);
    setIsViewMode(false);

    setLastMove(null);
    setSelectedSquare(null);
    setLegalMovesForSelected([]);
    setPendingPromotion(null);

    setIsAiThinking(false);
    setMaiaError("");
    setIsComparing(false);

    setEvalScore(null);

    setReview(null);
    setReviewError("");
    setReviewLoading(false);

    setStockfishArrow(null);
    setMaiaArrow(null);

    fetchEval(startFen)
      .then((data) => {
        if (data.evaluation) {
          setEvalScore(data.evaluation);
        }
      })
      .catch(() => {});

    if (typeof onStateChange === "function") {
      onStateChange((prev) => ({
        ...prev,
        fen: startFen,
        moveHistory: [],
        positionSnapshots: [startFen],
        viewIndex: -1,
        turn: "w",
        evalScore: null,
        isComparing: false,
      }));
    }
  }, [game, onStateChange, clearPremove, newGameUid, clock, playerColor]);

  /*
   * Ход Maia3.
   *
   * Здесь Maia3 выступает именно как соперник.
   *
   * Объявлено выше handleChooseSide: тот передаёт makeAiMove в свои
   * зависимости, а обращение к const до объявления - ошибка TDZ, из-за
   * которой страница /play падала серым экраном.
   */
  const makeAiMove = useCallback(async () => {
    if (game.isGameOver() || game.isDraw()) return;

    /*
     * Номер партии на момент вызова: после ответа движка сверяем -
     * если партия успела смениться, ход применять нельзя.
     */
    const gen = gameGenRef.current;

    /*
     * Флаг успешного хода: инкремент и передача часов - только если ход
     * действительно сделан (при ошибке движка очередь не меняется).
     */
    let botMoved = false;

    setIsAiThinking(true);
    setMaiaError("");

    /*
     * Пока Maia делает ход, старые стрелки сравнения убираем.
     */
    setStockfishArrow(null);
    setMaiaArrow(null);

    try {
      /*
       * Историю берём из живого объекта партии, а не из состояния React.
       *
       * moveHistory обновляется через setState, и в момент вызова
       * замыкание держит значение с прошлого рендера - без только что
       * сыгранного хода. Сервер получал историю, которая не сходилась
       * с присланным FEN, писал "History FEN mismatch" и работал только
       * с текущей позицией. Maia3 запущена с --use-uci-history и без
       * истории играет вслепую: не видит, что было в партии, и её
       * уровень резко падает.
       */
      const uciMoves = toUciMoves(game.history(), startFenRef.current);

      const data = await fetchMaiaMove(
        game.fen(),
        elo,
        uciMoves,
      );

      /*
       * Пока движок думал, могли начать новую партию или загрузить
       * другой FEN - тогда этот ход уже не для текущей позиции.
       */
      if (gen !== gameGenRef.current) return;

      if (data.error) {
        // Хода соперника не будет - ждать предходу нечего.
        clearPremove();
        setMaiaError(data.error);
        return;
      }

      const move = game.move({
        from: data.from,
        to: data.to,
        promotion: "q",
      });

      if (!move) {
        clearPremove();
        setMaiaError("Maia3 вернула нелегальный ход. Позиция не изменена.");
        return;
      }

      if (move) {
        botMoved = true;
        const currentFen = game.fen();

        setFen(currentFen);

        setLastMove({
          from: data.from,
          to: data.to,
        });

        buildMoveHistory(move.san);
        takeSnapshot();
        updateStatus();
        showGameOverCard();

        /*
         * Позиция сменилась - подсветка выбора и псевдолегальные
         * клетки от старой позиции больше не актуальны.
         */
        setSelectedSquare(null);
        setLegalMovesForSelected([]);

        playMoveSound();

        /*
         * Ход AI меняет позицию, поэтому оценку движка запрашиваем
         * заново: иначе шкала отставала бы на полхода (показывала
         * позицию сразу после хода игрока).
         */
        fetchEvalForPosition(currentFen);

        if (typeof onStateChange === "function") {
          onStateChange((prev) => ({
            ...prev,
            fen: currentFen,
            moveHistory: [
              ...(prev.moveHistory || []),
              move.san,
            ],
            positionSnapshots: [
              ...(prev.positionSnapshots || []),
              currentFen,
            ],
            viewIndex: -1,
            turn: game.turn(),
          }));
        }
      }
    } catch (err) {
      console.error("Maia3 ошибка:", err);
      const detail = err?.response?.data?.detail;
      if (gen === gameGenRef.current) {
        clearPremove();
        if (typeof detail === "string") {
          setMaiaError(detail);
        } else if (err?.code === "ECONNABORTED") {
          setMaiaError(
            "Maia3 не ответила вовремя. Движок перезапущен - " +
              "нажмите «Повторить», ход будет сделан.",
          );
        } else {
          setMaiaError("Maia3 сейчас недоступна. Ход не был выполнен.");
        }
      }
    } finally {
      if (gen === gameGenRef.current) {
        setIsAiThinking(false);
        /* Ход соперника вернул очередь игроку: инкремент и передача часов. */
        if (botMoved && !game.isGameOver()) clock?.onMove("ai");
      }
    }
  }, [
    game,
    elo,
    buildMoveHistory,
    takeSnapshot,
    updateStatus,
    onStateChange,
    clearPremove,
    fetchEvalForPosition,
    showGameOverCard,
    clock,
  ]);

  /*
   * Выбор стороны в меню при входе на страницу: доска разворачивается
   * так, чтобы игрок был внизу, и партия начинается заново. Если выбраны
   * чёрные, первый ход сделает Maia3 (эффект ниже - по начальной позиции
   * с пустой историей).
   */
  const handleChooseSide = useCallback(
    async (color) => {
      /*
       * Позиция пришла из FEN: партию заново не начинаем, иначе
       * загруженная расстановка потеряется. Достаточно развернуть доску
       * и дать Maia ответить, если сейчас её очередь.
       */
      if (keepPositionOnSidePickRef.current) {
        keepPositionOnSidePickRef.current = false;
        setPlayerColor(color);
        setBoardFlipped(color === "b");
        setSidePickerOpen(false);
        /* Позиция из FEN: часы тоже на выбранную сторону. */
        clock?.reset(color === "w" ? "player" : "ai");
        if (game.turn() !== color) {
          const generation = gameGenRef.current;
          setTimeout(() => {
            if (generation === gameGenRef.current) makeAiMove();
          }, AI_MOVE_DELAY_MS);
        }
        return;
      }

      if (newGameSubmittingRef.current || isAiThinking) return;
      newGameSubmittingRef.current = true;
      setNewGameSubmitting(true);
      setNewGameError("");

      try {
        // Важно: сохраняем результат ДО сброса доски. Сервер уже умеет
        // проверять сдачу и списывать GigaCoin при status="resigned".
        const uciMoves = toUciMoves(moveHistory, startFenRef.current);
        const forfeit = buildNewGameForfeit({
          playerMovesPlayed,
          positionImported,
          gameFinished: Boolean(gameResult) || game.isGameOver(),
          finishAlreadySent: finishSentRef.current,
          sanMoveCount: moveHistory.length,
          uciMoves,
          playerColor, // сторона завершённой партии, НЕ только что выбранная
          elo: gameLevelRef.current ?? elo,
        });

        if (forfeit) {
          const response = await finishGame({
            ...forfeit,
            gameUid: gameUidRef.current,
            startFen: startFenRef.current === START_POSITION ? null : startFenRef.current,
          });
          if (response?.ok !== true) {
            throw new Error("Сервер не подтвердил завершение партии.");
          }
          finishSentRef.current = true;
          saveLocalBotGame({
            id: `${Date.now()}-${gameGenRef.current}-abandoned`,
            userId: getCurrentUserId(),
            pgn: game.pgn(),
            playedAt: new Date().toISOString(),
            playerColor,
            elo: forfeit.elo,
            result: forfeit.result,
          });
        }

        setPlayerColor(color);
        setBoardFlipped(color === "b");
        setSidePickerOpen(false);
        handleNewGame(color);
      } catch (error) {
        // При сетевой ошибке не начинаем новую игру: иначе поражение
        // может не попасть в историю и GigaCoin не будут списаны.
        setNewGameError(
          error?.response?.data?.detail || error?.message ||
            "Не удалось засчитать поражение. Повторите попытку.",
        );
      } finally {
        newGameSubmittingRef.current = false;
        setNewGameSubmitting(false);
      }
    },
    [handleNewGame, game, makeAiMove, isAiThinking, moveHistory, playerMovesPlayed,
      gameResult, playerColor, elo, positionImported, clock],
  );

  /*
   * «Новая игра» сначала спрашивает сторону: меню открывается и при
   * входе на страницу, и по кнопке. Карточку итога прячем, чтобы два
   * оверлея не накладывались друг на друга. Если игрок успел отмотать
   * партию назад, возвращаем доску к последнему ходу: под меню должна
   * быть актуальная позиция, а не случайный просмотренный кадр.
   */
  const openSidePicker = useCallback(() => {
    if (newGameSubmittingRef.current) return;
    onNavigate("last");
    setNewGameError("");
    // Сохраняем итог завершённой партии до реального старта следующей:
    // если пользователь отменит выбор стороны, результат не потеряется.
    setResultCardDismissed(true);
    setPendingPromotion(null);
    setSidePickerOpen(true);
  }, [onNavigate]);

  /*
   * Загрузка FEN.
   */
  const handleLoadFen = useCallback(
    (newFen) => {
      clearPremove();

      try {
        game.load(newFen);

        const validFen = game.fen();
        startFenRef.current = validFen;

        /*
         * Позиция загружена извне: отложенный ответ движка отменяем,
         * доску пересоздаём (см. boardKey).
         */
        gameGenRef.current += 1;
        setBoardKey((key) => key + 1);

        /* Загруженный FEN - тоже новая партия со своим счётчиком. */
        newGameUid();

        setFen(validFen);
        setMoveHistory([]);
        setPlayerMovesPlayed(0);
        setPositionImported(true);
        setGameResult(null);
        setCoinChange(null);
        setPositionSnapshots([validFen]);

        /* Загруженная позиция - новая партия: часы тоже с нуля. */
        clock?.reset(playerColor === "w" ? "player" : "ai");

        setView(-1);
        keepPositionOnSidePickRef.current = true;

        setLastMove(null);
        setSelectedSquare(null);
        setLegalMovesForSelected([]);
        setPendingPromotion(null);

        setIsAiThinking(false);
        setMaiaError("");
        setIsComparing(false);

        setEvalScore(null);

        setReview(null);
        setReviewError("");
        setReviewLoading(false);
        setSidePickerOpen(true);
        setResultCardDismissed(true);

        setStockfishArrow(null);
        setMaiaArrow(null);

        fetchEval(validFen)
          .then((data) => {
            if (data.evaluation) {
              setEvalScore(data.evaluation);
            }
          })
          .catch(() => {});

        if (typeof onStateChange === "function") {
          onStateChange((prev) => ({
            ...prev,
            fen: validFen,
            moveHistory: [],
            positionSnapshots: [validFen],
            viewIndex: -1,
            turn: game.turn(),
          }));
        }
        setSidePickerOpen(true);
        setResultCardDismissed(true);
        return true;
      } catch (error) {
        // Сообщение покажет меню «Позиция», откуда загружают FEN.
        console.error("Неверный FEN:", error);
        return false;
      }
    },
    [game, onStateChange, clearPremove, setView, clock, playerColor],
  );

  /*
   * ============================================================
   * СРАВНЕНИЕ STOCKFISH И MAIA3
   * ============================================================
   *
   * Именно эта функция используется кнопкой "Лучший ход".
   *
   * Backend:
   *
   * POST /api/compare-moves
   *
   * Возвращает:
   *
   * stockfish:
   *   move
   *   from
   *   to
   *   san
   *   evaluation
   *
   * maia3:
   *   move
   *   from
   *   to
   *   san
   *   elo
   *
   * После получения ответа рисуем ДВЕ стрелки.
   */
const fetchBestMove = useCallback(
  async (positionFen = game.fen()) => {
    if (isComparing) return;

    if (game.isGameOver()) {
      return;
    }

    setIsComparing(true);
    onStateChange((prev) => ({ ...prev, isComparing: true }));

    try {
      /*
       * ============================================================
       * ИСТОРИЯ ПАРТИИ В UCI
       * ============================================================
       *
       * moveHistory хранит SAN, например:
       *
       * e4
       * e5
       * Nf3
       *
       * Backend compare-moves ожидает историю в UCI:
       *
       * e2e4
       * e7e5
       * g1f3
       *
       * Историю берём из живого объекта партии: moveHistory в состоянии
       * React может отставать на ход, и тогда позиция на сервере не
       * сойдётся с присланным FEN.
       */
      const uciMoves = toUciMoves(game.history(), startFenRef.current);

      /*
       * ============================================================
       * STOCKFISH + MAIA3
       * ============================================================
       *
       * Получаем:
       *
       * Stockfish -> объективно лучший ход.
       * Maia3     -> человекоподобный ход для выбранного Elo.
       */
      const data = await fetchCompareMoves(
        positionFen,
        elo,
        uciMoves,
        ensureGameUid(),
      );

      if (!data || data.error) {
        console.warn(
          "[Compare] Ошибка:",
          data?.error,
        );

        setStockfishArrow(null);
        setMaiaArrow(null);

        return;
      }

      /*
       * Сервер вернул счётчик подсказок за эту партию: клиент доверяет
       * только ему. Когда лимит превышен, партия помечается «с
       * подсказками» и зачёт за победу над ботом не идёт - об этом
       * пишет карточка итога, отдельной плашки нет.
       */
      if (typeof data.hints_used === "number") {
        const limit = typeof data.hint_limit === "number" ? data.hint_limit : 3;
        const limited = data.hints_used > limit;
        setHintsUsed(data.hints_used);
        setHintLimit(limit);
        setHintsLimited(limited);
        if (typeof onStateChange === "function") {
          onStateChange((prev) => ({
            ...prev,
            hintUsage: { used: data.hints_used, limit, limited },
          }));
        }
      }

      /*
       * ============================================================
       * СТРЕЛКА STOCKFISH
       * ============================================================
       *
       * Зелёная стрелка показывает объективно лучший ход.
       */
      if (
        data.stockfish &&
        data.stockfish.from &&
        data.stockfish.to
      ) {
        setStockfishArrow([
          data.stockfish.from,
          data.stockfish.to,
          "rgba(0, 150, 50, 0.85)",
        ]);
      } else {
        setStockfishArrow(null);
      }

      /*
       * ============================================================
       * СТРЕЛКА MAIA3
       * ============================================================
       *
       * Оранжевая стрелка показывает ход, который скорее
       * выбрал бы человек заданного Elo.
       */
      if (
        data.maia3 &&
        data.maia3.from &&
        data.maia3.to
      ) {
        setMaiaArrow([
          data.maia3.from,
          data.maia3.to,
          "rgba(220, 120, 20, 0.9)",
        ]);
      } else {
        setMaiaArrow(null);
      }

      /*
       * Итог сравнения показываем в чате, а не отдельной карточкой под
       * доской. Карточка появлялась только после подсказки, увеличивала
       * высоту .board-wrapper, и доска пересчитывалась и уменьшалась.
       * Сообщение чата живёт в соседней колонке и размер доски не меняет.
       */
      const compareLines = [];
      if (data.stockfish?.san) {
        compareLines.push(`**Stockfish:** ${data.stockfish.san}`);
      }
      if (data.maia3?.san) {
        compareLines.push(`**Maia3:** ${data.maia3.san} (${elo} ELO)`);
      }
      if (
        data.stockfish?.san &&
        data.maia3?.san &&
        typeof data.same_move === "boolean"
      ) {
        compareLines.push(
          data.same_move
            ? "Maia3 выбрала оптимальный ход Stockfish."
            : "Maia3 выбрала другой ход - это и есть различие между оптимальной и человекоподобной игрой.",
        );
      }
      const compareSummary = compareLines.join("\n\n");

      /*
       * ============================================================
       * ОБЪЯСНЕНИЕ ЛУЧШЕГО ХОДА STOCKFISH
       * ============================================================
       *
       * ВАЖНО:
       *
       * этот код находится ВНУТРИ fetchBestMove().
       *
       * Поэтому /api/explain-move вызывается ТОЛЬКО тогда,
       * когда пользователь нажимает кнопку "Лучший ход".
       *
       * При обычных ходах игрока GigaChess не вызывается.
       * При ходе Maia3 GigaChess тоже не вызывается.
       */

      let stockfishUci = null;
      let explainedSan = data.stockfish?.san || "";
      let explainedMove = null;
      let explanationText = null;
      let explanationSource = null;

      /*
       * Даже если объяснение не придёт, сравнение движков должно попасть
       * в чат: иначе после подсказки пользователь увидит только стрелки
       * без расшифровки, что они значат.
       */
      let hintText = ["### Подсказка Stockfish", "", compareSummary].join("\n");

      if (
        data.stockfish &&
        data.stockfish.from &&
        data.stockfish.to
      ) {
        /*
         * Определяем UCI лучшего хода.
         *
         * Например:
         *
         * e2e4
         * g1f3
         * e7e8q
         */
        /*
         * Если compare-moves уже вернул готовый UCI,
         * используем его.
         */
        if (
          typeof data.stockfish.uci === "string" &&
          data.stockfish.uci.length >= 4
        ) {
          stockfishUci = data.stockfish.uci;
        }

        /*
         * В некоторых версиях backend UCI может находиться
         * в поле move.
         */
        if (
          !stockfishUci &&
          typeof data.stockfish.move === "string" &&
          data.stockfish.move.length >= 4
        ) {
          stockfishUci = data.stockfish.move;
        }

        /*
         * Если готового UCI нет - собираем его из from/to.
         */
        if (!stockfishUci) {
          stockfishUci =
            data.stockfish.from +
            data.stockfish.to +
            (data.stockfish.promotion || "");
        }

        explainedSan = data.stockfish.san || stockfishUci;
        hintText = [
          "### Подсказка Stockfish",
          "",
          `**Лучший ход:** ${explainedSan}`,
          "",
          compareSummary,
        ].join("\n");

        /*
         * Ошибка объяснения НЕ должна ломать основную подсказку.
         *
         * Поэтому здесь отдельный try/catch.
         *
         * Даже если GigaChess недоступен:
         *
         * - стрелка Stockfish останется;
         * - стрелка Maia3 останется;
         * - сравнение движков останется в сообщении чата.
         */
        try {
          console.log(
            "[ExplainMove] Запрашиваем объяснение:",
            {
              fen: positionFen,
              move: stockfishUci,
              elo,
            },
          );

          const explanationData =
            await fetchExplainMove(
              positionFen,
              stockfishUci,
              elo,
            );

          console.log(
            "[ExplainMove] Ответ:",
            explanationData,
          );

          if (
            explanationData?.ok &&
            explanationData?.explanation
          ) {
            /*
             * SAN лучше брать из нового explain-move,
             * поскольку именно этот ход фактически объяснялся.
             */
            explainedSan =
              explanationData.explained_move?.san ||
              data.stockfish.san ||
              stockfishUci;
            explainedMove = explanationData.explained_move || null;
            explanationText = explanationData.explanation;
            explanationSource =
              explanationData.explanation_source || null;

            /*
             * Формируем сообщение для ChatPanel.
             *
             * Твой ChatPanel уже умеет отображать Markdown:
             *
             * ### заголовки
             * **жирный текст**
             */
            hintText = [
              "### Подсказка Stockfish",
              "",
              `**Лучший ход:** ${explainedSan}`,
              "",
              explanationText,
              "",
              compareSummary,
            ].join("\n");
          } else {
            console.warn(
              "[ExplainMove] Backend не вернул объяснение:",
              explanationData?.error ||
                explanationData,
            );
          }
        } catch (explanationError) {
          console.error(
            "[ExplainMove] Не удалось получить объяснение:",
            explanationError,
          );
        }
      }

      /*
       * Передаём сообщение родительскому компоненту.
       *
       * Уникальный id нужен для того, чтобы пользователь
       * мог нажать "Лучший ход" повторно даже в той же
       * позиции - ChatPanel воспримет это как новое
       * сообщение.
       */
      if (typeof onStateChange === "function") {
        onStateChange((prev) => ({
          ...prev,

          hintMessage: {
            id:
              Date.now().toString() +
              "_" +
              Math.random()
                .toString(36)
                .slice(2),

            text: hintText,

            /*
             * Позицию, в которой был запрошен лучший ход,
             * ChatPanel рисует мини-доской прямо в сообщении.
             */
            fen: positionFen,

            /*
             * Можно сохранить исходные данные.
             *
             * Сейчас ChatPanel они не использует,
             * но в будущем пригодятся для красивой
             * карточки анализа.
             */
            explanation: explanationText,

            san: explainedSan,

            uci: explainedMove?.uci || stockfishUci,

            from: explainedMove?.from || data.stockfish?.from,

            to: explainedMove?.to || data.stockfish?.to,

            /*
             * Обе стрелки (Stockfish + Maia3), чтобы мини-доска
             * в чате показывала их так же, как главная доска,
             * когда ходы движков различаются.
             */
            stockfishArrow:
              data.stockfish &&
              data.stockfish.from &&
              data.stockfish.to
                ? {
                    from: data.stockfish.from,
                    to: data.stockfish.to,
                  }
                : null,

            maiaArrow:
              data.maia3 &&
              data.maia3.from &&
              data.maia3.to
                ? {
                    from: data.maia3.from,
                    to: data.maia3.to,
                  }
                : null,

            source: explanationSource,
          },
        }));
      }
    } catch (error) {
      /*
       * Ошибка самого сравнения Stockfish / Maia3.
       */
      console.error(
        "[Compare] Ошибка сравнения Stockfish/Maia3:",
        error,
      );

      setStockfishArrow(null);
      setMaiaArrow(null);
      } finally {
      setIsComparing(false);
      onStateChange((prev) => ({ ...prev, isComparing: false }));
    }
  },
  [
    game,
    elo,
    isComparing,
    onStateChange,
    ensureGameUid,
  ],
);

  /*
   * Оценка текущей позиции. Шкала у доски по умолчанию показывает
   * Stockfish, поэтому оценку запрашиваем сразу после монтирования
   * и подхватываем её, если первого ответа ещё нет (запрос упал или
   * пришёл без оценки). Как только оценка появилась, повторно движок
   * не дёргаем.
   */
  useEffect(() => {
    if (evalScore) return undefined;

    let cancelled = false;

    fetchEval(game.fen())
      .then((data) => {
        if (!cancelled && data.evaluation) {
          setEvalScore(data.evaluation);
        }
      })
      .catch(() => {});

    return () => {
      cancelled = true;
    };
  }, [evalScore, game]);

  /*
   * Передаём evaluation наверх.
   */
  useEffect(() => {
    if (typeof onStateChange === "function") {
      onStateChange((prev) => ({
        ...prev,
        evalScore,
      }));
    }
  }, [evalScore, onStateChange]);

  /*
   * Передаём navigation state наверх.
   */
  useEffect(() => {
    if (typeof onStateChange === "function") {
      onStateChange((prev) => ({
        ...prev,
        viewIndex,
        isViewMode,
      }));
    }
  }, [viewIndex, isViewMode, onStateChange]);

  /*
   * Разбор нужен не только итоговой карточке: по нему история ходов
   * подписывает каждый ход оценкой, поэтому отдаём его наверх.
   */
  useEffect(() => {
    if (typeof onStateChange === "function") {
      onStateChange((prev) => ({
        ...prev,
        gameReview: review,
      }));
    }
  }, [review, onStateChange]);

  /*
   * ============================================================
   * ХОД ИГРОКА
   * ============================================================
   */

  const processPlayerMove = useCallback(
    (sourceSquare, targetSquare, promotionPiece = null) => {
      if (gameResult) return false;

      let move;
      try {
        move = game.move({
          from: sourceSquare,
          to: targetSquare,
          promotion: promotionPiece || "q",
        });
      } catch {
        // Illegal drops are normal input; chess.js throws instead of returning null.
        return false;
      }

      if (move === null) {
        return false;
      }

      /*
       * Любой реальный ход отменяет ожидающий предход: либо он уже
       * выполняется (и эффект снял его заранее), либо игрок решил
       * сходить сам.
       */
      clearPremove();

      /*
       * Игрок сделал ход: с этого момента уровень Maia3 зафиксирован
       * до конца партии (за чёрных - начиная со второго хода партии).
       */
      setPlayerMovesPlayed((count) => count + 1);

      const currentFen = game.fen();

      /*
       * После реального хода игрока старые стрелки
       * больше не актуальны.
       */
      setStockfishArrow(null);
      setMaiaArrow(null);

      setFen(currentFen);

      setLastMove({
        from: sourceSquare,
        to: targetSquare,
      });

      setSelectedSquare(null);
      setLegalMovesForSelected([]);

      buildMoveHistory(move.san);
      takeSnapshot();

      /*
       * Часы: первый ход игрока запускает отсчёт, дальше на каждом
       * своём ходу игрок получает инкремент, а время переходит к Maia.
       * Если контроль времени не выбран, хук ничего не делает.
       */
      if (!game.isGameOver()) clock?.onMove("player");

      updateStatus();
      showGameOverCard();
      playMoveSound();

      fetchEvalForPosition(currentFen);

      if (typeof onStateChange === "function") {
        onStateChange((prev) => {
          const safeHistory =
            prev.moveHistory || [];

          const safeSnapshots =
            prev.positionSnapshots || [
              prev.fen || currentFen,
            ];

          const currentMoveHistory =
            prev.viewIndex === -1
              ? safeHistory
              : safeHistory.slice(
                  0,
                  prev.viewIndex + 1,
                );

          const currentSnapshots =
            prev.viewIndex === -1
              ? safeSnapshots
              : safeSnapshots.slice(
                  0,
                  prev.viewIndex + 2,
                );

          return {
            ...prev,
            fen: currentFen,
            moveHistory: [
              ...currentMoveHistory,
              move.san,
            ],
            positionSnapshots: [
              ...currentSnapshots,
              currentFen,
            ],
            viewIndex: -1,
            turn: game.turn(),
          };
        });
      }

      /*
       * В датасет уходит позиция ДО хода: сервер проверяет ход на этой
       * позиции и на позиции после него отвечает 422. Раньше здесь
       * передавался currentFen (уже после хода), поэтому каждый ход
       * игрока отклонялся и датасет не пополнялся. Тело запроса собирает
       * datasetPayload: фигура превращения тоже берётся из хода, иначе
       * ход "e7e8" сервер достроил бы ферзём.
       */
      if (getCurrentUserId() && move.before) {
        saveMoveToDataset(move, getCurrentUserId(), gameId).catch(() => {
          // Сохранение хода в датасет не должно ломать партию, но молчать
          // совсем нельзя: ошибка была незаметной до появления лога.
          console.warn("Не удалось сохранить ход в датасет");
        });
      }

      /*
       * После хода игрока Maia3 отвечает. Если за это время партию
       * начали заново - ответ не запрашиваем.
       */
      if (
        !game.isGameOver() &&
        !game.isDraw()
      ) {
        const gen = gameGenRef.current;
        setTimeout(() => {
          if (gen === gameGenRef.current) makeAiMove();
        }, AI_MOVE_DELAY_MS);
      }

      return true;
    },
    [
      game,
      buildMoveHistory,
      takeSnapshot,
      updateStatus,
      fetchEvalForPosition,
      makeAiMove,
      onStateChange,
      clearPremove,
      showGameOverCard,
      gameResult,
      clock,
    ],
  );

  /*
   * Автоматическое выполнение предхода.
   *
   * Эффект срабатывает, когда ответ Maia3 уже применён к партии
   * (chess.js переключил turn на игрока). Небольшая задержка нужна,
   * чтобы доска успела проиграть анимацию хода соперника.
   *
   * Если ход окажется нелегальным (шах, связка, фигура съедена),
   * processPlayerMove вернёт false - предход просто исчезнет.
   */
  useEffect(() => {
    const pending = premoveRef.current;

    if (!pending) return undefined;
    if (isViewMode || sidePickerOpen || isAiThinking) return undefined;
    if (game.turn() !== playerColor) return undefined;

    if (game.isGameOver() || game.isDraw()) {
      clearPremove();
      return undefined;
    }

    const timer = setTimeout(() => {
      /*
       * За время задержки предход могли отменить или заменить,
       * а игрок - успеть сходить вручную.
       */
      if (premoveRef.current !== pending) return;
      if (game.turn() !== playerColor || isAiThinking) return;
      if (game.isGameOver() || game.isDraw()) {
        clearPremove();
        return;
      }

      clearPremove();

      /*
       * Предход тоже может быть превращением: спрашиваем фигуру,
       * иначе пешка молча превратилась бы в ферзя.
       */
      const promotionColor = promotionColorForMove(game, pending.from, pending.to);
      if (promotionColor) {
        setPendingPromotion({
          from: pending.from,
          to: pending.to,
          color: promotionColor,
        });
        return;
      }

      processPlayerMove(pending.from, pending.to);
    }, PREMOVE_EXECUTION_DELAY);

    return () => clearTimeout(timer);
  }, [
    fen,
    turn,
    premove,
    isAiThinking,
    isViewMode,
    sidePickerOpen,
    playerColor,
    game,
    processPlayerMove,
    clearPremove,
  ]);

  /*
   * Играем чёрными: партия начинается с хода Maia3 за белых.
   *
   * Условия - начальная позиция, пустая история и закрытое меню выбора
   * стороны. Запускаем один раз на партию (aiFirstMoveGenRef), чтобы
   * неудачный запрос не превратился в бесконечный цикл повторов.
   */
  useEffect(() => {
    if (sidePickerOpen || playerColor === "" || game.turn() === playerColor) return;
    if (moveHistory.length > 0 && game.history().length === 0) return;
    if (isAiThinking || gameResult) return;
    if (aiFirstMoveGenRef.current === gameGenRef.current) return;

    aiFirstMoveGenRef.current = gameGenRef.current;

    const gen = gameGenRef.current;
    const timer = setTimeout(() => {
      if (gen === gameGenRef.current) makeAiMove();
    }, AI_MOVE_DELAY_MS);

    return () => clearTimeout(timer);
  }, [
    sidePickerOpen,
    playerColor,
    turn,
    fen,
    moveHistory.length,
    isAiThinking,
    gameResult,
    makeAiMove,
  ]);

  /*
   * Клик по клеткам во время хода Maia3 ставит предход.
   * Цели подсвечиваются по геометрии фигуры, а не по chess.js:
   * так работают типовые предходы-перебои и ходы через временно
   * перекрытые клетки.
   */
  const handlePremoveSquareClick = useCallback(
    (square) => {
      if (gameResult || game.isGameOver() || game.isDraw()) return;

      /*
       * Клик по уже подсвеченной цели снимает предход - удобная
       * отмена и на мобильных, где нет правого клика.
       */
      if (premove && square === premove.to) {
        clearPremove();
        return;
      }

      const piece = game.get(square);

      if (selectedSquare) {
        if (square === selectedSquare) {
          setSelectedSquare(null);
          setLegalMovesForSelected([]);
          return;
        }

        if (piece && piece.color === playerColor) {
          setSelectedSquare(square);
          setLegalMovesForSelected(getPremoveTargets(square));
          return;
        }

        if (isPremoveGeometryLegal(selectedSquare, square) && isPremoveKingDestinationSafe(selectedSquare, square)) {
          const movingPiece = game.get(selectedSquare);

          setPremoveMove({
            from: selectedSquare,
            to: square,
            color: movingPiece.color,
            type: movingPiece.type,
          });
          setSelectedSquare(null);
          setLegalMovesForSelected([]);
          return;
        }

        setSelectedSquare(null);
        setLegalMovesForSelected([]);
        return;
      }

      if (piece && piece.color === playerColor) {
        clearPremove();
        setSelectedSquare(square);
        setLegalMovesForSelected(getPremoveTargets(square));
        return;
      }

      /*
       * Клик мимо своих фигур отменяет незавершённый выбор
       * и уже поставленный предход.
       */
      clearPremove();
      setSelectedSquare(null);
      setLegalMovesForSelected([]);
    },
    [
      game,
      premove,
      selectedSquare,
      playerColor,
      isPremoveGeometryLegal,
      isPremoveKingDestinationSafe,
      getPremoveTargets,
      setPremoveMove,
      clearPremove,
      gameResult,
    ],
  );

  /*
   * Drag & Drop.
   */
  const onDrop = useCallback(
    (sourceSquare, targetSquare) => {
      if (gameResult || isViewMode || sidePickerOpen) return false;
      if (game.isGameOver() || game.isDraw()) return false;

      /*
       * Свой ход - обычная обработка. Предход на этот момент
       * уже не нужен.
       */
      if (game.turn() === playerColor) {
        clearPremove();

        /*
         * Превращение спрашиваем до хода: без выбора chess.js поставил
         * бы ферзя, что бы игрок ни хотел.
         */
        const promotionColor = promotionColorForMove(game, sourceSquare, targetSquare);
        if (promotionColor) {
          setPendingPromotion({
            from: sourceSquare,
            to: targetSquare,
            color: promotionColor,
          });
          setSelectedSquare(null);
          setLegalMovesForSelected([]);
          return false;
        }

        return processPlayerMove(sourceSquare, targetSquare);
      }

      /*
       * Ход Maia3: запоминаем предход. Возвращаем false, чтобы
       * react-chessboard не двигал фигуру - позицию изменит
       * processPlayerMove после ответа соперника.
       */
      if (!isPremoveGeometryLegal(sourceSquare, targetSquare) || !isPremoveKingDestinationSafe(sourceSquare, targetSquare)) {
        return false;
      }

      const movingPiece = game.get(sourceSquare);

      setPremoveMove({
        from: sourceSquare,
        to: targetSquare,
        color: movingPiece.color,
        type: movingPiece.type,
      });
      setSelectedSquare(null);
      setLegalMovesForSelected([]);

      return false;
    },
    [
      game,
      isViewMode,
      sidePickerOpen,
      playerColor,
      isPremoveGeometryLegal,
      isPremoveKingDestinationSafe,
      processPlayerMove,
      setPremoveMove,
      clearPremove,
      gameResult,
    ],
  );

  /*
   * Клик по клеткам.
   */
  const onSquareClick = useCallback(
    (square) => {
      if (gameResult || isViewMode || sidePickerOpen) return;
      if (game.isGameOver() || game.isDraw()) return;

      /*
       * Пока ходит Maia3, клики ставят предход.
       */
      if (game.turn() !== playerColor) {
        handlePremoveSquareClick(square);
        return;
      }

      /*
       * Начало ручного хода отменяет ожидающий предход: он мог
       * ждать короткую задержку перед автоматическим выполнением.
       */
      clearPremove();

      const piece = game.get(square);

      if (selectedSquare) {
        /*
         * Выбрана своя фигура и пользователь
         * выбрал другую свою фигуру.
         */
        if (
          piece &&
          piece.color === game.turn()
        ) {
          if (square === selectedSquare) {
            setSelectedSquare(null);
            setLegalMovesForSelected([]);
            return;
          }

          setSelectedSquare(square);

          const moves = game.moves({
            square,
            verbose: true,
          });

          setLegalMovesForSelected(
            moves.map((m) => m.to),
          );

          return;
        }

        /*
         * Попытка сделать ход.
         */
        const promotionColor = promotionColorForMove(game, selectedSquare, square);

        if (promotionColor) {
          setPendingPromotion({
            from: selectedSquare,
            to: square,
            color: promotionColor,
          });
          setSelectedSquare(null);
          setLegalMovesForSelected([]);
          return;
        }

        const success = processPlayerMove(
          selectedSquare,
          square,
        );

        if (success) {
          return;
        }

        setSelectedSquare(null);
        setLegalMovesForSelected([]);

        return;
      }

      /*
       * Выбор своей фигуры.
       */
      if (
        piece &&
        piece.color === game.turn()
      ) {
        setSelectedSquare(square);

        const moves = game.moves({
          square,
          verbose: true,
        });

        setLegalMovesForSelected(
          moves.map((m) => m.to),
        );
      }
    },
    [
      game,
      selectedSquare,
      isViewMode,
      playerColor,
      sidePickerOpen,
      handlePremoveSquareClick,
      processPlayerMove,
      clearPremove,
      gameResult,
    ],
  );

  /*
   * Игрок выбрал фигуру превращения: применяем отложенный ход.
   *
   * Здесь нет тех проверок, что в onDrop/onSquareClick (isViewMode,
   * gameResult, sidePickerOpen), поэтому их дублируем: выбор мог
   * пережить переход по истории или итог партии.
   */
  const handlePromotionChoice = useCallback(
    (pieceCode) => {
      if (!pendingPromotion) return;

      if (gameResult || isViewMode || sidePickerOpen || game.isGameOver()) {
        setPendingPromotion(null);
        return;
      }

      const { from, to } = pendingPromotion;
      setPendingPromotion(null);
      processPlayerMove(from, to, pieceCode);
    },
    [pendingPromotion, processPlayerMove, gameResult, isViewMode, sidePickerOpen, game],
  );

  const cancelPromotion = useCallback(() => {
    setPendingPromotion(null);
    setSelectedSquare(null);
    setLegalMovesForSelected([]);
  }, []);

  /*
   * Если игрок начинает тянуть фигуру на своём ходу, ожидающий
   * предход уже не должен выполниться сам.
   */
  const handlePieceDragBegin = useCallback(
    (piece, sourceSquare) => {
      if (game.turn() === playerColor) {
        clearPremove();
      }

      setDragFrom({
        square: sourceSquare,
        piece,
      });
    },
    [game, playerColor, clearPremove],
  );

  const handlePieceDragEnd = useCallback(() => {
    setDragFrom(null);
  }, []);

  const handleSquareRightClick = useCallback(
    (square) => {
      clearPremove();
      toggleCircle(square);
    },
    [clearPremove, toggleCircle],
  );

  const isDraggablePiece = useCallback(
    ({ piece }) =>
      !gameResult &&
      !isViewMode &&
      !sidePickerOpen &&
      piece?.[0] === playerColor,
    [gameResult, isViewMode, sidePickerOpen, playerColor],
  );

  /*
   * Свой диалог превращения работает и для перетаскивания, и для
   * кликов, поэтому встроенный в react-chessboard отключён
   * (см. onPromotionCheck/showPromotionDialog у доски).
   */

  const setMaiaLevel = useCallback(
    (level) => {
      /*
       * Пока партия идёт, уровень зафиксирован. Проверка стоит здесь,
       * а не только на элементах управления: так её нельзя обойти
       * вызовом setMaiaLevel через boardRef.
       */
      if (levelLocked) return;

      const nextElo = Math.max(
        800,
        Math.min(2600, Math.round(Number(level) / 100) * 100),
      );
      setElo(nextElo);
      setStockfishArrow(null);
      setMaiaArrow(null);
        if (typeof onStateChange === "function") {
        onStateChange((prev) => ({ ...prev, maiaRating: nextElo }));
      }
    },
    [onStateChange, levelLocked],
  );

  /*
   * Публичные методы компонента.
   */
  useImperativeHandle(ref, () => ({
    onNavigate,
    handleNewGame: openSidePicker,
    setMaiaLevel,
    getFen: () => gameRef.current.fen(),
    // Меню «Позиция»: загрузка FEN и экспорт партии в PGN.
    loadFen: handleLoadFen,
    getPgn: () => {
      try {
        return gameRef.current.pgn();
      } catch {
        return "";
      }
    },
    // Кнопка «Подсказка» живёт в ChatPanel - дёргает анализ через ref.
    requestBestMove: () => fetchBestMove(),
    // Серверный счётчик подсказок и признак «лимит превышен».
    getHintStatus: () => ({ used: hintsUsed, limited: hintsLimited }),
  }));

  /*
   * ============================================================
   * MATERIAL ADVANTAGE
   * ============================================================
   */
  const getMaterialAdvantage = useCallback(() => {
    const board = game.board();

    const pieceValues = {
      p: 1,
      n: 3,
      b: 3,
      r: 5,
      q: 9,
    };

    /*
     * Полный комплект на начало партии: разница с тем, что стоит на
     * доске, - это съеденные фигуры.
     */
    const fullSet = {
      p: 8,
      n: 2,
      b: 2,
      r: 2,
      q: 1,
    };

    let white = 0;
    let black = 0;

    const whitePieces = {};
    const blackPieces = {};

    board.forEach((row) => {
      row.forEach((square) => {
        if (!square) return;

        const value =
          pieceValues[square.type] || 0;

        if (square.color === "w") {
          white += value;

          whitePieces[square.type] =
            (whitePieces[square.type] || 0) + 1;
        } else {
          black += value;

          blackPieces[square.type] =
            (blackPieces[square.type] || 0) + 1;
        }
      });
    });

    const diff = white - black;

    /*
     * Перевес показываем по реально съеденным фигурам, а не раскладкой
     * численной разницы на «удобные» фигуры: если с доски ушёл ферзь,
     * в перевесе будет ферзь, а не слон с ладьёй.
     *
     * Считаем перевес по каждому типу отдельно для обеих сторон:
     * даже отстающий по общему материалу игрок может иметь лишнюю
     * фигуру конкретного типа (например, ладью). Взаимные взятия
     * одного типа сокращаем.
     */
    const surplus = {
      w: {},
      b: {},
    };

    MATERIAL_PIECE_ORDER.forEach((type) => {
      /*
       * Ограничение полным комплектом - страховка от превращения
       * пешки: «лишняя» фигура превращения не должна считаться
       * съеденной у соперника.
       */
      const whiteCount = Math.min(
        whitePieces[type] || 0,
        fullSet[type],
      );

      const blackCount = Math.min(
        blackPieces[type] || 0,
        fullSet[type],
      );

      if (whiteCount > blackCount) {
        surplus.w[type] = whiteCount - blackCount;
      } else if (blackCount > whiteCount) {
        surplus.b[type] = blackCount - whiteCount;
      }
    });

    return {
      diff,
      surplus,
    };
  }, [game]);

  const materialAdv =
    getMaterialAdvantage();

  /*
   * Данные для строк игроков: строка показывает лишние фигуры той
   * стороны, которая в ней сидит, а цвет иконок - цвет соперника,
   * ведь это его фигуры были взяты.
   */
  const materialByColor = {
    w: {
      diff: materialAdv.diff,
      pieces: materialAdv.surplus.w,
      pieceColor: "black",
    },
    b: {
      diff: -materialAdv.diff,
      pieces: materialAdv.surplus.b,
      pieceColor: "white",
    },
  };

  useEffect(() => {
    if (typeof onStateChange === "function") {
      onStateChange((prev) => ({
        ...prev,
        materialDiff: materialAdv.diff,
      }));
    }
  }, [
    materialAdv.diff,
    onStateChange,
  ]);

  /*
   * Материальный перевес: иконки конкретных фигур, которые сторона
   * взяла сверх соперника, и число - только у лидера по общему
   * материалу. Цвет иконок - цвет соперника: это его фигуры съедены.
   */
  const MaterialDisplay = ({
    diff = 0,
    pieces = {},
    pieceColor = "black",
  }) => {
    const captured = [];

    MATERIAL_PIECE_ORDER.forEach((type) => {
      const count = pieces[type] || 0;

      for (let i = 0; i < count; i += 1) {
        captured.push(type);
      }
    });

    if (captured.length === 0 && diff <= 0) return null;

    return (
      <div
        className="material-display"
        title={
          diff > 0
            ? `Материальный перевес: +${diff}`
            : "Взятые фигуры"
        }
      >
        <span className="material-pieces">
          {captured.map((type, index) => (
            <img
              key={`${type}-${index}`}
              className="material-piece"
              src={`/pieces/${pieceColor}_${PIECE_FILE_NAMES[type]}.svg`}
              alt=""
              aria-hidden="true"
              draggable={false}
            />
          ))}
        </span>

        {diff > 0 && (
          <span className="material-diff">
            +{diff}
          </span>
        )}
      </div>
    );
  };

  /*
   * ============================================================
   * СТИЛИ ДОСКИ
   * ============================================================
   */
  const cornerStyle = (radius) => ({
    borderRadius: radius,
  });

  const customSquareStyles = {};

  if (!boardFlipped) {
    customSquareStyles.a1 =
      cornerStyle("15px 0 0 0");

    customSquareStyles.h1 =
      cornerStyle("0 15px 0 0");

    customSquareStyles.a8 =
      cornerStyle("0 0 0 15px");

    customSquareStyles.h8 =
      cornerStyle("0 0 15px 0");
  } else {
    customSquareStyles.a8 =
      cornerStyle("15px 0 0 0");

    customSquareStyles.h8 =
      cornerStyle("0 15px 0 0");

    customSquareStyles.a1 =
      cornerStyle("0 0 0 15px");

    customSquareStyles.h1 =
      cornerStyle("0 0 15px 0");
  }

  /*
   * Последний ход.
   */
  if (lastMove) {
    customSquareStyles[lastMove.from] = {
      backgroundColor:
        "rgba(201, 169, 110, 0.45)",
    };

    customSquareStyles[lastMove.to] = {
      backgroundColor:
        "rgba(201, 169, 110, 0.6)",
    };
  }

  /*
   * Выбранная клетка.
   */
  if (selectedSquare) {
    customSquareStyles[selectedSquare] = {
      backgroundColor:
        "rgba(201, 169, 110, 0.55)",
    };
  }

  /*
   * Легальные ходы.
   */
  for (const sq of legalMovesForSelected) {
    const targetPiece = game.get(sq);
    customSquareStyles[sq] = {
      ...(customSquareStyles[sq] || {}),
      backgroundImage: targetPiece
        ? "radial-gradient(circle, transparent 48%, rgba(20,50,33,0.4) 50%, rgba(20,50,33,0.4) 80%, transparent 82%)"
        : "radial-gradient(circle, rgba(20,50,33,0.55) 15%, transparent 16%)",
      backgroundPosition: "center",
      backgroundSize: "100% 100%",
      backgroundRepeat: "no-repeat",
    };
  }

  /*
   * Предход рисуем последним, чтобы он перекрывал подсветку
   * последнего хода и выбранной клетки.
   */
  if (premove) {
    customSquareStyles[premove.from] = {
      ...(customSquareStyles[premove.from] || {}),
      backgroundColor: "rgba(179, 84, 58, 0.5)",
    };

    customSquareStyles[premove.to] = {
      ...(customSquareStyles[premove.to] || {}),
      backgroundColor: "rgba(179, 84, 58, 0.72)",
    };
  }

  /*
   * Шах рисуем последним: красная подсветка короля должна быть видна
   * поверх подсветки последнего хода, выбранной клетки и предхода.
   */
  if (checkState.kingSquare) {
    customSquareStyles[checkState.kingSquare] = {
      ...(customSquareStyles[checkState.kingSquare] || {}),
      ...getKingCheckStyle(checkState.isCheckmate),
    };
  }

  /*
   * Две стрелки одновременно.
   *
   * Если оба движка выбрали один и тот же ход,
   * показываем одну зелёную стрелку.
   *
   * Если ходы разные - показываем обе.
   */
  const boardArrows = [];

  if (premove) {
    boardArrows.push([
      premove.from,
      premove.to,
      "rgba(179, 84, 58, 0.9)",
    ]);
  }

  if (stockfishArrow) {
    boardArrows.push(stockfishArrow);
  }

  if (
    maiaArrow &&
    (!stockfishArrow ||
      maiaArrow[0] !== stockfishArrow[0] ||
      maiaArrow[1] !== stockfishArrow[1])
  ) {
    boardArrows.push(maiaArrow);
  }

  /*
   * «Призрак» фигуры на целевой клетке предхода. Абсолютный слой
   * внутри boardBox, поэтому на расчёт размера доски не влияет.
   */
  const premoveGhost = (() => {
    if (!premove) return null;

    const file = premove.to.charCodeAt(0) - 97;
    const rank = Number(premove.to[1]);
    const squareSize = boardWidth / 8;
    const left =
      (boardFlipped ? 7 - file : file) * squareSize;
    const top =
      (boardFlipped ? rank - 1 : 8 - rank) * squareSize;
    const colorName =
      premove.color === "w" ? "white" : "black";

    return (
      <img
        src={`/pieces/${colorName}_${PIECE_FILE_NAMES[premove.type]}.svg`}
        alt=""
        aria-hidden="true"
        draggable={false}
        style={{
          position: "absolute",
          left,
          top,
          width: squareSize,
          height: squareSize,
          opacity: 0.55,
          pointerEvents: "none",
          zIndex: 8,
        }}
      />
    );
  })();

  /*
   * «Призрак» фигуры на клетке, откуда её тянут. react-chessboard
   * скрывает оригинал, и без такого слоя теряется точка старта.
   */
  const dragGhost = (() => {
    if (!dragFrom) return null;

    const { square, piece } = dragFrom;
    const file = square.charCodeAt(0) - 97;
    const rank = Number(square[1]);
    const squareSize = boardWidth / 8;
    const left =
      (boardFlipped ? 7 - file : file) * squareSize;
    const top =
      (boardFlipped ? rank - 1 : 8 - rank) * squareSize;
    const colorName =
      piece[0] === "w" ? "white" : "black";
    const pieceName =
      PIECE_FILE_NAMES[piece[1]?.toLowerCase()];

    if (!pieceName) return null;

    return (
      <img
        src={`/pieces/${colorName}_${pieceName}.svg`}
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

  return (
    <div className="board-section">
      {/*
       * Полоса перевеса находится внутри рамки доски, чтобы её верхний
       * край совпадал с колонками истории и чата. Фиксированная высота
       * строки не сдвигает поле при взятии.
       */}
      <div className="board-wrapper" data-logo-anchor>
        <div className="board-material-row">
          <MaterialDisplay
            {...materialByColor[boardFlipped ? "w" : "b"]}
          />
          <MaterialDisplay
            {...materialByColor[boardFlipped ? "b" : "w"]}
          />
        </div>

        {/*
         * Компактная строка времени у доски - только на узких экранах,
         * где левая колонка скрыта. Выбор контроля времени живёт в
         * карточке «Часы» в левой колонке (ClockPanel).
         */}
        {!sidePickerOpen && <ClockStrip clock={clock} />}

        {maiaError && (
          <div className="maia-engine-error" role="alert">
            <span>{maiaError}</span>
            <button
              type="button"
              onClick={() => makeAiMove()}
              disabled={isAiThinking}
            >
              Повторить
            </button>
          </div>
        )}

        {/* =====================================================
            Доска
        ====================================================== */}
        <div
          ref={boardBoxRef}
          className="eval-board-surface"
          style={{
            position: "relative",
            display: "inline-block",
          }}
          onMouseDown={handleBoardMouseDown}
        >
          <ReactChessboard
            key={boardKey}
            id={boardId}
            position={fen}
            onPieceDrop={onDrop}
            onSquareClick={onSquareClick}
            onPieceDragBegin={handlePieceDragBegin}
            onPieceDragEnd={handlePieceDragEnd}
            onSquareRightClick={handleSquareRightClick}
            onPromotionCheck={() => false}
            showPromotionDialog={false}
            isDraggablePiece={isDraggablePiece}
            boardWidth={boardWidth}
            animationDuration={200}
            boardOrientation={
              boardFlipped
                ? "black"
                : "white"
            }
            showBoardNotation={true}
            customNotationStyle={{
              fontSize: "12px",
              fontFamily:
                "var(--font-ui)",
              fontWeight: "500",
              color: "#4a3220",
            }}
            areArrowsAllowed={true}

            /*
             * Здесь теперь может быть:
             *
             * [
             *   ["g8", "f6", "зелёный"],
             *   ["f8", "c5", "оранжевый"]
             * ]
             */
            customArrows={boardArrows}

            customArrowColor="rgba(0, 150, 50, 0.75)"

            customPieces={{
              wK: () => (
                <img
                  draggable={false}
                  src="/pieces/white_king.svg"
                  style={{
                    width: "100%",
                    height: "100%",
                  }}
                />
              ),

              wQ: () => (
                <img
                  draggable={false}
                  src="/pieces/white_queen.svg"
                  style={{
                    width: "100%",
                    height: "100%",
                  }}
                />
              ),

              wR: () => (
                <img
                  draggable={false}
                  src="/pieces/white_rook.svg"
                  style={{
                    width: "100%",
                    height: "100%",
                  }}
                />
              ),

              wB: () => (
                <img
                  draggable={false}
                  src="/pieces/white_bishop.svg"
                  style={{
                    width: "100%",
                    height: "100%",
                  }}
                />
              ),

              wN: () => (
                <img
                  draggable={false}
                  src="/pieces/white_knight.svg"
                  style={{
                    width: "100%",
                    height: "100%",
                  }}
                />
              ),

              wP: () => (
                <img
                  draggable={false}
                  src="/pieces/white_pawn.svg"
                  style={{
                    width: "100%",
                    height: "100%",
                  }}
                />
              ),

              bK: () => (
                <img
                  draggable={false}
                  src="/pieces/black_king.svg"
                  style={{
                    width: "100%",
                    height: "100%",
                  }}
                />
              ),

              bQ: () => (
                <img
                  draggable={false}
                  src="/pieces/black_queen.svg"
                  style={{
                    width: "100%",
                    height: "100%",
                  }}
                />
              ),

              bR: () => (
                <img
                  draggable={false}
                  src="/pieces/black_rook.svg"
                  style={{
                    width: "100%",
                    height: "100%",
                  }}
                />
              ),

              bB: () => (
                <img
                  draggable={false}
                  src="/pieces/black_bishop.svg"
                  style={{
                    width: "100%",
                    height: "100%",
                  }}
                />
              ),

              bN: () => (
                <img
                  draggable={false}
                  src="/pieces/black_knight.svg"
                  style={{
                    width: "100%",
                    height: "100%",
                  }}
                />
              ),

              bP: () => (
                <img
                  draggable={false}
                  src="/pieces/black_pawn.svg"
                  style={{
                    width: "100%",
                    height: "100%",
                  }}
                />
              ),
            }}

            customBoardStyle={{
              borderRadius: "15px",
              backgroundImage:
                "linear-gradient(0deg, rgba(74, 178, 45, 0.43) 0%, rgba(74, 178, 45, 0.43) 100%), url(/textures/green-marble.png)",
              backgroundPosition:
                "-0.111px 0px",
              backgroundSize:
                "100.027% 100%",
              backgroundRepeat:
                "no-repeat",
              backgroundColor:
                "lightgray",
            }}

            customDarkSquareStyle={{
              boxShadow:
                "inset 1px 0 0 rgba(226, 213, 124, 0.5), inset 0 1px 0 rgba(226, 213, 124, 0.5)",
              backgroundColor:
                "rgba(223, 239, 252, 0.20)",
            }}

            customLightSquareStyle={{
              boxShadow:
                "inset 1px 0 0 rgba(226, 213, 124, 0.5), inset 0 1px 0 rgba(226, 213, 124, 0.5)",
              backgroundImage:
                "url(/textures/white-marble.png)",
              backgroundPosition: "50%",
              backgroundSize: "cover",
              backgroundRepeat:
                "no-repeat",
              backgroundColor:
                "rgba(255, 255, 255, 0.75)",
            }}

            customSquareStyles={
              customSquareStyles
            }
          />

          <BoardAnnotationCircles
            squares={circles}
            boardWidth={boardWidth}
            flipped={boardFlipped}
          />

          {dragGhost}

          {premoveGhost}

          {pendingPromotion && (
            <PromotionDialog
              color={pendingPromotion.color}
              onSelect={handlePromotionChoice}
              onCancel={cancelPromotion}
            />
          )}

          {/*
           * Выбор стороны - та же карточка, что и итог партии.
           * Открывается при входе на главную и по кнопке «Новая игра»;
           * клик по фону оставляет текущую сторону и партию.
           */}
          {sidePickerOpen && (
            <div
              className="gameover-overlay"
              onClick={() => {
                if (!newGameSubmittingRef.current) setSidePickerOpen(false);
              }}
            >
              <div
                className="gameover-card gameover-card--side"
                onClick={(e) => e.stopPropagation()}
              >
                <div className="gameover-title">
                  За кого играем?
                </div>
                <div className="gameover-reason">
                  {playerMovesPlayed > 0 && !positionImported && !gameResult && !game.isGameOver() && !finishSentRef.current
                    ? "Текущая партия будет засчитана как поражение. Выберите сторону новой партии."
                    : "Партия начнётся с начальной позиции"}
                </div>
                {isAiThinking && (
                  <div className="gameover-reason">
                    Дождитесь ответного хода Maia, прежде чем начать новую игру.
                  </div>
                )}
                {newGameError && (
                  <div className="gameover-review-note gameover-review-note--error" role="alert">
                    {newGameError}
                  </div>
                )}
                {newGameSubmitting && (
                  <div className="gameover-reason" role="status">Сохраняем результат партии…</div>
                )}
                <div className="side-picker">
                  <button
                    type="button"
                    className="side-pick"
                    onClick={() => handleChooseSide("w")}
                    disabled={newGameSubmitting || isAiThinking}
                  >
                    <img
                      className="side-pick-piece"
                      draggable={false}
                      src="/pieces/white_king.svg"
                      alt=""
                      draggable={false}
                    />
                    <span className="side-pick-name">
                      Белые
                    </span>
                  </button>
                  <button
                    type="button"
                    className="side-pick"
                    onClick={() => handleChooseSide("b")}
                    disabled={newGameSubmitting || isAiThinking}
                  >
                    <img
                      className="side-pick-piece"
                      draggable={false}
                      src="/pieces/black_king.svg"
                      alt=""
                      draggable={false}
                    />
                    <span className="side-pick-name">
                      Чёрные
                    </span>
                  </button>
                </div>
              </div>
            </div>
          )}
          {resignConfirmOpen && !gameResult && (
            <div className="resign-overlay" onClick={() => setResignConfirmOpen(false)}>
              <div className="resign-dialog" role="dialog" aria-modal="true" aria-labelledby="resign-title"
                onClick={(event) => event.stopPropagation()} onKeyDown={(event) => {
                  if (event.key === "Escape") setResignConfirmOpen(false);
                }}>
                <span className="resign-dialog__eyebrow">Партия против Maia</span>
                <h2 id="resign-title">Сдаться?</h2>
                <p>Партия будет засчитана как поражение.</p>
                <div className="resign-dialog__actions">
                  <button type="button" className="resign-dialog__cancel" autoFocus
                    onClick={() => setResignConfirmOpen(false)}>Продолжить игру</button>
                  <button type="button" className="resign-dialog__confirm" onClick={handleResign}
                    disabled={!canResign}>Сдаться</button>
                </div>
              </div>
            </div>
          )}

          {/*
           * Итог партии в духе chess.com: затемнение доски + карточка
           * со счётом, причиной и кнопкой новой игры. Клик по фону
           * прячет карточку, чтобы рассмотреть финальную позицию.
           */}
          {gameResult && !resultCardDismissed && (
            <div
              className="gameover-overlay"
              onClick={() => setResultCardDismissed(true)}
            >
              <div
                className={`gameover-card gameover-card--${gameResult.outcome}`}
                onClick={(e) => e.stopPropagation()}
              >
                <div className="gameover-title">
                  {gameResult.outcome === "win"
                    ? "Победа!"
                    : gameResult.outcome === "loss"
                      ? "Поражение"
                      : "Ничья"}
                </div>
                <div className="gameover-reason">
                  {gameResult.reason}
                </div>
                <div className={`gameover-coins ${typeof coinChange === "number" && coinChange < 0 ? "gameover-coins--loss" : ""}`} aria-live="polite">
                  {coinChange === null ? "Подсчитываем GigaCoin…"
                    : coinChange === "unavailable" ? "Баланс GigaCoin недоступен"
                      : !getAccessToken() ? "Войдите, чтобы получать GigaCoin"
                        : `${coinChange > 0 ? "+" : ""}${coinChange} GigaCoin`}
                </div>

                {/*
                 * Правило подсказок: больше трёх за партию - партия
                 * не идёт в зачёт уровня. Строка появляется только
                 * в этом случае, отдельной панели нет.
                 */}
                {hintsLimited && (
                  <div className="gameover-review-note">
                    Подсказок: {hintsUsed}. Лимит {hintLimit}: победа
                    над этим уровнем не засчитана.
                  </div>
                )}

                {reviewError && (
                  <div className="gameover-review-note gameover-review-note--error">
                    {reviewError}
                  </div>
                )}

                {/*
                 * Все действия живут в одном столбце: так у них общая
                 * ширина, одинаковые отступы и они не наезжают на текст
                 * причины. Разбор открывается в новой вкладке, а после
                 * ответа сервера появляется кнопка, которая просто
                 * прячет карточку и оставляет доску для листания.
                 */}
                <div className="gameover-actions">
                  <Link
                    className="gameover-btn gameover-btn--review"
                    to={
                      reviewArchiveId
                        ? `/review/game/${reviewArchiveId}`
                        : "/review"
                    }
                    target="_blank"
                    rel="noopener noreferrer"
                  >
                    Разобрать партию по ходам
                  </Link>
                  {review && (
                    <button
                      type="button"
                      className="gameover-btn gameover-btn--review"
                      onClick={openReviewMoves}
                    >
                      Разбор по ходам
                    </button>
                  )}
                  <button
                    type="button"
                    className="gameover-btn gameover-btn--primary"
                    onClick={openSidePicker}
                  >
                    Новая игра
                  </button>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* =====================================================
          Кнопки под доской
      ====================================================== */}
      <div className="controls-row">
        <div className="controls-actions">
          <button
            className="ctrl-btn"
            onClick={() =>
              setBoardFlipped(
                (f) => !f,
              )
            }
          >
            ↺ Доска
          </button>

          {/*
           * «Новая игра» открывает меню выбора стороны: партия начнётся
           * сразу после выбора. Клик по фону - отмена, текущая партия
           * остаётся.
           */}
          <button
            className="ctrl-btn"
            onClick={openSidePicker}
          >
            Новая игра
          </button>

          <button
            type="button"
            className="ctrl-btn ctrl-btn--resign"
            onClick={() => {
              // Подтверждение сдачи рисуется под диалогом превращения:
              // сначала закрываем его, иначе карточка будет не видна.
              setPendingPromotion(null);
              setResignConfirmOpen(true);
            }}
            disabled={!canResign}
            title={canResign ? "Сдаться и завершить партию поражением" : "Сдаться можно во время активной партии"}
          >
            Сдаться
          </button>

          {/*
           * Разбор доступен и после того, как итоговую карточку закрыли
           * кликом по фону: кнопка открывает её снова и запускает разбор.
           */}
          {gameResult && (
            <Link
              className="ctrl-btn ctrl-btn--review"
              to={reviewArchiveId ? `/review/game/${reviewArchiveId}` : "/review"}
              target="_blank"
              rel="noopener noreferrer"
            >
              Разобрать партию
            </Link>
          )}
        </div>

      </div>
    </div>
  );
});

export default ChessboardComponent;
