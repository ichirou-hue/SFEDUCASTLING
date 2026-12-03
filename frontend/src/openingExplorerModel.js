// Чистые помощники панели дебютов: их удобно проверять без DOM.

export const START_FEN =
  "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

export function movePercents(move) {
  const white = Number(move?.white) || 0;
  const draws = Number(move?.draws) || 0;
  const black = Number(move?.black) || 0;
  const total = white + draws + black;
  if (!total) return null;
  return {
    white: (white * 100) / total,
    draws: (draws * 100) / total,
    black: (black * 100) / total,
    total,
  };
}

export function formatGames(value) {
  const number = Number(value) || 0;
  if (!number) return "";
  return number.toLocaleString("ru-RU");
}

export function openingTitle(opening) {
  if (!opening) return "";
  return opening.name_ru || opening.name || "";
}

export function explorerSourceNote(data) {
  if (!data) return "";
  // Когда статистика мастеров доступна, подпись источника не нужна:
  // в панели и так есть колонки с партиями и рейтингами.
  if (data.stats_available) return "";
  if (data.moves?.length) {
    return "Статистика Lichess недоступна: показаны линии базы ECO.";
  }
  return "Продолжений для этой позиции нет.";
}

export function lineNotation(path) {
  return (path || []).map((step) => step.san).join(" ");
}

// Подпись доски при наведении на ход: линия текущей позиции плюс ход-предпросмотр.
export function previewNotation(path, move) {
  const base = lineNotation(path);
  if (!move?.san) return base;
  return base ? `${base} ${move.san}` : move.san;
}

// Клетки хода для подсветки: uci = "e2e4" -> { from: "e2", to: "e4" }.
export function moveHighlight(move) {
  const uci = typeof move?.uci === "string" ? move.uci : "";
  if (uci.length < 4) return null;
  return { from: uci.slice(0, 2), to: uci.slice(2, 4) };
}

/*
 * Переход доски в панели дебютов. Показываем не больше одного хода за раз:
 * при смене продолжения сначала откатываемся к позиции линии, и только потом
 * анимируем новый ход. Иначе react-chessboard считает разницу позиций одним
 * шагом и одинаковые фигуры (две пешки) уезжают в одну клетку.
 *
 * Возвращает { shown, view, after }:
 *   shown - что запомнить как «сейчас на доске» (для отката потом);
 *   view  - что показать сразу (или null, если менять нечего);
 *   after - кадр второй фазы (после отката), либо null.
 */
export function boardTransition({
  displayedFen,
  currentFen,
  shown = null,
  preview = null,
  animate = true,
}) {
  const noop = { shown, view: null, after: null };
  if (!displayedFen || !currentFen) return noop;

  const previewFen = preview?.fen || "";
  const atBase = displayedFen === currentFen;
  const remember = previewFen
    ? { uci: preview.uci, fen: preview.fen, parentFen: currentFen }
    : null;
  const highlight = preview ? moveHighlight(preview) : null;

  // Этот ход уже на доске (или уже едет к ней).
  if (previewFen && previewFen === displayedFen) {
    return { shown: remember, view: null, after: null };
  }

  // Без анимации (prefers-reduced-motion) откат не нужен: сразу цель.
  if (!animate) {
    if (!previewFen) {
      return atBase
        ? noop
        : { shown: null, view: { fen: currentFen, animated: false, highlight: null }, after: null };
    }
    return {
      shown: remember,
      view: { fen: previewFen, animated: false, highlight },
      after: null,
    };
  }

  if (!previewFen) {
    if (atBase) return { shown: null, view: null, after: null };
    // Возврат анимируем только на один ход назад, иначе - мгновенный прыжок.
    const animated = Boolean(shown) && shown.parentFen === currentFen;
    return {
      shown: null,
      view: { fen: currentFen, animated, highlight: null },
      after: null,
    };
  }

  if (atBase) {
    return {
      shown: remember,
      view: { fen: previewFen, animated: true, highlight },
      after: null,
    };
  }

  // На доске другое продолжение: сначала откат, затем новый ход.
  return {
    shown: remember,
    view: { fen: currentFen, animated: true, highlight: null },
    after: { fen: previewFen, animated: true, highlight },
  };
}

// Ширина доски в панели дебютов. Раскладка двухколоночная, поэтому кроме
// ширины окна учитываем высоту: шапка с бейджем ECO, полоса поиска, подвал,
// отступы оверлея и панели плюс подпись хода и строка кнопок под доской
// в сумме съедают около 275px.
// Границы одноколоночной раскладки продублированы в CSS (OpeningExplorer.css,
// медиазапрос ниже) - менять их нужно вместе.
export const EXPLORER_BOARD_MIN = 300;
export const EXPLORER_BOARD_MAX = 780;
// На узких экранах панель в одну колонку, поэтому доска может быть шире.
export const EXPLORER_BOARD_MAX_NARROW = 640;
// Отступы оверлея/панели/скроллбар в одноколоночной раскладке.
const NARROW_CHROME_WIDTH = 66;
// Шапка, поиск, подвал и отступы в одноколоночной раскладке.
const NARROW_CHROME_HEIGHT = 238;
// Те же пороги, что в медиазапросе (max-width: 760px), (max-height: 520px).
const NARROW_MAX_WIDTH = 760;
const NARROW_MAX_HEIGHT = 520;

export function explorerBoardWidth({ width, height } = {}) {
  const viewportWidth = Number(width) || 0;
  const viewportHeight = Number(height) || 0;
  if (!viewportWidth || !viewportHeight) return 380;

  // Одна колонка: узкое окно или ландшафтный телефон (по высоте не уместить
  // две колонки). Доска по ширине окна, но не выше экрана.
  if (viewportWidth <= NARROW_MAX_WIDTH || viewportHeight <= NARROW_MAX_HEIGHT) {
    return Math.max(
      240,
      Math.min(
        EXPLORER_BOARD_MAX_NARROW,
        Math.round(viewportWidth - NARROW_CHROME_WIDTH),
        Math.round(viewportHeight - NARROW_CHROME_HEIGHT),
      ),
    );
  }

  const panel = Math.min(1560, viewportWidth - 24);
  const byWidth = panel - 496; // отступы панели, зазор и минимальная колонка линий
  const byHeight = viewportHeight - 275;
  return Math.max(EXPLORER_BOARD_MIN, Math.min(EXPLORER_BOARD_MAX, byWidth, byHeight));
}

// Топовое продолжение позиции: бэкенд отдаёт top_move/top_line,
// но для старых ответов остаётся запасной вариант - самый частый ход.
export function topContinuation(data) {
  const move = data?.top_move || (Array.isArray(data?.moves) ? data.moves[0] : null) || null;
  if (!move || !move.san) return null;
  const line = Array.isArray(data?.top_line) ? data.top_line.filter(Boolean) : [];
  return { move, line, san: move.san, name: move.name_ru || move.name || "" };
}
