import { useState, useRef, useEffect, useLayoutEffect, useMemo } from "react";
import { Chess } from "chess.js";
import {
  askLLM,
  fetchOpeningExplorer,
  fetchOpenings,
} from "../api.js";
import { isStartingPosition } from "../chessStatus.js";
import { topContinuation } from "../openingExplorerModel.js";
import {
  SEARCH_LIMIT,
  buildOpeningCatalog,
  ecoVolume,
  enterCatalogTarget,
  groupByVolume,
  highlightParts,
  normalizeQuery,
  searchOpeningLines,
  splitNotation,
  stepCatalogActive,
} from "../openingCatalog.js";
import formatMarkdown from "../formatMarkdown.js";
import useChatAutoScroll from "../useChatAutoScroll.js";
import MiniBoard from "./MiniBoard.jsx";
import ChatCollapsedStrip from "./ChatCollapsedStrip.jsx";
import ChatCollapseIcon from "./ChatCollapseIcon.jsx";

const GREETING_ONLY = /^(привет|здравствуй|хай|hello|hi|hey|пока|до свидания|спасибо|благодарю)$/i;
const CHESS_MARKERS = /позиц|ход|фигур|ферз|конь|ладь|пешк|слон|рокир|мат|шах|взят|игр|доск|парти|elo|rating|уровн|помоги|объясни|что делать|чем ход|лучш|ход\b|uci|fen|дебют/i;

function classifyLocal(text) {
  if (GREETING_ONLY.test(text.trim())) return "greeting";
  if (CHESS_MARKERS.test(text)) return "chess";
  return "unknown";
}

const STOCKFISH_GREEN = "rgba(0, 150, 50, 0.85)";
const MAIA_ORANGE = "rgba(220, 120, 20, 0.9)";
const OPENING_BLUE = "rgba(45, 110, 200, 0.85)";

// Ширина свёрнутой полосы чата: должна совпадать с третьей колонкой
// .main-area в style.css.
const COLLAPSED_CHAT_WIDTH = 48;

/*
 * Стрелки для мини-доски подсказки Stockfish:
 * зелёная - объективно лучший ход, оранжевая - ход Maia3,
 * если движки разошлись.
 */
function buildHintArrows(hintMessage) {
  const arrows = [];

  if (hintMessage?.stockfishArrow?.from && hintMessage?.stockfishArrow?.to) {
    arrows.push({ ...hintMessage.stockfishArrow, color: STOCKFISH_GREEN });
  }

  if (
    hintMessage?.maiaArrow?.from &&
    hintMessage?.maiaArrow?.to &&
    (!hintMessage.stockfishArrow ||
      hintMessage.maiaArrow.from !== hintMessage.stockfishArrow.from ||
      hintMessage.maiaArrow.to !== hintMessage.stockfishArrow.to)
  ) {
    arrows.push({ ...hintMessage.maiaArrow, color: MAIA_ORANGE, role: "maia" });
  }

  return arrows;
}

/*
 * Подсветка совпадения в строке каталога: найденный кусок оборачивается
 * в <mark>, остальное остаётся текстом. Пустой запрос - строка как есть.
 */
function renderHighlighted(text, query) {
  return highlightParts(text, query).map((part, index) => (
    part.hit ? (
      <mark className="chat-catalog-hit" key={index}>{part.text}</mark>
    ) : (
      <span key={index}>{part.text}</span>
    )
  ));
}

/*
 * Ходы линии для показа: номер хода приглушается, сам ход набирается
 * моноширинным, совпадение с поиском уже размечено в кусках токена.
 */
function renderNotation(pgn, query) {
  const tokens = splitNotation(pgn, query);
  return tokens.flatMap((token, index) => {
    const node = (
      <span
        key={`token-${index}`}
        className={token.kind === "number" ? "chat-catalog-moveno" : "chat-catalog-san"}
      >
        {token.parts.map((part, partIndex) => (
          part.hit ? (
            <mark className="chat-catalog-hit" key={partIndex}>{part.text}</mark>
          ) : (
            <span key={partIndex}>{part.text}</span>
          )
        ))}
      </span>
    );
    return index < tokens.length - 1 ? [node, " "] : [node];
  });
}

/* UCI-ход из базы знаний (e2e4) → SAN для показа человеку (e4). */
function uciToSan(fen, uci) {
  try {
    const game = new Chess(fen);
    const move = game.move({
      from: uci.slice(0, 2),
      to: uci.slice(2, 4),
      promotion: uci.slice(4, 5) || "q",
    });
    return move?.san || uci;
  } catch {
    return uci;
  }
}

export default function ChatPanel({
  active = true,
  onAnalyze,
  onOpenExplorer,
  onLoadOpening,
  hintMessage,
  currentFen,
  currentMoves,
  isComparing,
  hintUsage = null,
  collapsed = false,
  onToggleCollapsed,
  boardOrientation = "white",
}) {
  const [messages, setMessages] = useState([
    {
      role: "ai",
      text: "Добро пожаловать в SFEDUCASTLING! Сделайте первый ход, и я начну анализ вашей партии.",
    },
  ]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const messagesListRef = useChatAutoScroll(messages);
  const lastHintMessageIdRef = useRef(null);
  const openingLoadingRef = useRef(false);
  const rootRef = useRef(null);
  // Ширина панели в развёрнутом виде: с неё начинается анимация сворачивания.
  const naturalWidthRef = useRef(0);
  // Ширина, на которой анимацию прервали повторным кликом: следующий
  // проезд начинаем ровно оттуда, без скачка.
  const interruptedRef = useRef(0);
  // Предыдущее состояние чата: первый рендер (и повторный вызов эффекта
  // в StrictMode) не анимируем - панель уже нужной ширины.
  const prevCollapsedRef = useRef(collapsed);

  // Каталог дебютов: грузим лениво при первом открытии (ответ ~3 МБ),
  // поэтому держим его в состоянии и переиспользуем.
  const [catalogOpen, setCatalogOpen] = useState(false);
  const [catalog, setCatalog] = useState(null);
  const [catalogLoading, setCatalogLoading] = useState(false);
  const [catalogError, setCatalogError] = useState(null);
  const [catalogQuery, setCatalogQuery] = useState("");
  // Строка, выбранная стрелками: -1 - выбор только мышью/Enter при
  // единственном результате.
  const [catalogActive, setCatalogActive] = useState(-1);
  const catalogRef = useRef(null);
  const catalogListRef = useRef(null);
  const catalogSearchRef = useRef(null);
  const catalogToggleRef = useRef(null);
  // Было ли окно каталога открыто на прошлом рендере: нужно, чтобы вернуть
  // фокус на кнопку-переключатель ровно один раз при закрытии.
  const catalogWasOpenRef = useRef(false);

  /*
   * Плавное сворачивание/разворачивание: ширина колонки едет к новому
   * значению, а строка пересчитывается на каждом кадре - доска и шкала
   * оценки съезжают вместе с ней. Ширина в развёрнутом виде задана
   * грид-треком и зависит от окна, поэтому запоминаем её замером, а не
   * константой.
   */
  useEffect(() => {
    const el = rootRef.current;

    if (!el || collapsed) {
      return undefined;
    }

    const remember = () => {
      if (el.classList.contains("chat-section--sliding")) return;
      const width = el.getBoundingClientRect().width;
      if (width > 0) naturalWidthRef.current = width;
    };

    remember();

    const observer = new ResizeObserver(remember);
    observer.observe(el);

    return () => observer.disconnect();
  }, [collapsed]);

  useLayoutEffect(() => {
    const el = rootRef.current;
    const layout = el?.parentElement;

    if (!el || !layout) {
      return undefined;
    }

    /*
     * Возвращаем панель и сетку в исходное состояние. Ширину колонки
     * анимируем не у самой панели, а у грид-контейнера: только так
     * соседняя колонка с доской пересчитывается на каждом кадре.
     */
    const reset = () => {
      el.classList.remove("chat-section--sliding", "chat-section--reveal");
      el.style.flex = "";
      el.style.width = "";
      el.style.minWidth = "";
      el.style.maxWidth = "";
      delete el.dataset.chatTargetWidth;
      layout.style.gridTemplateColumns = "";
    };

    // Первый рендер не анимируем: панель и так уже нужной ширины.
    // Сравнение с прошлым состоянием заодно гасит повторный запуск
    // layout-эффекта в StrictMode.
    if (prevCollapsedRef.current === collapsed) {
      return undefined;
    }
    prevCollapsedRef.current = collapsed;

    if (window.matchMedia("(max-width: 1450px)").matches) {
      reset();
      return undefined;
    }

    // Снимаем остатки прошлой анимации, иначе замерим не ту ширину.
    reset();

    /*
     * Целевую ширину нельзя брать из замера в свёрнутом состоянии:
     * в первом кадре колонка ещё может быть старой ширины. Поэтому
     * для сворачивания она известна (48px), а для разворачивания
     * берём реально отрисованную ширину развёрнутой панели.
     */
    const measured = el.getBoundingClientRect().width;
    const target = collapsed ? COLLAPSED_CHAT_WIDTH : measured;
    const natural = collapsed ? naturalWidthRef.current : measured;
    const from =
      interruptedRef.current || (collapsed ? natural : COLLAPSED_CHAT_WIDTH);

    interruptedRef.current = 0;

    if (!from || !target || Math.abs(target - from) < 1) {
      if (!collapsed && measured > 0) {
        naturalWidthRef.current = measured;
      }
      return undefined;
    }

    const reduceMotion =
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const duration = reduceMotion ? 0 : 340;
    const easing = "cubic-bezier(0.4, 0, 0.2, 1)";

    /*
     * Первую колонку (история ходов) оставляем как есть, средняя
     * остаётся гибкой и забирает освободившуюся ширину, а третья
     * едет между значениями. Это тот же приём, что и на странице
     * задач (см. PuzzlesPage.jsx).
     */
    const firstCol = getComputedStyle(layout).gridTemplateColumns.split(" ")[0];
    const track = (width) => `${firstCol} minmax(0, 1fr) ${width}px`;

    el.classList.add("chat-section--sliding");
    // По этому значению Chessboard считает итоговый размер доски,
    // пока колонки ещё едут.
    el.dataset.chatTargetWidth = String(Math.round(target));

    const animation = layout.animate(
      [
        { gridTemplateColumns: track(from) },
        { gridTemplateColumns: track(target) },
      ],
      { duration, easing }
    );

    const finish = () => {
      reset();
      el.classList.add("chat-section--reveal");

      if (!collapsed) {
        naturalWidthRef.current = el.getBoundingClientRect().width;
      }

      window.setTimeout(() => {
        el.classList.remove("chat-section--reveal");
      }, 260);
    };

    animation.addEventListener("finish", finish, { once: true });

    return () => {
      if (animation.playState === "running") {
        /*
         * Ширину прерванной анимации берём у грид-колонки, а не у
         * панели: при переключении разметки старый DOM-узел уже
         * может быть откреплён.
         */
        const columns = getComputedStyle(layout).gridTemplateColumns.split(" ");
        const current = parseFloat(columns[columns.length - 1]);
        if (current > 0) {
          interruptedRef.current = current;
        }
      }

      animation.cancel();
    };
  }, [collapsed]);


  /*
   * ============================================================
   * ПОДСКАЗКА STOCKFISH
   * ============================================================
   *
   * hintMessage приходит из ChessBoard через родительский компонент.
   *
   * Он появляется только после нажатия кнопки "Лучший ход".
   */

  useEffect(() => {
  if (!hintMessage?.text) {
    return;
  }

  /*
   * Защита от повторного добавления одного и того же
   * сообщения при повторном рендере компонента.
   */
  if (
    lastHintMessageIdRef.current ===
    hintMessage.id
  ) {
    return;
  }

  lastHintMessageIdRef.current =
    hintMessage.id;

  setMessages((prev) => [
    ...prev,
    {
      role: "ai",
      text: hintMessage.text,
      fen: hintMessage.fen || null,
      arrow: hintMessage.stockfishArrow || null,
      arrows: buildHintArrows(hintMessage),
    },
  ]);
  }, [hintMessage]);

  const addMessage = (role, text, fen = null, arrows = null) => {
    setMessages((prev) => [...prev, { role, text, fen, arrows }]);
  };

  /*
   * Что показать в каталоге: пустой запрос - семейства дебютов, иначе
   * результаты поиска по всем линиям. И в том и в другом случае список
   * разложен по томам ECO (A..E), а плоский массив нужен для навигации
   * стрелками: индекс строки в разметке совпадает с индексом здесь.
   */
  const catalogView = useMemo(() => {
    if (!catalog) {
      return { groups: [], flat: [], total: 0, shown: 0, searching: false };
    }

    const searching = Boolean(normalizeQuery(catalogQuery));
    let groups;
    let total;

    if (searching) {
      const found = searchOpeningLines(catalog.lines, catalogQuery, SEARCH_LIMIT);
      groups = found.groups;
      total = found.total;
    } else {
      groups = groupByVolume(catalog.families);
      total = catalog.families.length;
    }

    let index = 0;
    const flat = [];
    const indexedGroups = groups.map((group) => ({
      ...group,
      items: group.items.map((opening) => {
        const item = { opening, index };
        flat.push(opening);
        index += 1;
        return item;
      }),
    }));

    return {
      groups: indexedGroups,
      flat,
      total,
      shown: flat.length,
      searching,
    };
  }, [catalog, catalogQuery]);

  const openCatalog = async () => {
    setCatalogOpen(true);
    setCatalogQuery("");
    setCatalogActive(-1);
    if (catalog || catalogLoading) return;

    setCatalogLoading(true);
    setCatalogError(null);
    try {
      const data = await fetchOpenings();
      const openings = Array.isArray(data?.openings) ? data.openings : [];
      if (openings.length === 0) {
        setCatalogError(data?.error || "Каталог дебютов пуст.");
        return;
      }
      setCatalog(buildOpeningCatalog(openings));
    } catch {
      setCatalogError("Не удалось загрузить каталог дебютов.");
    } finally {
      setCatalogLoading(false);
    }
  };

  const handlePickOpening = (opening) => {
    setCatalogOpen(false);
    setCatalogQuery("");
    setCatalogActive(-1);

    const title = opening.name_ru || opening.name;
    const lines = [`**${title}**${opening.eco ? ` (${opening.eco})` : ""}`];
    if (opening.name_ru && opening.name && opening.name_ru !== opening.name) {
      lines.push(`*${opening.name}*`);
    }
    if (opening.pgn) {
      lines.push(`Линия: ${opening.pgn}`);
    }
    // Финальная позиция линии - на мини-доске в сообщении. Пустая строка
    // между блоками: иначе "Линия:" прилипает к названию в одном абзаце.
    addMessage("ai", lines.join("\n\n"), opening.fen || null);
  };

  /*
   * Escape работает независимо от того, где фокус: сначала очищает
   * запрос, и только следующее нажатие закрывает каталог (сам чат при
   * этом не сворачивается).
   */
  useEffect(() => {
    if (!active || !catalogOpen) return undefined;
    const handleKeyDown = (event) => {
      if (event.key !== "Escape") return;
      if (normalizeQuery(catalogQuery)) {
        setCatalogQuery("");
        setCatalogActive(-1);
        catalogSearchRef.current?.focus({ preventScroll: true });
        return;
      }
      setCatalogOpen(false);
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [catalogOpen, active, catalogQuery]);

  /*
   * Открыли каталог - курсор сразу в поиске: можно печатать с ходу.
   * Закрыли - фокус возвращается на кнопку-переключатель в шапке, а не
   * проваливается в body.
   */
  useEffect(() => {
    if (catalogOpen) {
      catalogWasOpenRef.current = true;
      catalogSearchRef.current?.focus({ preventScroll: true });
      return;
    }
    if (catalogWasOpenRef.current) {
      catalogWasOpenRef.current = false;
      catalogToggleRef.current?.focus({ preventScroll: true });
    }
  }, [catalogOpen]);

  // Новый запрос - список начинаем с начала, а не с середины старой выдачи.
  useEffect(() => {
    if (catalogListRef.current) catalogListRef.current.scrollTop = 0;
  }, [catalogQuery]);

  // Строка, выбранная стрелками, должна оставаться на виду в списке.
  useEffect(() => {
    if (!catalogOpen || catalogActive < 0) return;
    const list = catalogListRef.current;
    const row = list?.querySelector(`[data-catalog-index="${catalogActive}"]`);
    row?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [catalogActive, catalogOpen]);

  /*
   * Клавиатура в поиске: стрелки ходят по строкам, Enter открывает
   * выбранную (а при единственном результате - её же).
   */
  const handleCatalogKeyDown = (event) => {
    const count = catalogView.flat.length;

    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      if (count === 0) return;
      event.preventDefault();
      setCatalogActive((prev) => stepCatalogActive(prev, event.key, count));
      return;
    }

    if (event.key === "Enter") {
      const target = enterCatalogTarget(catalogView.flat, catalogActive);
      if (!target) return;
      event.preventDefault();
      handlePickOpening(target);
    }
  };

  /*
   * Диалог модальный: Tab и Shift+Tab ходят по кругу внутри каталога и не
   * уводят фокус в чат под ним. Строки списка из обхода исключены
   * (tabIndex=-1): по ним ходят стрелками.
   */
  const handleCatalogTrap = (event) => {
    if (event.key !== "Tab") return;
    const root = catalogRef.current;
    if (!root) return;

    const focusable = [...root.querySelectorAll("button, input")].filter(
      (element) => !element.disabled && element.tabIndex >= 0,
    );
    if (focusable.length === 0) return;

    const first = focusable[0];
    const last = focusable[focusable.length - 1];
    const current = document.activeElement;

    if (event.shiftKey && (current === first || current === root)) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && current === last) {
      event.preventDefault();
      first.focus();
    }
  };

  const clearCatalogQuery = () => {
    setCatalogQuery("");
    setCatalogActive(-1);
    catalogSearchRef.current?.focus({ preventScroll: true });
  };

  /*
   * Дебют из базы знаний: определяем дебют по текущей позиции и
   * показываем карточку прямо в чате.
   */
  const handleShowOpening = async () => {
    if (loading || openingLoadingRef.current) return;
    openingLoadingRef.current = true;
    const fen = (currentFen || "").trim();
    if (!fen) {
      addMessage("ai", "Позиция на доске ещё не определена.");
      openingLoadingRef.current = false;
      return;
    }
    try {
      const data = await fetchOpeningExplorer(fen, 12, currentMoves || []);
      const opening = data?.opening;
      const top = topContinuation(data);
      const title = opening ? `${opening.name_ru || opening.name}${opening.eco ? ` (${opening.eco})` : ""}` :
        (isStartingPosition(fen) ? "Начальная позиция: дебют ещё не определён." : (data?.message || "Дебют не найден."));
      const lines = [title];
      if (top) {
        lines.push(`Топовое продолжение дебюта: **${top.san}**${top.name ? ` - ${top.name}` : ""}.`);
        if (top.line.length > 1) {
          lines.push(`Линия: ${top.line.join(" ")}`);
        }
      }
      // Стрелка и подсветка from/to рисуются на текущей позиции,
      // поэтому в сообщение идёт fen до хода.
      let lastMove = null;
      let arrows = null;
      const uci = top?.move?.uci || "";
      if (uci.length >= 4) {
        const from = uci.slice(0, 2);
        const to = uci.slice(2, 4);
        lastMove = { from, to };
        arrows = [{ from, to, color: OPENING_BLUE }];
      }
      const message = { role: "ai", kind: "opening", text: lines.join("\n"), fen, lastMove, arrows, action: "Выбрать линию" };
      setMessages((prev) => (
        prev[prev.length - 1]?.kind === "opening" ? [...prev.slice(0, -1), message] : [...prev, message]
      ));
    } catch {
      addMessage("ai", "Не удалось загрузить данные о дебюте.");
    } finally {
      openingLoadingRef.current = false;
    }
  };

  const handleSend = async () => {
    const text = input.trim();
    if (!text || loading) return;
    setInput("");
    addMessage("user", text);

    const sanitized = text.replace(/<[^>]*>/g, "");
    const type = classifyLocal(sanitized);

    setLoading(true);
    try {
      const data = await askLLM(
        sanitized,
        currentFen || "",
        currentMoves || [],
        type === "greeting",
      );
      const reply = data.reply || "Не понял вопрос. Спросите о шахматах!";
      addMessage(
        "ai",
        reply,
        data.fen || null,
        data.arrow
          ? [{ ...data.arrow, color: STOCKFISH_GREEN }]
          : null,
      );
    } catch (error) {
      const { status, data } = error.response || {};
      const message = status === 429
        ? (data?.detail === "Дневной лимит исчерпан" ? "Дневной лимит исчерпан" : "Слишком много вопросов. Попробуй через минуту")
        : status === 403 && data?.detail === "Нужно согласие родителя"
          ? "Для чата нужно согласие родителя"
          : "Не удалось получить ответ. Попробуй ещё раз";
      addMessage("ai", message);
      setInput((draft) => draft || text);
    } finally {
      setLoading(false);
    }
  };

  /*
   * Свёрнутый чат: узкая стеклянная полоса во всю высоту колонки.
   * История сообщений не теряется: компонент не размонтируется,
   * меняется только разметка.
   */
  if (collapsed) {
    return (
      <div className="chat-section chat-section--collapsed" ref={rootRef}>
        <ChatCollapsedStrip onExpand={onToggleCollapsed} />
      </div>
    );
  }

  return (
    <div className="chat-section" ref={rootRef}>
      <div className="chat-header">
        <div className="chat-avatar">
          <span className="chat-avatar-glyph" aria-hidden="true">♘</span>
        </div>
        <div className="chat-title-block">
          <h2 className="chat-panel-title">Шахматный гуру</h2>
        </div>
        <div className="chat-header-actions">
          <button
            ref={catalogToggleRef}
            type="button"
            className="chat-collapse-btn chat-catalog-toggle"
            onClick={() => (catalogOpen ? setCatalogOpen(false) : openCatalog())}
            title="Каталог дебютов"
            aria-label={catalogOpen ? "Закрыть каталог дебютов" : "Открыть каталог дебютов"}
            aria-expanded={catalogOpen}
            aria-controls="chat-catalog-dialog"
          >
            ♜
          </button>
          <button
            type="button"
            className="chat-collapse-btn"
            onClick={() => {
              // Свёрнутая панель каталог не показывает - закрываем его,
              // чтобы при разворачивании не остался скрытый оверлей.
              setCatalogOpen(false);
              onToggleCollapsed();
            }}
            title="Свернуть чат"
            aria-label="Свернуть чат"
            aria-expanded={true}
          >
            <ChatCollapseIcon />
          </button>
        </div>
      </div>

      {catalogOpen && (
        <div
          className="chat-catalog"
          id="chat-catalog-dialog"
          role="dialog"
          aria-modal="true"
          aria-label="Каталог дебютов"
          ref={catalogRef}
          onKeyDown={handleCatalogTrap}
        >
          <div className="chat-catalog-header">
            <div className="chat-catalog-title">
              <strong>Каталог дебютов</strong>
              {catalog && !catalogLoading && !catalogError && (
                <span
                  className="chat-catalog-count"
                  aria-live="polite"
                  title={
                    catalogView.searching
                      ? `Найдено: ${catalogView.total} из ${catalog.totalLines} линий`
                      : `Дебютов: ${catalogView.total}`
                  }
                >
                  {catalogView.total}
                </span>
              )}
            </div>
            <button
              type="button"
              className="chat-catalog-close"
              onClick={() => setCatalogOpen(false)}
              title="Закрыть каталог"
              aria-label="Закрыть каталог"
            >
              ×
            </button>
          </div>
          <div className="chat-catalog-search-field">
            <svg
              className="chat-catalog-search-icon"
              viewBox="0 0 24 24"
              aria-hidden="true"
              focusable="false"
            >
              <circle
                cx="10.5"
                cy="10.5"
                r="6.5"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.8"
              />
              <path
                d="m15.6 15.6 4.2 4.2"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinecap="round"
              />
            </svg>
            <input
              ref={catalogSearchRef}
              type="text"
              role="combobox"
              className="chat-catalog-search"
              value={catalogQuery}
              onChange={(e) => {
                setCatalogQuery(e.target.value);
                setCatalogActive(-1);
              }}
              onKeyDown={handleCatalogKeyDown}
              placeholder="Название, ECO или ходы"
              aria-label="Поиск дебюта"
              aria-autocomplete="list"
              aria-expanded={catalogView.shown > 0}
              aria-controls="chat-catalog-list"
              aria-activedescendant={
                catalogActive >= 0 ? `chat-catalog-option-${catalogActive}` : undefined
              }
            />
            {catalogQuery && (
              <button
                type="button"
                className="chat-catalog-clear"
                onClick={clearCatalogQuery}
                title="Очистить поиск"
                aria-label="Очистить поиск"
              >
                ×
              </button>
            )}
          </div>
          {/* Служебные состояния - под поиском, а не внутри listbox:
              скринридер слышит их как status/alert, а не как опции. */}
          {catalogLoading && (
            <div
              className="chat-catalog-note chat-catalog-note--loading"
              role="status"
            >
              Загружаем каталог…
            </div>
          )}
          {catalogError && (
            <div
              className="chat-catalog-note chat-catalog-note--error"
              role="alert"
            >
              {catalogError}
              <button
                type="button"
                className="chat-catalog-retry"
                onClick={openCatalog}
              >
                Повторить
              </button>
            </div>
          )}
          {!catalogLoading && !catalogError && catalogView.shown === 0 && (
            <div className="chat-catalog-note" role="status">
              Ничего не найдено.
            </div>
          )}
          {!catalogLoading &&
            !catalogError &&
            catalogView.searching &&
            catalogView.total > catalogView.shown && (
              <div className="chat-catalog-note chat-catalog-note--hint" role="status">
                Показано {catalogView.shown} из {catalogView.total} — уточните запрос.
              </div>
            )}
          <div
            className="chat-catalog-list"
            id="chat-catalog-list"
            ref={catalogListRef}
            role="listbox"
            aria-label="Дебюты"
          >
            {catalogView.groups.map((group) => (
              <div
                className="chat-catalog-group"
                key={group.letter}
                data-volume={group.letter}
                role="group"
                aria-labelledby={`chat-catalog-volume-${group.letter}`}
              >
                <div
                  className="chat-catalog-group-head"
                  id={`chat-catalog-volume-${group.letter}`}
                  role="presentation"
                >
                  <span className="chat-catalog-volume">{group.letter}</span>
                  <span className="chat-catalog-group-title">{group.title}</span>
                  <span
                    className="chat-catalog-group-count"
                    title={
                      group.total && group.total > group.items.length
                        ? `Показано ${group.items.length} из ${group.total}`
                        : undefined
                    }
                  >
                    {group.total ?? group.items.length}
                  </span>
                </div>
                {group.items.map(({ opening, index }) => {
                  const volume = ecoVolume(opening.eco);
                  const active = index === catalogActive;
                  const displayName = opening.name_ru || opening.name;
                  // Поиск идёт и по английскому названию: если совпадение
                  // только там, показываем его отдельной строкой с подсветкой.
                  const searching = Boolean(normalizeQuery(catalogQuery));
                  const nameMatched =
                    searching && highlightParts(displayName, catalogQuery).some((part) => part.hit);
                  const showAltName =
                    searching &&
                    !nameMatched &&
                    Boolean(opening.name) &&
                    opening.name !== displayName &&
                    highlightParts(opening.name, catalogQuery).some((part) => part.hit);
                  return (
                    <div
                      role="option"
                      aria-selected={active}
                      id={`chat-catalog-option-${index}`}
                      tabIndex={-1}
                      className={`chat-catalog-item${active ? " is-active" : ""}`}
                      key={`${opening.eco}-${opening.name}-${opening.pgn}`}
                      data-volume={volume.letter}
                      data-catalog-index={index}
                      onClick={() => handlePickOpening(opening)}
                      title={
                        opening.name && opening.name !== displayName
                          ? `${displayName} / ${opening.name}${opening.pgn ? ` — ${opening.pgn}` : ""}`
                          : opening.pgn || displayName
                      }
                    >
                      <span className="chat-catalog-eco">
                        {renderHighlighted(opening.eco, catalogQuery)}
                      </span>
                      <span className="chat-catalog-body">
                        <span className="chat-catalog-name">
                          {renderHighlighted(displayName, catalogQuery)}
                        </span>
                        {showAltName && (
                          <span className="chat-catalog-name-alt">
                            {renderHighlighted(opening.name, catalogQuery)}
                          </span>
                        )}
                        {opening.pgn && (
                          <span className="chat-catalog-line">
                            {renderNotation(opening.pgn, catalogQuery)}
                          </span>
                        )}
                      </span>
                    </div>
                  );
                })}
              </div>
            ))}
          </div>
        </div>
      )}

      <div
        className="chat-messages"
        ref={messagesListRef}
        role="log"
        aria-live="polite"
        aria-relevant="additions"
      >
        {messages.map((msg, i) => (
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
                  width={230}
                  lastMove={msg.lastMove}
                  arrows={msg.arrows || (msg.arrow ? [msg.arrow] : null)}
                  // Мини-доска подсказки развёрнута так же, как большая:
                  // иначе та же стрелка Stockfish или Maia3 смотрит в другую
                  // сторону и «не совпадает с подсказкой под доской».
                  orientation={boardOrientation}
                />
              )}
              {msg.action && <button type="button" className="msg-action-btn" onClick={onOpenExplorer}>{msg.action}</button>}
            </div>
          </div>
        ))}

        {loading && (
          <div className="chat-msg">
            <div className="msg-avatar msg-avatar--ai">♞</div>
            <div className="msg-body coach-pending" role="status">Тренер готовит ответ…</div>
          </div>
        )}
      </div>

      <div className="chat-input-area">
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && handleSend()}
          aria-label="Вопрос тренеру"
          placeholder="Задайте вопрос по позиции..."
        />
        <button onClick={handleSend} disabled={loading || !input.trim()}>
          Отправить
        </button>
      </div>

      <div className="chat-bottom-actions">
        <button
          type="button"
          className="chat-opening-btn"
          onClick={handleShowOpening}
          disabled={loading}
          title="Определить дебют по текущей позиции"
        >
          ♟ Определить дебют
        </button>
        <button
          type="button"
          className="chat-opening-btn"
          onClick={onAnalyze}
          disabled={isComparing}
          title="Показать лучший ход в текущей позиции"
        >
          {isComparing ? "Анализ..." : "Подсказка"}
        </button>
      </div>
      {/*
        Счётчик подсказок: одна строка мелким текстом, без плашки.
        Число приходит с сервера, а не считается на клиенте.
      */}
      {hintUsage && (
        <div className="chat-hint-usage" aria-live="polite">
          {hintUsage.limited
            ? `Подсказок: ${hintUsage.used}. Партия пойдёт без зачёта уровня.`
            : `Подсказок: ${hintUsage.used} из ${hintUsage.limit}`}
        </div>
      )}
    </div>
  );
}
