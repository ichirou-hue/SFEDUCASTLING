import { useEffect, useRef } from "react";
import {
  continuationRows,
  deviationMoveLabel,
  halfMovesWord,
  mainLineInfo,
  openingTitle,
  theoryProgressLabel,
} from "../reviewOpening.js";

/*
 * Дебютный слой «Разбора партии» (вариант B): вкладки «Ходы / Дебют /
 * Тренер» в панели ходов. Компоненты только показывают данные слоя,
 * запросы и состояние держит GameReviewPage.
 */

export const REVIEW_TABS = [
  { key: "moves", label: "Ходы" },
  { key: "opening", label: "Дебют" },
  { key: "coach", label: "Тренер" },
];

export const tabPanelId = (key) => `review-panel-${key}`;
export const tabButtonId = (key) => `review-tab-${key}`;

const COACH_LABELS = {
  summary: "Тренер · дебют",
  theory: "Тренер · теория",
  deviation: "Тренер · отклонение",
  explain: "Тренер · объяснение",
  note: "Тренер · дебют",
};

export function ReviewTabs({ active, onChange, coachCount = 0 }) {
  const refs = useRef([]);

  function selectByIndex(index) {
    const next = REVIEW_TABS[(index + REVIEW_TABS.length) % REVIEW_TABS.length];
    onChange(next.key);
    refs.current[REVIEW_TABS.indexOf(next)]?.focus();
  }

  function handleKeyDown(event, index) {
    if (event.key === "ArrowRight") {
      event.preventDefault();
      selectByIndex(index + 1);
    } else if (event.key === "ArrowLeft") {
      event.preventDefault();
      selectByIndex(index - 1);
    } else if (event.key === "Home") {
      event.preventDefault();
      selectByIndex(0);
    } else if (event.key === "End") {
      event.preventDefault();
      selectByIndex(REVIEW_TABS.length - 1);
    }
  }

  return (
    <div className="review-tabs" role="tablist" aria-label="Разделы разбора">
      {REVIEW_TABS.map((tab, index) => {
        const selected = tab.key === active;
        return (
          <button
            key={tab.key}
            type="button"
            role="tab"
            id={tabButtonId(tab.key)}
            aria-selected={selected}
            aria-controls={tabPanelId(tab.key)}
            tabIndex={selected ? 0 : -1}
            ref={(node) => { refs.current[index] = node; }}
            className={`review-tab${selected ? " is-active" : ""}`}
            aria-label={tab.key === "coach" && coachCount > 0 ? `${tab.label}, сообщений: ${coachCount}` : undefined}
            onClick={() => onChange(tab.key)}
            onKeyDown={(event) => handleKeyDown(event, index)}
          >
            {tab.label}
            {tab.key === "coach" && coachCount > 0 && <span aria-hidden="true">{coachCount}</span>}
          </button>
        );
      })}
    </div>
  );
}

export function OpeningChip({ layer, totalPlies, onOpen }) {
  if (!layer?.available || !layer.opening) return null;
  const title = openingTitle(layer);
  if (!title) return null;
  const progress = theoryProgressLabel(layer, totalPlies);
  const parts = [];
  if (progress) parts.push(progress);
  if (layer.deviation) parts.push(`отклонение ${deviationMoveLabel(layer.deviation)}`);
  else if (layer.in_book) parts.push("партия в книге");
  return (
    <button
      type="button"
      className="review-opening-chip"
      onClick={onOpen}
      aria-label={`Открыть вкладку «Дебют»: ${title}`}
    >
      {layer.opening.eco && <span className="review-opening-eco">{layer.opening.eco}</span>}
      <span className="review-opening-chip-text">
        <strong>{layer.opening.name_ru || layer.opening.name}</strong>
        <small>{parts.join(" · ")}</small>
      </span>
      <span className="review-opening-chip-arrow" aria-hidden="true">→</span>
    </button>
  );
}

export function OpeningTab({ layer, loading, totalPlies }) {
  if (loading && !layer) {
    return <p className="review-opening-status">Загружаем дебютный слой…</p>;
  }
  if (!layer) {
    return <p className="review-opening-status">Дебютный слой недоступен.</p>;
  }
  if (layer.error || layer.notice) {
    return <p className="review-opening-status">{layer.error || layer.notice}</p>;
  }
  if (!layer.available) {
    return <p className="review-opening-status">Дебютный слой недоступен для этой партии.</p>;
  }

  const title = openingTitle(layer);
  const theoryPlies = Number(layer.theory_plies) || 0;
  const totalPliesNumber = Number(totalPlies) || 0;
  const total = totalPliesNumber || theoryPlies || 1;
  const pct = Math.min(100, Math.round((theoryPlies / Math.max(1, total)) * 1000) / 10);
  const deviation = layer.deviation;
  const rows = continuationRows(deviation);
  const hasStats = rows.some((row) => row.games > 0);
  const complete = !deviation && layer.in_book && theoryPlies >= totalPliesNumber && totalPliesNumber > 0;
  const mainLine = mainLineInfo(layer);

  return (
    <div className="review-opening-tab">
      {title && (
        <div className="review-opening-name">
          <h3 className="review-opening-title">{layer.opening?.name_ru || layer.opening?.name}</h3>
          {layer.opening?.eco && <span className="review-opening-eco">{layer.opening.eco}</span>}
        </div>
      )}
      {totalPliesNumber > 0 && (
        <>
          <p className="review-opening-sub">
            По теории: <strong>{theoryPlies} из {totalPliesNumber}</strong> {halfMovesWord(totalPliesNumber)}
          </p>
          <div
            className="review-opening-progress"
            role="progressbar"
            aria-label="Доля полуходов по теории"
            aria-valuemin={0}
            aria-valuemax={totalPliesNumber}
            aria-valuenow={theoryPlies}
            aria-valuetext={`${theoryPlies} из ${totalPliesNumber} ${halfMovesWord(totalPliesNumber)}`}
          >
            <i style={{ width: `${pct}%` }} />
          </div>
        </>
      )}

      {deviation ? (
        <p className="review-opening-deviation">
          <span className="review-theory-tag review-theory-tag--deviation">≠ Теория</span>
          <span>
            {deviationMoveLabel(deviation)} — выход из книги. Ожидался
            <b> {deviation.expected_san || "—"}</b>
            {deviation.expected_share != null && (deviation.expected_games || 0) > 0
              ? ` (${deviation.expected_share}% партий мастеров)`
              : ""}
            .
          </span>
        </p>
      ) : complete ? (
        <div className="review-opening-all">
          <span className="review-opening-all-check" aria-hidden="true">✓</span>
          <h3>Партия полностью прошла по теории</h3>
          <p>{title} · {theoryPlies} из {totalPliesNumber} {halfMovesWord(totalPliesNumber)} по книге.</p>
        </div>
      ) : (
        <p className="review-opening-status">{layer.summary}</p>
      )}

      {deviation && rows.length > 0 && (
        <div className="review-opening-table-wrap">
          <table className="review-cont-table">
            <caption>
              {hasStats
                ? `Вместо ${deviationMoveLabel(deviation)} · доля партий мастеров`
                : `Вместо ${deviationMoveLabel(deviation)} · книга дебютов`}
            </caption>
            {hasStats && (
              <thead>
                <tr>
                  <th scope="col">Ход</th>
                  <th scope="col">Мастера</th>
                  <th scope="col">Белые · ничьи · чёрные</th>
                </tr>
              </thead>
            )}
            <tbody>
              {rows.map((row) => (
                <tr key={row.key} className={row.expected ? "is-best" : ""}>
                  <th scope="row">
                    <span className="review-cont-move">{row.san}</span>
                    {row.expected && <span className="review-cont-best">★ Ожидаемый</span>}
                  </th>
                  {hasStats && (
                    <td className="num">
                      <span className="review-cont-pct">{row.share}</span>
                      <span className="review-cont-bar" aria-hidden="true">
                        <i style={{ width: `${row.shareValue}%` }} />
                      </span>
                    </td>
                  )}
                  {hasStats && (
                    <td className="res">
                      <span className="review-cont-seg" aria-hidden="true">
                        <i className="w" style={{ flex: row.whiteValue || 0.001 }} />
                        <i className="d" style={{ flex: row.drawValue || 0.001 }} />
                        <i className="b" style={{ flex: row.blackValue || 0.001 }} />
                      </span>
                      <span className="review-cont-res-num" title={`Белые ${row.white}, ничьи ${row.draw}, чёрные ${row.black}`}>
                        {row.white} / {row.draw} / {row.black}
                      </span>
                    </td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {mainLine && (
        <div className="review-opening-mainline">
          <h4>Основная линия</h4>
          {mainLine.name && <p className="review-opening-mainline-name">{mainLine.name}</p>}
          <p className="review-opening-mainline-pgn">{mainLine.pgn}</p>
          {mainLine.meta && <small>{mainLine.meta}</small>}
        </div>
      )}
    </div>
  );
}

export function TheoryHint({ entry, deviation, notice, onExplain, explaining, explained }) {
  if (!entry?.is_deviation) return null;
  const expected = deviation?.expected_san || entry.expected_san || "";
  const share = deviation?.expected_share;
  const games = Number(deviation?.expected_games) || 0;
  const label = deviation ? deviationMoveLabel(deviation) : `${entry.move_no}${entry.side === "w" ? "." : "..."} ${entry.san}`;
  let body = `${label} — выход из книги.`;
  if (expected) {
    body += ` Чаще играют ${expected}`;
    body += share != null && games > 0 ? ` (${share}% партий мастеров).` : ".";
  }
  return (
    <div className="review-theory-hint">
      <div>
        <strong>{notice || "Отклонение от теории"}</strong>
        <p role="status">{body}</p>
      </div>
      <button type="button" onClick={onExplain} disabled={explaining || explained}>
        {explained ? "Объяснено" : explaining ? "Объясняем…" : "Объяснить ход"}
      </button>
    </div>
  );
}

export function CoachLog({ messages, currentLabel, onExplain, explaining, canExplain, explained, active = true }) {
  const logRef = useRef(null);

  // Лента растёт вниз: новое сообщение (особенно долгожданное объяснение)
  // должно оказаться в видимой области, а не под скроллом. Когда вкладка
  // скрыта (display:none), прокручивать нечего — догоняем при её показе.
  useEffect(() => {
    if (!active) return;
    const node = logRef.current;
    if (node) node.scrollTop = node.scrollHeight;
  }, [active, messages.length, explaining]);

  return (
    <div className="review-coach">
      <div className="review-coach-log" role="log" aria-live="polite" aria-label="Сообщения тренера" ref={logRef}>
        {messages.length === 0 && !explaining && (
          <p className="review-opening-status">
            Выберите ход партии — тренер прокомментирует дебютную фазу.
          </p>
        )}
        {messages.map((message) => (
          <div key={message.id} className={`review-coach-msg review-coach-msg--${message.kind}`}>
            <span className="review-coach-avatar" aria-hidden="true">Т</span>
            <div className="review-coach-body">
              <span className="review-coach-meta">
                {COACH_LABELS[message.kind] || "Тренер"}
                {message.moveLabel ? ` · ${message.moveLabel}` : ""}
              </span>
              <p>{message.text}</p>
            </div>
          </div>
        ))}
        {explaining && (
          <div className="review-coach-msg review-coach-msg--explain">
            <span className="review-coach-avatar" aria-hidden="true">Т</span>
            <div className="review-coach-body">
              <span className="review-coach-meta">Тренер · объяснение</span>
              <p>Тренер печатает…</p>
            </div>
          </div>
        )}
      </div>
      <div className="review-coach-compose">
        <span className="review-coach-current">{currentLabel}</span>
        <button type="button" onClick={onExplain} disabled={!canExplain || explaining || explained}>
          {explained ? "Объяснено" : explaining ? "Объясняем…" : "Объяснить ход"}
        </button>
      </div>
    </div>
  );
}
