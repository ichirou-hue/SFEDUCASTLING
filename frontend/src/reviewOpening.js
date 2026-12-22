/*
 * Дебютный слой разбора: чистые помощники для отображения.
 *
 * Данные приходят с backend (/api/review/opening): какие полуходы шли по
 * теории, где первое отклонение, какой ход ожидался и какие продолжения
 * популярны. Здесь только преобразование к виду для UI — так же, как
 * reviewEval.js для оценок Stockfish.
 */

// Карта «номер полухода (с 1) -> запись дебютного слоя».
export function theoryByPly(layer) {
  const map = new Map();
  if (!layer?.available || !Array.isArray(layer.plies)) return map;
  for (const entry of layer.plies) {
    if (entry && Number.isFinite(entry.ply)) map.set(entry.ply, entry);
  }
  return map;
}

// Метка хода в списке партии: теория, отклонение или выход за книгу.
export function moveTheoryTag(entry) {
  if (!entry) return null;
  if (entry.is_deviation) return { kind: "deviation", label: "≠ Теория" };
  if (entry.in_book) return { kind: "theory", label: "Теория" };
  return { kind: "beyond", label: "Вне книги" };
}

// Мягкая подсказка «Ожидался ход: ...» для первого отклонения.
export function deviationNotice(layer) {
  if (!layer?.available || !layer.deviation) return "";
  const expected = layer.deviation.expected_san;
  if (!expected) return "";
  return `Ожидался ход: ${expected}`;
}

// Строки таблицы продолжений позиции отклонения.
export function continuationRows(deviation) {
  const rows = Array.isArray(deviation?.alternatives) ? deviation.alternatives : [];
  const percent = (value) => (value == null ? "—" : `${value}%`);
  return rows.map((row, index) => ({
    key: row.uci || String(index),
    uci: row.uci || "",
    san: row.san || "—",
    share: percent(row.share),
    shareValue: row.share == null ? 0 : Math.max(0, Math.min(100, row.share)),
    games: Number(row.games) || 0,
    white: percent(row.white_percent),
    draw: percent(row.draw_percent),
    black: percent(row.black_percent),
    whiteValue: Number(row.white_percent) || 0,
    drawValue: Number(row.draw_percent) || 0,
    blackValue: Number(row.black_percent) || 0,
    expected: Boolean(row.uci) && row.uci === deviation?.expected_uci,
  }));
}

// Обозначение хода в списке продолжений: «3... d6» или «3. Bc4».
export function deviationMoveLabel(deviation) {
  if (!deviation) return "";
  const dots = deviation.side === "w" ? "." : "...";
  return `${deviation.move_no}${dots} ${deviation.san || ""}`.trim();
}

// Ключ «один комментарий на позицию»: дебют + FEN перед ходом.
export function coachPositionKey(layer, entry) {
  if (!entry?.fen_before) return null;
  return `${layer?.opening?.eco || "?"}|${entry.fen_before}`;
}

// Заголовок дебюта: «Итальянская партия · C54».
export function openingTitle(layer) {
  const opening = layer?.opening;
  if (!opening) return "";
  const name = opening.name_ru || opening.name || "";
  if (opening.eco && name) return `${name} · ${opening.eco}`;
  return name || opening.eco || "";
}

// Русская форма слова «полуход» для числа.
export function halfMovesWord(count) {
  const tail = Math.abs(Number(count) || 0) % 100;
  if (tail >= 11 && tail <= 14) return "полуходов";
  const last = tail % 10;
  if (last === 1) return "полуход";
  if (last >= 2 && last <= 4) return "полухода";
  return "полуходов";
}

// Основная линия дебюта из базы opening_lines.json (если совпала).
export function mainLineInfo(layer) {
  const main = layer?.opening?.main_line;
  if (!main?.pgn) return null;
  const meta = [];
  const games = Number(main.masters_games);
  if (main.masters_games != null && Number.isFinite(games) && games > 0) {
    meta.push(`${games.toLocaleString("ru-RU")} партий мастеров`);
  }
  if (main.eval_cp != null && Number.isFinite(Number(main.eval_cp))) {
    const cp = Number(main.eval_cp);
    const sign = cp > 0 ? "+" : cp < 0 ? "−" : "";
    meta.push(`оценка Stockfish ${sign}${(Math.abs(cp) / 100).toFixed(1)}`);
  }
  return {
    pgn: main.pgn,
    name: main.name_ru || main.name || "",
    meta: meta.join(" · "),
  };
}

// Первое сообщение тренера при загрузке слоя.
export function openingSummaryMessage(layer) {
  if (!layer) return "";
  if (layer.notice) return layer.notice;
  if (layer.error) return layer.error;
  if (!layer.available) return "";
  return layer.summary || "";
}

// Сколько полуходов шло по теории: «5 из 10 полуходов по теории».
export function theoryProgressLabel(layer, totalPlies) {
  if (!layer?.available) return "";
  const theoryPlies = Number(layer.theory_plies) || 0;
  const total = Number(totalPlies) || 0;
  if (!total) return "";
  return `${theoryPlies} из ${total} ${halfMovesWord(total)} по теории`;
}
