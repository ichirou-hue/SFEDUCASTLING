// Сборка PGN: один текст и для копирования в буфер, и для скачивания файла.
// Здесь нет DOM и React, поэтому модуль проверяется обычными тестами node.

const SEVEN_TAG_ROSTER = [
  "Event",
  "Site",
  "Date",
  "Round",
  "White",
  "Black",
  "Result",
];

// Тело партии разбивается ровно по 10 полуходов в строке.
const PLIES_PER_LINE = 10;

const textOf = (value) => (value == null ? "" : String(value).trim());

// Пустое значение в заголовке по стандарту PGN заменяется знаком вопроса.
const headerValue = (value) => textOf(value) || "?";

const escapeHeaderValue = (value) =>
  value.replace(/\\/g, "\\\\").replace(/"/g, '\\"');

// Начальная позиция шахматной партии.
const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

// Нормализованный FEN: без лишних пробелов, чтобы сравнение было надёжным.
const normalizeFen = (fen) => textOf(fen).split(/\s+/).join(" ");

/*
 * Разбор startFen: возвращает номер полного хода и признак "ход чёрных".
 * Некорректный или неполный FEN откатывается к стандартной нумерации.
 */
const parseStartFen = (fen) => {
  const fields = normalizeFen(fen).split(" ");
  if (fields.length < 2) return null;
  const side = fields[1];
  if (side !== "w" && side !== "b") return null;
  const fullmove = Number.parseInt(fields[fields.length - 1], 10);
  return {
    fullmove: Number.isFinite(fullmove) && fullmove > 0 ? fullmove : 1,
    blackToMove: side === "b",
  };
};

/*
 * buildPgn({ headers, sanMoves, result, startFen }) -> текст партии.
 * Сначала семь обязательных заголовков (Event, Site, Date, Round, White,
 * Black, Result) в фиксированном порядке, затем остальные заголовки в
 * порядке ключей объекта. Ходы нумеруются по полуходам, результат стоит
 * в конце тела. Пустое поле - "?", пустой результат - "*".
 * При startFen нестандартной позиции автоматически добавляются заголовки
 * SetUp и FEN (если их нет в headers), а нумерация ходов начинается
 * с номера полного хода и стороны из FEN; без startFen нумерация с "1.".
 */
export function buildPgn({ headers, sanMoves, result, startFen } = {}) {
  const source = headers || {};

  // Result - единственное поле, где пустое значение означает незавершённую
  // партию, то есть "*", а не "?".
  const finalResult = textOf(source.Result) || textOf(result) || "*";

  const lines = [];
  for (const tag of SEVEN_TAG_ROSTER) {
    const value = tag === "Result" ? finalResult : headerValue(source[tag]);
    lines.push(`[${tag} "${escapeHeaderValue(value)}"]`);
  }

  // Партия из нестандартной позиции: заголовки SetUp и FEN ставим здесь,
  // а не у вызывающих; уже переданные в headers значения не дублируем.
  const start = startFen ? parseStartFen(startFen) : null;
  const nonStandard = startFen && normalizeFen(startFen) !== START_FEN;

  const extraEntries = Object.entries(source).filter(
    ([tag, value]) =>
      !SEVEN_TAG_ROSTER.includes(tag) && textOf(value) !== "",
  );
  if (nonStandard) {
    if (!("SetUp" in source)) {
      if (!extraEntries.some(([tag]) => tag === "SetUp")) {
        extraEntries.unshift(["SetUp", "1"]);
      }
    }
    if (!extraEntries.some(([tag]) => tag === "FEN")) {
      extraEntries.unshift(["FEN", normalizeFen(startFen)]);
    }
  }
  for (const [tag, value] of extraEntries) {
    lines.push(`[${tag} "${escapeHeaderValue(textOf(value))}"]`);
  }

  const moves = (Array.isArray(sanMoves) ? sanMoves : []).filter(
    (san) => textOf(san) !== "",
  );

  // Номер хода ставится перед полуходом белых; если партия начата
  // в позиции с ходом чёрных, первый ход получает префикс "N...",
  // а следующий за ним ход белых - уже "N + 1.": чёрные в этом
  // полуходе завершают ход N, белые начинают N + 1.
  const tokens = [];
  const firstMoveNo = start ? start.fullmove : 1;
  const blackFirst = start ? start.blackToMove : false;
  moves.forEach((san, index) => {
    const label = textOf(san);
    if (blackFirst) {
      if (index === 0) {
        tokens.push(`${firstMoveNo}... ${label}`);
        return;
      }
      // После чёрного полухода белые идут той же парой, но следующим
      // полным ходом: 20... Kb1, 21. Ka2.
      const whitePly = index - 1;
      if (whitePly % 2 === 0) {
        tokens.push(`${firstMoveNo + 1 + whitePly / 2}. ${label}`);
      } else {
        tokens.push(label);
      }
      return;
    }
    if (index % 2 === 0) {
      tokens.push(`${firstMoveNo + index / 2}. ${label}`);
    } else {
      tokens.push(label);
    }
  });

  const body = [];
  for (let start = 0; start < tokens.length; start += PLIES_PER_LINE) {
    body.push(tokens.slice(start, start + PLIES_PER_LINE).join(" "));
  }
  // Результат завершает последнюю строку; в пустой партии он и есть тело.
  if (body.length) body[body.length - 1] += ` ${finalResult}`;
  else body.push(finalResult);

  return `${lines.join("\n")}\n\n${body.join("\n")}`;
}
