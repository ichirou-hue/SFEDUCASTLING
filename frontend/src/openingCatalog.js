// Модель каталога дебютов в панели чата: разбор базы, поиск,
// группировка по томам ECO и подготовка строк для отрисовки.
// Чистые функции без DOM - их удобно проверять в tests/openingCatalog.test.js.

import { openingTitle } from "./openingExplorerModel.js";

/*
 * Тома «Энциклопедии шахматных дебютов» (ECO). Пять разделов, по которым
 * дебюты и так учат: фланговые, полуоткрытые, открытые, закрытые и
 * индийские начала. По ярлыку тома строится и цветовая метка строки.
 */
export const ECO_VOLUMES = [
  { letter: "A", title: "Фланговые дебюты" },
  { letter: "B", title: "Полуоткрытые дебюты" },
  { letter: "C", title: "Открытые дебюты" },
  { letter: "D", title: "Закрытые дебюты" },
  { letter: "E", title: "Индийские начала" },
];

// Дебюты без кода ECO (или с неожиданной буквой) не теряем: они
// собираются в отдельную секцию в конце списка.
export const OTHER_VOLUME = { letter: "?", title: "Прочие дебюты" };

const VOLUME_BY_LETTER = new Map(ECO_VOLUMES.map((volume) => [volume.letter, volume]));
const VOLUME_ORDER = new Map([
  ...ECO_VOLUMES.map((volume, index) => [volume.letter, index]),
  [OTHER_VOLUME.letter, ECO_VOLUMES.length],
]);

// Сколько строк отдавать на запрос: поиск идёт по всей базе (~3800 линий),
// но браузер не должен рисовать тысячи кнопок.
export const SEARCH_LIMIT = 60;

/*
 * Шаг выбора строки стрелками. -1 значит «ничего не выбрано»: вниз ведёт
 * к первой строке, вверх - к последней. На границах список не зацикливаем.
 */
export function stepCatalogActive(prev, key, count) {
  if (!count || count < 1) return -1;
  const current = Number.isInteger(prev) && prev >= 0 && prev < count ? prev : -1;
  if (key === "ArrowDown") return current < 0 ? 0 : Math.min(current + 1, count - 1);
  if (key === "ArrowUp") return current < 0 ? count - 1 : Math.max(current - 1, 0);
  return current;
}

/* Что открыть по Enter: выбранную строку, а при единственном результате - её. */
export function enterCatalogTarget(items, activeIndex) {
  const list = Array.isArray(items) ? items : [];
  if (activeIndex >= 0 && activeIndex < list.length) return list[activeIndex];
  return list.length === 1 ? list[0] : null;
}

/* Том ECO по коду вида "A40"; у неизвестного кода - секция «Прочие». */
export function ecoVolume(eco) {
  const letter = String(eco || "").trim().charAt(0).toUpperCase();
  return VOLUME_BY_LETTER.get(letter) || OTHER_VOLUME;
}

/*
 * Разбор базы: из ~3800 линий выделяем семейства - самую короткую линию
 * каждого базового названия (до двоеточия). В списке по умолчанию видны
 * только семейства (149 записей), поиск идёт по всем линиям.
 */
export function buildOpeningCatalog(openings) {
  const families = new Map();
  const lines = new Map();

  for (const opening of Array.isArray(openings) ? openings : []) {
    const name = String(opening?.name || "");
    if (!name) continue;
    const moveCount = Array.isArray(opening.moves) ? opening.moves.length : 0;

    const base = name.split(":")[0].trim();
    const currentBase = families.get(base);
    if (!currentBase || moveCount < currentBase.moveCount) {
      families.set(base, { opening, moveCount });
    }

    // Линии различаем по паре «название + ходы»: у одного названия бывает
    // несколько разных линий, и более длинная тоже должна находиться
    // поиском. Точные дубли (то же название и те же ходы) схлопываем.
    const key = `${name.toLowerCase()}|${opening.pgn || ""}`;
    const currentLine = lines.get(key);
    if (!currentLine || moveCount < currentLine.moveCount) {
      lines.set(key, { opening, moveCount });
    }
  }

  const sortByTitle = (a, b) => openingTitle(a).localeCompare(openingTitle(b), "ru");
  const familyList = [...families.values()].map((item) => item.opening).sort(sortByTitle);

  return {
    families: familyList,
    lines: [...lines.values()].map((item) => item.opening).sort(sortByTitle),
    totalLines: lines.size,
  };
}

/* Текст записи для поиска: русское и английское название, ECO и ходы. */
function searchableText(opening) {
  return [opening?.name, opening?.name_ru, opening?.eco, opening?.pgn]
    .filter(Boolean)
    .join(" ")
    .toLocaleLowerCase("ru");
}

/*
 * Буквы русской раскладки, совпадающие по начертанию с латинскими:
 * код «А40», набранный по-русски, должен находить том A.
 */
const ECO_HOMOGLYPHS = { а: "a", в: "b", с: "c", д: "d", е: "e" };

/* Запрос-код вида «А40» приводим к латинице; остальное только чистим. */
function foldEcoCode(query) {
  if (!/^[a-zа-я]\d{2}$/.test(query)) return query;
  const first = query.charAt(0);
  return `${ECO_HOMOGLYPHS[first] || first}${query.slice(1)}`;
}

export function normalizeQuery(query) {
  const lower = String(query || "").trim().toLocaleLowerCase("ru");
  return foldEcoCode(lower);
}

/*
 * Поиск по всем линиям. Пустой запрос - null: вызывающий код показывает
 * семейства. Результат уже сгруппирован по томам ECO; в каждой группе
 * строки идут по алфавиту.
 */
export function searchOpeningLines(lines, query, limit = SEARCH_LIMIT) {
  const needle = normalizeQuery(query);
  if (!needle) return null;

  const matched = (Array.isArray(lines) ? lines : []).filter((opening) =>
    searchableText(opening).includes(needle),
  );
  const groups = groupByVolume(matched);
  const capped = capGroups(groups, limit);

  return {
    groups: capped.groups,
    total: matched.length,
    shown: capped.shown,
  };
}

/*
 * Группировка записей по томам ECO. Порядок томов фиксированный (A..E,
 * затем «Прочие»), внутри тома - по русскому названию. Пустые тома
 * выбрасываются, чтобы при поиске не висели заголовки без строк.
 */
export function groupByVolume(openings) {
  const buckets = new Map();

  for (const opening of Array.isArray(openings) ? openings : []) {
    if (!opening) continue;
    const volume = ecoVolume(opening.eco);
    if (!buckets.has(volume.letter)) buckets.set(volume.letter, { ...volume, items: [] });
    buckets.get(volume.letter).items.push(opening);
  }

  return [...buckets.values()]
    .map((group) => ({
      ...group,
      items: group.items.sort((a, b) => openingTitle(a).localeCompare(openingTitle(b), "ru")),
    }))
    .sort((a, b) => (VOLUME_ORDER.get(a.letter) ?? 0) - (VOLUME_ORDER.get(b.letter) ?? 0));
}

/*
 * Ограничение выдачи поиска. Режем по кругу между томами: иначе запрос
 * вроде «e4», который встречается в тысяче линий, отдал бы 60 строк только
 * из тома A, и остальные разделы пропали бы с глаз.
 */
export function capGroups(groups, limit = SEARCH_LIMIT) {
  const budgets = groups.map(() => 0);
  let left = Math.max(0, limit);

  while (left > 0) {
    let progressed = false;
    for (let i = 0; i < groups.length && left > 0; i += 1) {
      if (budgets[i] < groups[i].items.length) {
        budgets[i] += 1;
        left -= 1;
        progressed = true;
      }
    }
    if (!progressed) break;
  }

  const capped = groups
    .map((group, index) => ({
      ...group,
      // Сколько всего совпадений в томе: заголовок показывает и это число,
      // а не только обрезанный выдачей хвост.
      total: group.items.length,
      items: group.items.slice(0, budgets[index]),
    }))
    .filter((group) => group.items.length > 0);

  const shown = capped.reduce((sum, group) => sum + group.items.length, 0);
  return { groups: capped, shown };
}

/* Диапазоны совпадений запроса в тексте: без учёта регистра, без наложений. */
function matchRanges(text, needle) {
  const haystack = text.toLocaleLowerCase("ru");
  const ranges = [];
  let from = 0;

  while (from <= haystack.length) {
    const index = haystack.indexOf(needle, from);
    if (index === -1) break;
    ranges.push({ start: index, end: index + needle.length });
    from = index + needle.length;
  }

  return ranges;
}

/*
 * Подсветка совпадения в строке: возвращает куски текста с флагом hit.
 * Регистр не важен, вхождение ищется без учёта регистра исходного текста.
 */
export function highlightParts(text, query) {
  const source = String(text || "");
  const needle = normalizeQuery(query);
  if (!source) return [];
  if (!needle) return [{ text: source, hit: false }];

  const parts = [];
  let from = 0;

  for (const { start, end } of matchRanges(source, needle)) {
    if (start > from) parts.push({ text: source.slice(from, start), hit: false });
    parts.push({ text: source.slice(start, end), hit: true });
    from = end;
  }

  if (from < source.length) parts.push({ text: source.slice(from), hit: false });
  return parts;
}

/*
 * Разбор ходов на токены для типографики: номера ходов («1.») приглушаются,
 * сами ходы набираются в моноширинном начертании. Формат базы - «1. e4 e5 2. Nf3».
 * Если передан запрос, у каждого токена есть куски подсветки - совпадения
 * ищутся по всей строке ходов, поэтому запросы вроде «e4 c5» или «1. e4»
 * подсвечиваются в обоих затронутых токенах.
 */
export function splitNotation(pgn, query = "") {
  const text = String(pgn || "").trim();
  if (!text) return [];

  const needle = normalizeQuery(query);
  const ranges = needle ? matchRanges(text, needle) : [];
  const tokens = [];
  const pattern = /\S+/g;
  let match;

  while ((match = pattern.exec(text)) !== null) {
    const start = match.index;
    const end = start + match[0].length;
    const parts = [];
    let from = start;

    for (const range of ranges) {
      if (range.end <= start || range.start >= end) continue;
      const hitStart = Math.max(range.start, start);
      const hitEnd = Math.min(range.end, end);
      if (hitStart > from) parts.push({ text: text.slice(from, hitStart), hit: false });
      parts.push({ text: text.slice(hitStart, hitEnd), hit: true });
      from = hitEnd;
    }

    if (from < end) parts.push({ text: text.slice(from, end), hit: false });

    tokens.push({
      text: match[0],
      kind: /^\d+\.$/.test(match[0]) ? "number" : "move",
      parts,
    });
  }

  return tokens;
}
