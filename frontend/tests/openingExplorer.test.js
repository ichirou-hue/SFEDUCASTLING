import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  START_FEN,
  boardTransition,
  explorerBoardWidth,
  explorerSourceNote,
  formatGames,
  lineNotation,
  moveHighlight,
  movePercents,
  openingTitle,
  previewNotation,
  topContinuation,
} from '../src/openingExplorerModel.js';

test('movePercents normalises W/D/B into shares', () => {
  const shares = movePercents({ white: 50, draws: 30, black: 20 });
  assert.equal(shares.white, 50);
  assert.equal(shares.draws, 30);
  assert.equal(shares.black, 20);
  assert.equal(shares.total, 100);
  assert.equal(movePercents({ white: 0, draws: 0, black: 0 }), null);
  assert.equal(movePercents(null), null);
});

test('formatGames hides zero and formats thousands', () => {
  assert.equal(formatGames(0), '');
  assert.equal(formatGames(null), '');
  assert.ok(formatGames(1234).replace(/\s/g, ' ').includes('1'));
});

test('openingTitle prefers the Russian name', () => {
  assert.equal(
    openingTitle({ name: 'Sicilian Defense', name_ru: 'Сицилианская защита' }),
    'Сицилианская защита',
  );
  assert.equal(openingTitle({ name: 'Sicilian Defense' }), 'Sicilian Defense');
  assert.equal(openingTitle(null), '');
});

test('explorerSourceNote explains fallbacks', () => {
  assert.equal(explorerSourceNote({ stats_available: true, moves: [] }), '');
  assert.match(explorerSourceNote({ stats_available: false, moves: [{}] }), /базы ECO/);
  assert.match(explorerSourceNote({ stats_available: false, moves: [] }), /нет/);
  assert.equal(explorerSourceNote(null), '');
});

test('lineNotation joins moves and START_FEN is the initial position', () => {
  assert.equal(lineNotation([{ san: 'e4' }, { san: 'c5' }]), 'e4 c5');
  assert.equal(lineNotation([]), '');
  assert.ok(START_FEN.startsWith('rnbqkbnr/pppppppp'));
});

test('topContinuation prefers top_move over moves[0]', () => {
  const top = topContinuation({
    top_move: { uci: 'e2e4', san: 'e4', name: 'King Pawn', name_ru: 'Ход королевской пешкой' },
    top_line: ['e4', 'e5', 'Nf3'],
    moves: [{ uci: 'd2d4', san: 'd4' }],
  });
  assert.equal(top.san, 'e4');
  assert.equal(top.name, 'Ход королевской пешкой');
  assert.deepEqual(top.line, ['e4', 'e5', 'Nf3']);
  assert.equal(top.move.uci, 'e2e4');
});

test('topContinuation falls back to moves[0]', () => {
  const top = topContinuation({ moves: [{ uci: 'c7c5', san: 'c5', name: 'Sicilian' }] });
  assert.equal(top.san, 'c5');
  assert.equal(top.name, 'Sicilian');
  assert.deepEqual(top.line, []);
});

test('topContinuation returns null when there is no move', () => {
  assert.equal(topContinuation(null), null);
  assert.equal(topContinuation({}), null);
  assert.equal(topContinuation({ moves: [] }), null);
  assert.equal(topContinuation({ top_move: { uci: 'e2e4' } }), null);
});

test('topContinuation filters empty entries from top_line', () => {
  const top = topContinuation({
    top_move: { san: 'e4' },
    top_line: ['e4', '', null, 'e5', undefined],
  });
  assert.deepEqual(top.line, ['e4', 'e5']);
});

test('previewNotation appends the hovered move to the current line', () => {
  const path = [{ san: 'e4' }, { san: 'e5' }];
  assert.equal(previewNotation(path, { san: 'Nf3' }), 'e4 e5 Nf3');
  assert.equal(previewNotation([], { san: 'e4' }), 'e4');
  assert.equal(previewNotation(path, null), 'e4 e5');
  assert.equal(previewNotation(null, undefined), '');
});

test('moveHighlight maps uci to from/to squares', () => {
  assert.deepEqual(moveHighlight({ uci: 'e2e4' }), { from: 'e2', to: 'e4' });
  assert.deepEqual(moveHighlight({ uci: 'e7e8q' }), { from: 'e7', to: 'e8' });
  assert.equal(moveHighlight({ san: 'e4' }), null);
  assert.equal(moveHighlight(null), null);
});

test('explorerBoardWidth keeps the board large but inside the panel', () => {
  // Широкий экран: доска упирается в максимум, а не в высоту окна.
  assert.equal(explorerBoardWidth({ width: 1920, height: 1080 }), 780);
  // Ноутбук 1280x1000: доска почти во всю высоту панели.
  assert.equal(explorerBoardWidth({ width: 1280, height: 1000 }), 725);
  // Низкое окно: доска ужимается по высоте, чтобы панель не прокручивалась.
  assert.equal(explorerBoardWidth({ width: 1200, height: 800 }), 525);
  // Узкая двухколоночная раскладка: доска не выдавливает колонку линий.
  assert.equal(explorerBoardWidth({ width: 950, height: 900 }), 430);
  assert.equal(explorerBoardWidth({ width: 900, height: 900 }), 380);
  // До 761px (или низкое окно) - одна колонка: доска во всю ширину панели.
  assert.equal(explorerBoardWidth({ width: 760, height: 900 }), 640);
  assert.equal(explorerBoardWidth({ width: 700, height: 900 }), 634);
  assert.equal(explorerBoardWidth({ width: 500, height: 900 }), 434);
  assert.equal(explorerBoardWidth({ width: 320, height: 700 }), 254);
  // Ландшафтный телефон: одна колонка, доска ограничена высотой экрана.
  assert.equal(explorerBoardWidth({ width: 812, height: 375 }), 240);
  // Без данных об окне - безопасное значение по умолчанию.
  assert.equal(explorerBoardWidth(), 380);
  assert.equal(explorerBoardWidth({}), 380);
});

test('boardTransition animates one move at a time', () => {
  const base = 'base';
  const previewA = { uci: 'e2e4', san: 'e4', fen: 'after-e4' };
  const previewB = { uci: 'd2d4', san: 'd4', fen: 'after-d4' };

  // На доске базовая позиция, предпросмотра нет - делать нечего.
  assert.equal(
    boardTransition({ displayedFen: base, currentFen: base }).view,
    null,
  );

  // Первое наведение: один ход от базы.
  const first = boardTransition({
    displayedFen: base,
    currentFen: base,
    preview: previewA,
  });
  assert.deepEqual(first.view, {
    fen: 'after-e4',
    animated: true,
    highlight: { from: 'e2', to: 'e4' },
  });
  assert.equal(first.after, null);
  assert.deepEqual(first.shown, { uci: 'e2e4', fen: 'after-e4', parentFen: base });

  // Тот же ход повторно (курсор вернулся на строку) - без нового кадра.
  assert.equal(
    boardTransition({
      displayedFen: 'after-e4',
      currentFen: base,
      preview: previewA,
      shown: { uci: 'e2e4', fen: 'after-e4', parentFen: base },
    }).view,
    null,
  );

  // Другое продолжение: сначала откат к линии, потом новый ход.
  const second = boardTransition({
    displayedFen: 'after-e4',
    currentFen: base,
    shown: { uci: 'e2e4', fen: 'after-e4', parentFen: base },
    preview: previewB,
  });
  assert.deepEqual(second.view, { fen: base, animated: true, highlight: null });
  assert.deepEqual(second.after, {
    fen: 'after-d4',
    animated: true,
    highlight: { from: 'd2', to: 'd4' },
  });

  // Уход со списка: плавный возврат, когда это ровно один ход назад.
  const rollback = boardTransition({
    displayedFen: 'after-d4',
    currentFen: base,
    shown: { uci: 'd2d4', fen: 'after-d4', parentFen: base },
    preview: null,
  });
  assert.deepEqual(rollback.view, { fen: base, animated: true, highlight: null });
  assert.equal(rollback.shown, null);

  // Позиция ушла дальше, чем на ход (навигация) - без анимации.
  const jump = boardTransition({
    displayedFen: 'after-d4',
    currentFen: 'other',
    shown: { uci: 'd2d4', fen: 'after-d4', parentFen: base },
    preview: null,
  });
  assert.deepEqual(jump.view, { fen: 'other', animated: false, highlight: null });

  // pref... reduced motion: откат не нужен, сразу цель.
  const still = boardTransition({
    displayedFen: 'after-e4',
    currentFen: base,
    shown: { uci: 'e2e4', fen: 'after-e4', parentFen: base },
    preview: previewB,
    animate: false,
  });
  assert.deepEqual(still.view, {
    fen: 'after-d4',
    animated: false,
    highlight: { from: 'd2', to: 'd4' },
  });
  assert.equal(still.after, null);

  // Пустые позиции не роняют переход.
  assert.equal(boardTransition({}).view, null);
});
