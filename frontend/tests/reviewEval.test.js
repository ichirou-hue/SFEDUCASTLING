import { test } from 'node:test';
import assert from 'node:assert/strict';
import { formatEval, gradeKeyFor, reviewStageText, reviewStepMs } from '../src/reviewEval.js';

test('formatEval prints signed pawns for ordinary positions', () => {
  assert.equal(formatEval({ eval_cp: 120, mate: null }), '+1.2');
  assert.equal(formatEval({ eval_cp: -40, mate: null }), '-0.4');
  assert.equal(formatEval({ eval_cp: 0, mate: null }), '0.0');
  assert.equal(formatEval({ eval_cp: -4, mate: null }), '0.0');
  assert.equal(formatEval({ eval_cp: 4, mate: null }), '0.0');
  assert.equal(formatEval({ eval_cp: 1234, mate: null }), '+12.3');
});

test('formatEval keeps the number for every analysed move', () => {
  for (const cp of [-2000, -900, -1, 0, 1, 900, 2000]) {
    const text = formatEval({ eval_cp: cp, mate: null });
    assert.ok(text.length > 0, `empty text for ${cp}`);
    assert.notEqual(text, 'undefined');
  }
});

test('formatEval renders mate scores', () => {
  assert.equal(formatEval({ eval_cp: 1000, mate: 3 }), '+#3');
  assert.equal(formatEval({ eval_cp: -1000, mate: -2 }), '-#2');
  assert.equal(formatEval({ eval_cp: 1000, mate: 0 }), '#');
});

test('formatEval handles missing analysis without crashing', () => {
  assert.equal(formatEval(null), '—');
  assert.equal(formatEval({}), '—');
});

test('gradeKeyFor prefers the backend grade for both sides', () => {
  assert.equal(gradeKeyFor({ grade: 'inaccuracy' }), 'inaccuracy');
  assert.equal(gradeKeyFor({ grade: 'blunder', classification: 'best' }), 'blunder');
  assert.equal(gradeKeyFor({ classification: 'mistake' }), 'mistake');
  assert.equal(gradeKeyFor({ analysis: { decided: true } }), 'decided');
  assert.equal(gradeKeyFor({ analysis: {} }), 'unscored');
  assert.equal(gradeKeyFor(null), 'unscored');
});

test('reviewStageText shows the review autoplay while Stockfish is working', () => {
  assert.equal(reviewStageText(true, true, false), 'Разбор партии: Stockfish оценивает ходы…');
  assert.equal(reviewStageText(true, false, true), 'Разбор партии: Stockfish оценивает ходы…');
  assert.equal(reviewStageText(false, true, false), 'Оцениваем ходы Stockfish…');
  assert.equal(reviewStageText(false, false, true), 'Разбор готов. Выберите ход или запустите повтор.');
  assert.equal(reviewStageText(false, false, false), 'Просмотр партии');
});

test('reviewStepMs follows game length within the engine timing bounds', () => {
  // Короткая партия: как раньше, 300 мс на ход (весь разбор ~24 с не нужен).
  assert.equal(reviewStepMs(20), 300);
  assert.equal(reviewStepMs(80), 300);
  // 109 полуходов: бюджет 24 с растягивается на всю партию (~220 мс/ход).
  assert.equal(reviewStepMs(109), 220);
  // Очень длинная партия упирается в нижнюю границу 150 мс/ход.
  assert.equal(reviewStepMs(160), 150);
  assert.equal(reviewStepMs(600), 150);
  // Вырожденная длина не даёт деления на ноль и NaN.
  assert.equal(reviewStepMs(0), 300);
  assert.equal(reviewStepMs(undefined), 300);
});
