import test from "node:test";
import assert from "node:assert/strict";

import {
  weekPlanIcon,
  weekPlanLink,
  weekPlanTarget,
  weekPlanWhy,
} from "../src/weekPlanModel.js";

test("weekPlanIcon выбирает иконку по коду задачи", () => {
  assert.equal(weekPlanIcon("phase_opening"), "book");
  assert.equal(weekPlanIcon("opening_italian"), "knight");
  assert.equal(weekPlanIcon("topic_pins"), "puzzle");
  assert.equal(weekPlanIcon("clock_games"), "calendar");
  assert.equal(weekPlanIcon(""), "calendar");
  assert.equal(weekPlanIcon(undefined), "calendar");
});

test("weekPlanLink передаёт тему и дебют без потери спецсимволов", () => {
  assert.equal(weekPlanLink("clock_games"), "/play");
  assert.equal(weekPlanLink("topic_pins"), "/puzzles?topic=pins");
  assert.equal(weekPlanLink("phase_opening"), "/review");
  assert.equal(weekPlanLink("opening_C50"), "/play?opening=C50");
  assert.equal(weekPlanLink("opening_A & B"), "/play?opening=A%20%26%20B");
  assert.equal(weekPlanLink("topic_unknown"), "/puzzles");
  assert.equal(weekPlanLink(""), "/review");
});

test("weekPlanWhy переводит техническое why слабого дебюта", () => {
  const task = {
    code: "opening_italian",
    why: "win_percent = 40.5%, games = 5 в дебюте 'Итальянская партия'",
  };
  assert.equal(
    weekPlanWhy(task),
    "В дебюте «Итальянская партия»: 40,5% побед из 5 партий",
  );
});

test("weekPlanWhy склоняет число партий после «из»", () => {
  assert.match(
    weekPlanWhy({
      code: "opening_x",
      why: "win_percent = 20.0%, games = 21 в дебюте 'Сицилианская защита'",
    }),
    /20% побед из 21 партии$/,
  );
  assert.match(
    weekPlanWhy({
      code: "opening_x",
      why: "win_percent = 50%, games = 3 в дебюте 'Дебют слона'",
    }),
    /50% побед из 3 партий$/,
  );
});

test("weekPlanWhy оставляет понятные why других задач как есть", () => {
  const phase = {
    code: "phase_middlegame",
    why: "На 100 оценённых ходов приходится примерно 25 ошибок",
  };
  assert.equal(weekPlanWhy(phase), phase.why);
  assert.equal(weekPlanWhy({ code: "opening_x", why: "" }), "");
  assert.equal(
    weekPlanWhy({ code: "opening_x", why: "Уже человеческий текст" }),
    "Уже человеческий текст",
  );
});

test("weekPlanTarget скрывает дублирующий target у задач по дебюту", () => {
  assert.equal(
    weekPlanTarget({
      code: "opening_italian",
      target: "повторить линию в тренажёре",
    }),
    "",
  );
  assert.equal(
    weekPlanTarget({ code: "phase_opening", target: "5 задач на этот этап" }),
    "5 задач на этот этап",
  );
  assert.equal(
    weekPlanTarget({ code: "clock_games", target: "3 партии с часами" }),
    "3 партии с часами",
  );
  assert.equal(weekPlanTarget({ code: "topic_pins" }), "");
});
