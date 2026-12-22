// Чистые функции блока «Квесты дня».
// Вынесены из компонента, чтобы их можно было проверить `node --test`
// (frontend/tests/questModel.test.js), как leaderboardModel и clockModel.

export const WEEKLY_QUEST_CODE = "active_week";

const TITLE_FALLBACK = {
  play_game: "Сыграть партию",
  solve_puzzles: "Решить 3 пазла без подсказок",
  do_lesson: "Задание урока",
  active_week: "Активная неделя",
};

const ICONS = {
  play_game: "knight",
  solve_puzzles: "puzzle",
  do_lesson: "book",
  active_week: "calendar",
};

export function questTitle(quest) {
  return quest?.title || TITLE_FALLBACK[quest?.code] || quest?.code || "";
}

export function questIcon(code) {
  return ICONS[code] || "puzzle";
}

// Старый бэкенд отдаёт только reward_hint («+2 GigaCoin») — достаём число.
// Если награды нет вовсе, возвращаем 0: карточка не покажет чип и сумму.
export function questReward(quest) {
  const reward = Number(quest?.reward);
  if (Number.isFinite(reward) && reward > 0) return Math.round(reward);
  const match = String(quest?.reward_hint || "").match(/\d+/);
  return match ? Number(match[0]) : 0;
}

export function isWeeklyQuest(quest) {
  return quest?.period === "weekly" || quest?.code === WEEKLY_QUEST_CODE;
}

export function questProgress(quest) {
  const target = Math.max(1, Number(quest?.target) || 1);
  const progress = Math.max(0, Math.min(Number(quest?.progress) || 0, target));
  return {
    target,
    progress,
    done: Boolean(quest?.done) || progress >= target,
    percent: Math.round((progress / target) * 100),
  };
}

export function splitQuests(quests) {
  const list = Array.isArray(quests) ? quests : [];
  const daily = list.filter((quest) => !isWeeklyQuest(quest));
  const weekly = list.filter(isWeeklyQuest);
  return {
    daily,
    weekly,
    total: list.length,
    done: list.filter((quest) => quest?.done).length,
    dailyDone: daily.filter((quest) => quest?.done).length,
  };
}

// Награда получена (сейчас или раньше). Сервер отвечает claimed=true в обеих
// ветках claim; credited/already_claimed оставлены для устойчивости контракта.
export function claimReceived(result) {
  return Boolean(result?.claimed || result?.credited || result?.already_claimed);
}

export function applyClaimResult(data, code, result) {
  if (!data) return data;
  const quests = Array.isArray(data.quests) ? data.quests : [];
  const streak = Number(result?.streak);
  return {
    ...data,
    streak: Number.isFinite(streak) ? streak : data.streak,
    quests: claimReceived(result)
      ? quests.map((quest) =>
          quest.code === code ? { ...quest, claimed: true } : quest,
        )
      : quests,
  };
}
