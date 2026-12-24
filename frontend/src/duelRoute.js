export const DUEL_FORMAT_INFO = {
  series: {
    id: "series",
    title: "Серия по нарастающей",
    badge: "10 задач · 10:00",
    summary: "Одинаковые 10 задач с ростом сложности. Каждый решает в своём темпе, +1 очко за верную.",
    rules: [
      "10 общих задач: рейтинг растёт от 800 к 1700",
      "+1 очко за верное решение, ошибка закрывает задачу",
      "Общий таймер серии — 10 минут; при равенстве очков ничья",
    ],
  },
  penalty: {
    id: "penalty",
    title: "Пенальти по очереди",
    badge: "5 раундов · 60 с",
    summary: "Раунды по одной задаче. Игроки решают по очереди, ожидающий не видит позицию.",
    rules: [
      "Раунд — одна общая задача, по 60 секунд на попытку",
      "Решил — +1 очко, ошибка или время — промах",
      "После 5 раундов при равенстве — sudden death до победы",
    ],
  },
};

export const DUEL_FORMAT_IDS = ["series", "penalty"];

const REASON_LABELS = {
  series_complete: "Серия из 10 задач завершена",
  time: "Время серии вышло",
  rounds: "Пять раундов завершены",
  sudden_death: "Серия пенальти завершена",
  puzzles_exhausted: "Задачи закончились — ничья",
};

export function duelFormatFromSearch(search = "") {
  const value = new URLSearchParams(search).get("duel");
  return value === "penalty" ? "penalty" : "series";
}

export function isDuelSearch(search = "") {
  const value = new URLSearchParams(search).get("duel");
  return value === "series" || value === "penalty";
}

export function duelRoomCodeFromHash(hash = "") {
  const match = /^#duel\/([A-Z0-9]{5})$/i.exec(hash || "");
  return match ? match[1].toUpperCase() : "";
}

export function searchWithDuel(search, format) {
  const params = new URLSearchParams(search || "");
  params.set("mode", "human");
  params.set("duel", format === "penalty" ? "penalty" : "series");
  return `?${params.toString()}`;
}

export function searchForParty(search) {
  const params = new URLSearchParams(search || "");
  params.set("mode", "human");
  params.delete("duel");
  const query = params.toString();
  return query ? `?${query}` : "";
}

export function duelInviteUrl(origin, format, code) {
  const normalized = format === "penalty" ? "penalty" : "series";
  return `${origin}/play?mode=human&duel=${normalized}#duel/${String(code).toUpperCase()}`;
}

export function normalizeDuelCode(value) {
  const upper = String(value || "").toUpperCase();
  const tail = upper.includes("#DUEL/") ? upper.split("#DUEL/").pop() : upper;
  return tail.replace(/[^A-Z0-9]/g, "").slice(0, 5);
}

export function formatClock(seconds) {
  const safe = Math.max(0, Math.ceil(Number(seconds) || 0));
  return `${Math.floor(safe / 60)}:${String(safe % 60).padStart(2, "0")}`;
}

export function opponentRole(role) {
  return role === "host" ? "guest" : "host";
}

export function duelResultModel(result, youRole, userId) {
  if (!result) return null;
  const winner = result.winner_role ?? null;
  const outcome = winner === null ? "draw" : winner === youRole ? "win" : "loss";
  const title = outcome === "win" ? "Победа!" : outcome === "draw" ? "Ничья" : "Поражение";
  let reasonText = REASON_LABELS[result.reason] || "Дуэль завершена";
  if (result.reason === "resignation") {
    reasonText = result.by_user_id === userId ? "Вы сдались" : "Соперник сдался";
  }
  return { outcome, title, reasonText, winnerRole: winner };
}

export function seriesTrack(player, length = 10) {
  const results = Array.isArray(player?.results) ? player.results : [];
  return Array.from({ length }, (_, index) => {
    const value = results[index];
    return value === true ? true : value === false ? false : null;
  });
}

export function penaltyRoundRows(round) {
  if (!round) return [];
  const rows = (round.history || []).map((item) => ({ ...item, current: false }));
  if (!rows.some((item) => item.round === round.number)) {
    rows.push({
      round: round.number,
      sudden_death: Boolean(round.sudden_death),
      host: round.outcomes?.host ?? null,
      guest: round.outcomes?.guest ?? null,
      current: true,
    });
  }
  return rows;
}
