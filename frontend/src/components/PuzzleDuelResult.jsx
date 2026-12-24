import {
  duelResultModel,
  opponentRole,
  penaltyRoundRows,
  seriesTrack,
} from "../duelRoute.js";

const REGULAR_ROUNDS = 5;

export default function PuzzleDuelResult({
  room,
  user,
  socketConnected,
  onRematch,
  onRematchCancel,
  onRematchDecline,
  onOpenRematch,
  onNewDuel,
  onExit,
}) {
  const myRole = room.you_role;
  const oppRole = opponentRole(myRole);
  const me = room.players[myRole];
  const opponent = room.players[oppRole];
  const model = duelResultModel(room.result, myRole, user?.id)
    || { outcome: "draw", title: "Дуэль завершена", reasonText: "" };
  const isSeries = room.format === "series";
  const rematchFromMe = Boolean(room.rematch_offered_by) && room.rematch_offered_by === user?.id;
  const rematchIncoming = Boolean(room.rematch_offered_by) && !rematchFromMe;
  const rows = !isSeries && room.round ? penaltyRoundRows(room.round) : [];
  const suddenDeathRows = rows.filter((row) => row.sudden_death);

  const penaltyCell = (row, role, roundNumber) => {
    const value = row ? row[role] : null;
    return (
      <li
        key={roundNumber}
        className={value === true ? "is-solved" : value === false ? "is-missed" : ""}
        aria-label={`Раунд ${roundNumber}: ${value === true ? "решено" : value === false ? "промах" : "не сыгран"}`}
      >
        {value === true ? "✓" : value === false ? "✕" : roundNumber}
      </li>
    );
  };

  return (
    <section className={`duel-card duel-result is-${model.outcome}`} role="status" aria-label="Итог дуэли">
      <span className="duel-result-icon" aria-hidden="true">
        {model.outcome === "win" ? "♛" : model.outcome === "draw" ? "½" : "♚"}
      </span>
      <h2>{model.title}</h2>
      <p className="duel-result-reason">{model.reasonText}</p>

      <div className="duel-result-score">
        <div>
          <small>Вы</small>
          <b>{me.score}</b>
          <span title={me.display_name}>{me.display_name}</span>
        </div>
        <em aria-hidden="true">:</em>
        <div>
          <small>Соперник</small>
          <b>{opponent.score}</b>
          <span title={opponent.display_name}>{opponent.display_name}</span>
        </div>
      </div>

      <div className="duel-result-breakdown">
        {isSeries ? (
          <div className="duel-result-rows">
            {[myRole, oppRole].map((role) => {
              const cells = seriesTrack(room.players[role], room.series?.length || 10);
              return (
                <div className="duel-result-row duel-result-row--series" key={role}>
                  <span>{room.players[role].display_name || "Игрок"}</span>
                  <ol>
                    {cells.map((value, index) => (
                      <li
                        key={index}
                        className={value === true ? "is-solved" : value === false ? "is-missed" : ""}
                        aria-label={`Задача ${index + 1}: ${value === true ? "решена" : value === false ? "промах" : "не решена"}`}
                      >
                        {value === true ? "✓" : value === false ? "✕" : index + 1}
                      </li>
                    ))}
                  </ol>
                </div>
              );
            })}
          </div>
        ) : (
          <div className="duel-result-rows">
            {[myRole, oppRole].map((role) => (
              <div className="duel-result-row duel-result-row--penalty" key={role}>
                <span>{room.players[role].display_name || "Игрок"}</span>
                <ol>
                  {Array.from({ length: REGULAR_ROUNDS }, (_, index) => {
                    const roundNumber = index + 1;
                    const row = rows.find((item) => item.round === roundNumber);
                    return penaltyCell(row, role, roundNumber);
                  })}
                  {suddenDeathRows.length > 0 && (
                    <li
                      className="is-sd"
                      aria-label={suddenDeathRows.map((row) => {
                        const value = row[role];
                        return `SD ${row.round}: ${value === true ? "решено" : value === false ? "промах" : "ожидание"}`;
                      }).join(", ")}
                    >
                      Доп. ×{suddenDeathRows.length}
                    </li>
                  )}
                </ol>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="duel-result-actions">
        {room.rematch_id ? (
          <button type="button" className="duel-primary" onClick={() => onOpenRematch(room.rematch_id)}>
            К реваншу
          </button>
        ) : rematchFromMe ? (
          <>
            <button type="button" className="duel-primary" disabled>Ждём ответа…</button>
            <button type="button" className="duel-secondary" disabled={!socketConnected} onClick={onRematchCancel}>
              Отменить
            </button>
          </>
        ) : rematchIncoming ? (
          <>
            <button type="button" className="duel-primary" disabled={!socketConnected} onClick={onRematch}>
              Принять реванш
            </button>
            <button type="button" className="duel-secondary" disabled={!socketConnected} onClick={onRematchDecline}>
              Отклонить
            </button>
          </>
        ) : (
          <button type="button" className="duel-primary" disabled={!socketConnected} onClick={onRematch}>
            Реванш
          </button>
        )}
      </div>

      <div className="duel-result-secondary">
        <button type="button" className="duel-secondary" onClick={onNewDuel}>Новая дуэль</button>
        <button type="button" className="duel-text-button" onClick={onExit}>Выйти</button>
      </div>
    </section>
  );
}
