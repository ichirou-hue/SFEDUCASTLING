import { useEffect, useRef, useState } from "react";
import { QRCodeSVG } from "qrcode.react";
import { DUEL_FORMAT_INFO, duelInviteUrl } from "../duelRoute.js";

export default function PuzzleDuelWaiting({ room, user, pending, onCancel, onCopy, onLeave }) {
  const [qrOpen, setQrOpen] = useState(false);
  const qrCloseRef = useRef(null);
  const info = DUEL_FORMAT_INFO[room.format] || DUEL_FORMAT_INFO.series;
  const inviteUrl = duelInviteUrl(window.location.origin, room.format, room.game_id);
  const isHost = room.host_id === user?.id;
  const canCancel = isHost && room.open_seat === "guest";
  const showInvite = room.open_seat === "guest";

  useEffect(() => {
    if (!qrOpen) return undefined;
    qrCloseRef.current?.focus();
    const onKeyDown = (event) => {
      if (event.key === "Escape") setQrOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [qrOpen]);

  const seat = (role) => {
    const player = room.players[role];
    const occupied = player.user_id != null;
    const label = role === room.you_role ? "Вы" : "Соперник";
    const name = occupied ? player.display_name : "Ожидаем соперника";
    return (
      <div className={`duel-seat${occupied ? "" : " is-empty"}`}>
        <span className="duel-seat-avatar" aria-hidden="true">♟</span>
        <span className="duel-seat-copy">
          <small>{label}</small>
          <b title={name}>{name}</b>
          <span>{occupied ? (player.elo == null ? "Рейтинг не указан" : `${player.elo} ELO`) : "Свободное место"}</span>
        </span>
      </div>
    );
  };

  return (
    <section className="duel-card duel-waiting" aria-label="Ожидание соперника">
      <header className="duel-waiting-head">
        <span className="duel-format-badge">{info.title} · {info.badge}</span>
        <h2>Ожидаем соперника</h2>
        <p role="status">{showInvite ? "Отправьте другу код или ссылку — матч начнётся сразу после входа." : "Подключаемся к комнате реванша…"}</p>
      </header>

      <div className="duel-seats">
        {seat("host")}
        {seat("guest")}
      </div>

      {showInvite && (
        <>
          <div className="duel-code-block">
            <span className="duel-code-label">Код для друга</span>
            <div className="duel-code" role="group" aria-label={`Код комнаты ${room.game_id}`}>
              {[...room.game_id].map((character, index) => (
                <span className="duel-code-cell" key={`${character}-${index}`}>{character}</span>
              ))}
            </div>
          </div>
          <div className="duel-invite">
            <figure className="duel-invite-figure">
              <QRCodeSVG value={inviteUrl} marginSize={4} size={184} fgColor="#09181b" title="QR-код для входа в дуэль" />
              <figcaption>Наведите камеру телефона, чтобы войти в дуэль</figcaption>
            </figure>
            <div className="duel-share">
              <label htmlFor="duel-invite-link">Ссылка-приглашение</label>
              <input id="duel-invite-link" readOnly value={inviteUrl} onFocus={(event) => event.target.select()} />
              <div className="duel-share-actions">
                <button type="button" className="duel-secondary" onClick={() => onCopy(room.game_id, "Код скопирован.")}>
                  Скопировать код
                </button>
                <button type="button" className="duel-secondary" onClick={() => onCopy(inviteUrl, "Ссылка скопирована.")}>
                  Скопировать ссылку
                </button>
              </div>
              <button type="button" className="duel-secondary duel-qr-toggle" onClick={() => setQrOpen(true)}>
                Показать QR-код
              </button>
            </div>
          </div>
        </>
      )}

      <div className="duel-waiting-actions">
        {canCancel && (
          <button type="button" className="duel-primary" disabled={pending} onClick={onCancel}>
            Отменить комнату
          </button>
        )}
        <button type="button" className="duel-text-button" onClick={onLeave}>← Выйти в лобби</button>
      </div>
      {qrOpen && (
        <div
          className="duel-modal-backdrop"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget) setQrOpen(false);
          }}
        >
          <section className="duel-modal-card duel-qr-modal" role="dialog" aria-modal="true" aria-label="QR-код для входа в дуэль">
            <h2>QR-код для друга</h2>
            <QRCodeSVG value={inviteUrl} marginSize={4} size={200} fgColor="#09181b" title="QR-код для входа в дуэль" />
            <p>Наведите камеру телефона, чтобы войти в дуэль.</p>
            <button ref={qrCloseRef} type="button" className="duel-primary" onClick={() => setQrOpen(false)}>
              Закрыть
            </button>
          </section>
        </div>
      )}
    </section>
  );
}
