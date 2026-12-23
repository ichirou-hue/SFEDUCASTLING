import { useState, useEffect, useRef, useImperativeHandle, forwardRef } from "react";
import "./BotClock.css";

// BotClock: два таймера (игрок и Maia), формат mm:ss как PvpPage.clockLabel.
// Пропсы: { baseSeconds, increment, running, activeSide, onFlag, ref }.
// Время хранится в ref, рендер обновляется через state; интервал один
// (250 мс), очищается при размонтировании. Ход переключает activeSide,
// инкремент добавляется родителем через метод addIncrement(side).
const BotClock = forwardRef(function BotClock(
  { baseSeconds, increment, running, activeSide, onFlag },
  ref,
) {
  const [playerTime, setPlayerTime] = useState(baseSeconds);
  const [aiTime, setAiTime] = useState(baseSeconds);
  const secondsRef = useRef({ player: baseSeconds, ai: baseSeconds });

  useEffect(() => {
    secondsRef.current = { player: baseSeconds, ai: baseSeconds };
    setPlayerTime(baseSeconds);
    setAiTime(baseSeconds);
  }, [baseSeconds]);

  useEffect(() => {
    if (!running) return undefined;

    const id = setInterval(() => {
      const side = activeSide;
      const next = Math.max(0, secondsRef.current[side] - 0.25);
      secondsRef.current[side] = next;

      if (side === "player") {
        setPlayerTime(next);
      } else {
        setAiTime(next);
      }

      if (next <= 0 && typeof onFlag === "function") {
        onFlag(side);
      }
    }, 250);

    return () => clearInterval(id);
  }, [running, activeSide, onFlag]);

  useImperativeHandle(ref, () => ({
    addIncrement: (side) => {
      secondsRef.current[side] += increment;
      if (side === "player") {
        setPlayerTime(secondsRef.current.player);
      } else {
        setAiTime(secondsRef.current.ai);
      }
    },
  }));

  const format = (s) => {
    const safe = Math.max(0, Math.ceil(s));
    return `${Math.floor(safe / 60)}:${String(Math.floor(safe % 60)).padStart(2, "0")}`;
  };

  return (
    <div className="bot-clock" aria-label="Часы партии с Maia3">
      <div
        className={`bot-clock-side${activeSide === "player" ? " active" : ""}`}
        title="Время игрока"
      >
        {format(playerTime)}
      </div>
      <div
        className={`bot-clock-side${activeSide === "ai" ? " active" : ""}`}
        title="Время Maia"
      >
        {format(aiTime)}
      </div>
    </div>
  );
});

export default BotClock;
