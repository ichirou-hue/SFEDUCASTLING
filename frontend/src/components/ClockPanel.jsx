import { useSyncExternalStore } from "react";
import { CLOCK_PRESETS, formatClock, isLowTime } from "../clockModel.js";
import "./ClockPanel.css";

// Subscribe here so ticks never re-render the board or the move list.
export function PlayerClock({ clock, side, paused }) {
  const view = useSyncExternalStore(clock.subscribe, clock.getSnapshot, clock.getSnapshot);
  if (!view.preset.baseSeconds) return null;
  const active = !paused && view.activeSide === side && view.started;
  const low = isLowTime(view.remaining[side]);
  const label = side === "ai" ? "Время Maia" : "Ваше время";
  return (
    <span
      className={`player-clock${active ? " is-active" : ""}${low ? " is-low" : ""}`}
      role="timer"
      aria-label={[label, active && "ходит сейчас", low && "время на исходе"].filter(Boolean).join(", ")}
    >
      {formatClock(view.remaining[side])}
    </span>
  );
}

export function TimeControl({ value, onChange, disabled }) {
  return (
    <div className="time-control" role="group" aria-label="Контроль времени">
      {CLOCK_PRESETS.map(preset => (
        <button
          key={preset.label}
          type="button"
          aria-pressed={preset.label === value.label}
          disabled={disabled}
          onClick={() => onChange(preset)}
        >
          {preset.label}
        </button>
      ))}
    </div>
  );
}
