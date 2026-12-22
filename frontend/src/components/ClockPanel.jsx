import { useSyncExternalStore } from "react";
import { CLOCK_PRESETS, formatClock, isLowTime } from "../clockModel.js";
import "./ClockPanel.css";

/*
 * Подписка на внешний стор часов: тик обновляет только этот компонент,
 * а не всю страницу (см. useGameClock).
 */
function useClockView(clock) {
  return useSyncExternalStore(
    clock.subscribe,
    clock.getSnapshot,
    clock.getSnapshot,
  );
}

/*
 * Компактная строка времени у доски: показывается на мобильном (левая
 * колонка скрыта до нажатия «Ходы») и на невысоких окнах, где в
 * карточке часов остаются только чипы контроля. Без чипов выбора -
 * они живут в полной карточке.
 */
export function ClockStrip({ clock }) {
  const view = useClockView(clock);
  if (!view || view.preset.baseSeconds <= 0) return null;

  const side = (name, label) => {
    const active = view.activeSide === name;
    const low = isLowTime(view.remaining[name]);
    return (
      <span
        className={`clock-strip-side${active ? " is-active" : ""}${
          low ? " is-low" : ""
        }`}
      >
        <span className="clock-strip-name">{label}</span>
        <span className="clock-strip-value">
          {formatClock(view.remaining[name])}
        </span>
        {low && <span className="clock-sr-only">, время на исходе</span>}
        {active && <span className="clock-sr-only">, ходит сейчас</span>}
      </span>
    );
  };

  return (
    <div className="clock-strip" role="timer" aria-label="Часы партии">
      {side("ai", "Maia")}
      {side("player", "Вы")}
    </div>
  );
}

/*
 * Карточка часов в левой колонке над историей ходов: чипы контроля
 * времени и время обеих сторон. Та же семья карточек, что «История
 * ходов» и «Победы над Maia» - золотая рамка, радиус 30 и заголовок
 * с разделителем.
 */
export default function ClockPanel({ clock, locked = false }) {
  const view = useClockView(clock);
  const pickerDisabled = locked || view.started;
  const pickerTitle = locked
    ? "Контроль времени нельзя менять после первого хода"
    : view.started
      ? "Часы уже идут"
      : "";

  return (
    <section className="clock-panel" aria-label="Часы партии">
      <h3 className="clock-panel-title">
        <svg
          className="clock-panel-icon"
          viewBox="0 0 24 24"
          aria-hidden="true"
          focusable="false"
        >
          <circle cx="12" cy="13" r="8" />
          <path d="M12 9v4.2l2.8 1.8" />
          <path d="M9.2 3.4h5.6M12 3v2" />
        </svg>
        <span>Часы</span>
      </h3>
      <div className="title-separator clock-panel-separator" />

      <div className="clock-preset-row" role="group" aria-label="Контроль времени">
        {CLOCK_PRESETS.map((preset) => {
          const selected = preset.label === view.preset.label;
          return (
            <button
              key={preset.label}
              type="button"
              className={`clock-preset${selected ? " is-selected" : ""}`}
              aria-pressed={selected}
              disabled={pickerDisabled}
              title={pickerTitle || preset.label}
              onClick={() => {
                if (pickerDisabled) return;
                clock.setPreset(preset);
              }}
            >
              {preset.label}
            </button>
          );
        })}
      </div>
      {pickerDisabled && <span className="clock-sr-only">{pickerTitle}</span>}

      {view.preset.baseSeconds > 0 && (
        <div className="clock-times" role="timer">
          {[
            ["ai", "Maia"],
            ["player", "Вы"],
          ].map(([name, label]) => {
            const active = view.activeSide === name;
            const low = isLowTime(view.remaining[name]);
            // Признак «время на исходе» передаём и словами, а не только
            // цветом и миганием цифр.
            const ariaLabel = [
              label,
              low ? "время на исходе" : null,
              active ? "ходит сейчас" : null,
            ]
              .filter(Boolean)
              .join(", ");
            return (
              /*
               * Видимой подписи стороны нет: «Maia» и «Вы» уже стоят
               * в карточке игроков под часами. Для скринридера имя
               * стороны остаётся в aria-label.
               */
              <div
                key={name}
                className={`clock-time${active ? " is-active" : ""}${
                  low ? " is-low" : ""
                }`}
                role="group"
                aria-label={ariaLabel}
              >
                <span className="clock-time-value">
                  {formatClock(view.remaining[name])}
                </span>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
