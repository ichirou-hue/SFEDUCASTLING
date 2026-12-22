import { useEffect, useRef } from "react";
import {
  CLOCK_PRESETS,
  CLOCK_TICK_SECONDS,
  afterMove,
  initialRemaining,
  tickRemaining,
} from "./clockModel.js";

/*
 * Часы партии с Maia3.
 *
 * Часы тикают 4 раза в секунду, поэтому их состояние не живёт в
 * useState страницы - иначе каждый тик перерисовывал бы всю игру
 * вместе с доской. Вместо этого - маленький внешний стор: подписку на
 * него держат только отображения часов (ClockPanel, ClockStrip) через
 * useSyncExternalStore, а страница получает стабильный объект методов.
 */
export function createClockStore(initialPreset = CLOCK_PRESETS[0]) {
  let snapshot = {
    preset: initialPreset,
    remaining: initialRemaining(initialPreset),
    activeSide: "player",
    started: false,
  };

  const listeners = new Set();
  // Причины паузы: «view» (просмотр истории), «game» (партия окончена),
  // «inactive» (страница скрыта), «hidden» (вкладка браузера не видна).
  const suspended = new Set();
  let flagged = false;
  let intervalId = null;
  let flagHandler = null;

  const shouldTick = () => snapshot.started && !flagged && suspended.size === 0;

  const publish = (patch = {}) => {
    snapshot = { ...snapshot, ...patch };
    listeners.forEach((listener) => listener());
  };

  const stopInterval = () => {
    if (intervalId !== null) {
      clearInterval(intervalId);
      intervalId = null;
    }
  };

  const syncInterval = () => {
    if (shouldTick() && intervalId === null) {
      intervalId = setInterval(tick, CLOCK_TICK_SECONDS * 1000);
    } else if (!shouldTick()) {
      stopInterval();
    }
  };

  /*
   * Один тик. Его же вызывает интервал; отдельно экспортируется, чтобы
   * правила времени можно было проверить в тестах без таймеров.
   */
  const tick = () => {
    if (!shouldTick()) return;
    const next = tickRemaining(snapshot.remaining, snapshot.activeSide);
    const justFlagged = next.flagged && !flagged;
    if (justFlagged) {
      flagged = true;
      stopInterval();
    }
    publish({ remaining: next.remaining });
    if (justFlagged) flagHandler?.(snapshot.activeSide);
  };

  return {
    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    getSnapshot: () => snapshot,

    setPreset(preset) {
      flagged = false;
      suspended.clear();
      publish({
        preset,
        remaining: initialRemaining(preset),
        activeSide: "player",
        started: false,
      });
      syncInterval();
    },

    /* Новая партия: время с нуля, отсчёт пойдёт с первого хода. */
    reset(startSide = "player") {
      flagged = false;
      suspended.clear();
      publish({
        remaining: initialRemaining(snapshot.preset),
        activeSide: startSide,
        started: false,
      });
      syncInterval();
    },

    /* Ход сделан: инкремент ходившей стороне и передача очереди. */
    onMove(side) {
      if (snapshot.preset.baseSeconds <= 0) return;
      const next = afterMove(snapshot.remaining, side, snapshot.preset.increment);
      publish({
        remaining: next.remaining,
        activeSide: next.activeSide,
        started: true,
      });
      syncInterval();
    },

    suspend(reason) {
      suspended.add(reason);
      syncInterval();
    },

    resume(reason) {
      suspended.delete(reason);
      syncInterval();
    },

    setFlagHandler(handler) {
      flagHandler = handler;
    },

    dispose() {
      stopInterval();
    },

    /* Восстановить интервал после размонтирования/повторного маунта
       (StrictMode, Fast Refresh): состояние могло остаться идущим. */
    sync: syncInterval,

    tick,
  };
}

export default function useGameClock() {
  const storeRef = useRef(null);
  if (storeRef.current === null) {
    storeRef.current = createClockStore(CLOCK_PRESETS[0]);
  }
  const store = storeRef.current;

  /*
   * Скрытая вкладка: браузер троттлит интервалы, и часы начали бы
   * отставать от реального времени. Честнее остановить их и
   * продолжить при возврате.
   */
  useEffect(() => {
    const onVisibilityChange = () => {
      if (document.hidden) store.suspend("hidden");
      else store.resume("hidden");
    };
    document.addEventListener("visibilitychange", onVisibilityChange);
    return () =>
      document.removeEventListener("visibilitychange", onVisibilityChange);
  }, [store]);

  useEffect(() => {
    store.sync();
    return () => store.dispose();
  }, [store]);

  return store;
}
