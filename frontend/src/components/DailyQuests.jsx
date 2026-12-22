import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { claimQuestReward, requestPvpApi } from "../api.js";
import QuestIcon from "./QuestIcon.jsx";
import {
  applyClaimResult,
  isWeeklyQuest,
  questIcon,
  questProgress,
  questReward,
  questTitle,
  splitQuests,
} from "../questModel.js";
import "./DailyQuests.css";

function QuestCard({ quest, claiming, onClaim, titleAs = "h3" }) {
  const title = questTitle(quest);
  const { target, progress, done, percent } = questProgress(quest);
  const claimed = Boolean(quest.claimed);
  const reward = questReward(quest);
  const busy = claiming === quest.code;
  const anyClaiming = Boolean(claiming);
  const weekly = isWeeklyQuest(quest);
  const TitleTag = titleAs;

  // После «Забрать» кнопка исчезает: переводим фокус на чип «Забрано»,
  // чтобы клавиатурный пользователь не вылетал из списка.
  const claimedRef = useRef(null);
  const wasBusyRef = useRef(false);
  useEffect(() => {
    if (wasBusyRef.current && !busy && claimed) {
      claimedRef.current?.focus();
    }
    wasBusyRef.current = busy;
  }, [busy, claimed]);

  return (
    <li
      className={`quest-card${done ? " is-done" : ""}${claimed ? " is-claimed" : ""}${
        weekly ? " quest-card--weekly" : ""
      }`}
    >
      <div className="quest-card__main">
        <span className="quest-card__icon" aria-hidden="true">
          <QuestIcon name={questIcon(quest.code)} />
          {done && (
            <span className="quest-card__done-badge">
              <QuestIcon name="check" />
            </span>
          )}
        </span>

        <div className="quest-card__body">
          <TitleTag className="quest-card__title">{title}</TitleTag>
          {quest.description && (
            <p className="quest-card__desc">{quest.description}</p>
          )}
        </div>

        <div className="quest-card__actions">
          {reward > 0 && (
            <span className="quest-card__reward">
              <QuestIcon name="coin" />
              <span>+{reward}</span>
              <span className="quest-card__sr-only"> GigaCoin</span>
            </span>
          )}

          {done && !claimed && (
            <button
              type="button"
              className="quest-card__claim"
              onClick={() => onClaim(quest.code)}
              disabled={anyClaiming}
            >
              {busy ? "Забираем…" : `Забрать${reward > 0 ? ` +${reward}` : ""}`}
            </button>
          )}

          {claimed && (
            <span
              ref={claimedRef}
              tabIndex={-1}
              className="quest-card__claimed"
            >
              <QuestIcon name="check" />
              Забрано
            </span>
          )}
        </div>
      </div>

      <div className="quest-card__progress">
        <span
          className="quest-card__bar"
          role="progressbar"
          aria-valuemin={0}
          aria-valuemax={target}
          aria-valuenow={progress}
          aria-label={`${title}: ${progress} из ${target}`}
        >
          <span
            className="quest-card__bar-fill"
            style={{ width: `${percent}%` }}
          />
        </span>
        <span className="quest-card__counter" aria-hidden="true">
          {progress}
          <span className="quest-card__counter-total">/{target}</span>
        </span>
      </div>
    </li>
  );
}

export default function DailyQuests() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [claiming, setClaiming] = useState("");
  const [claimError, setClaimError] = useState("");
  const requestIdRef = useRef(0);

  const load = useCallback(async () => {
    const requestId = requestIdRef.current + 1;
    requestIdRef.current = requestId;
    setLoading(true);
    setError("");
    setClaimError("");
    try {
      const payload = await requestPvpApi("GET", "/api/quests/today");
      if (requestIdRef.current !== requestId) return;
      setData(payload);
    } catch (err) {
      if (requestIdRef.current !== requestId) return;
      setError(err?.message || "Не удалось загрузить квесты");
    } finally {
      if (requestIdRef.current === requestId) setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
    return () => {
      // Ответ незавершённого запроса после размонтирования игнорируем.
      requestIdRef.current += 1;
    };
  }, [load]);

  const handleClaim = useCallback(async (code) => {
    setClaiming(code);
    setClaimError("");
    try {
      const result = await claimQuestReward(code);
      setData((current) => applyClaimResult(current, code, result));
    } catch (err) {
      setClaimError(err?.message || "Не удалось забрать награду");
    } finally {
      setClaiming("");
    }
  }, []);

  const quests = useMemo(
    () => (Array.isArray(data?.quests) ? data.quests : []),
    [data],
  );
  const { daily, weekly, dailyDone } = useMemo(
    () => splitQuests(quests),
    [quests],
  );
  const streak = Number(data?.streak) || 0;
  const showStreak = !loading && !error && Boolean(data);

  return (
    <section className="daily-quests" aria-labelledby="daily-quests-title">
      <header className="daily-quests__header">
        <div className="daily-quests__heading">
          <h2 id="daily-quests-title">Квесты дня</h2>
          {!loading && !error && daily.length > 0 && (
            <p className="daily-quests__subtitle">
              Дневные квесты: выполнено <strong>{dailyDone}</strong> из{" "}
              <strong>{daily.length}</strong> · новые появятся завтра
            </p>
          )}
        </div>

        {showStreak && (
          <div
            className="daily-quests__streak"
            title="Дней подряд с активностью"
          >
            <span className="daily-quests__streak-icon" aria-hidden="true">
              <QuestIcon name="flame" />
            </span>
            <span className="daily-quests__streak-body">
              <span className="daily-quests__streak-label">Серия дней</span>
              <strong className="daily-quests__streak-value">{streak}</strong>
            </span>
          </div>
        )}
      </header>

      {error && (
        <div className="daily-quests__error">
          <span role="alert">{error}</span>
          <button
            type="button"
            className="daily-quests__retry"
            onClick={load}
          >
            Повторить
          </button>
        </div>
      )}
      {claimError && (
        <p className="daily-quests__error" role="alert">
          {claimError}
        </p>
      )}

      {loading && <p className="daily-quests__empty">Загружаем квесты…</p>}

      {!loading && !error && quests.length === 0 && (
        <p className="daily-quests__empty">Квесты на сегодня недоступны</p>
      )}

      {daily.length > 0 && (
        <ul className="daily-quests__list">
          {daily.map((quest) => (
            <QuestCard
              key={quest.code}
              quest={quest}
              claiming={claiming}
              onClaim={handleClaim}
              titleAs="h3"
            />
          ))}
        </ul>
      )}

      {weekly.length > 0 && (
        <section
          className="daily-quests__weekly"
          aria-labelledby="daily-quests-weekly-title"
        >
          <h3
            id="daily-quests-weekly-title"
            className="daily-quests__section-title"
          >
            Недельный квест
          </h3>
          <ul className="daily-quests__list">
            {weekly.map((quest) => (
              <QuestCard
                key={quest.code}
                quest={quest}
                claiming={claiming}
                onClaim={handleClaim}
                titleAs="h4"
              />
            ))}
          </ul>
        </section>
      )}
    </section>
  );
}
