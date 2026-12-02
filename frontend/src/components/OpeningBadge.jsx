import { useEffect, useState } from "react";
import { fetchOpeningExplorer } from "../api.js";
import "./OpeningBadge.css";

const DEBOUNCE_MS = 350;

/*
 * Строка дебюта над историей ходов, как на Lichess: пока партия идёт по
 * теории, видно, что это за дебют. Клик открывает дерево линий, поэтому
 * даже вне базы ECO строка остаётся входом в разбор дебютов.
 */
export default function OpeningBadge({ fen, onOpenExplorer }) {
  const [opening, setOpening] = useState(null);

  useEffect(() => {
    const value = (fen || "").trim();
    if (!value) {
      setOpening(null);
      return undefined;
    }

    let cancelled = false;
    const timer = window.setTimeout(() => {
      // Имя берём из дерева линий: старый endpoint отдаёт самый глубокий
      // дебют, покрывающий позицию, и на первом ходу показывал случайную
      // длинную линию вместо названия текущей позиции.
      fetchOpeningExplorer(value, 1)
        .then((data) => {
          if (cancelled) return;
          setOpening(data?.opening || null);
        })
        .catch(() => {
          if (!cancelled) setOpening(null);
        });
    }, DEBOUNCE_MS);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [fen]);

  const title = opening ? opening.name_ru || opening.name || "" : "";

  return (
    <button
      type="button"
      className="opening-badge"
      onClick={onOpenExplorer}
      title={
        title
          ? `${title}${opening.name && opening.name !== title ? ` (${opening.name})` : ""}: все линии и статистика Lichess`
          : "Дерево дебютов: линии, поиск и статистика Lichess"
      }
    >
      <span className="opening-badge-kicker">Дебют</span>
      {title ? (
        <span className="opening-badge-name">
          {title}
          {opening.eco ? (
            <span className="opening-badge-eco">{opening.eco}</span>
          ) : null}
        </span>
      ) : (
        <span className="opening-badge-name opening-badge-name--empty">
          Выбрать линию
        </span>
      )}
      <span className="opening-badge-chevron" aria-hidden="true">
        ›
      </span>
    </button>
  );
}
