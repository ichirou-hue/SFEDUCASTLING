import { useEffect, useState, useMemo } from "react";
import { requestPvpApi } from "../api.js";
import "./Achievements.css";

const ACHIEVEMENTS_URL = "/api/achievements";

export default function Achievements() {
  const [achievements, setAchievements] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    requestPvpApi("GET", ACHIEVEMENTS_URL)
      .then((data) => {
        if (!cancelled) {
          setAchievements(data);
          setLoading(false);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          console.error("Failed to load achievements:", err);
          setLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const renderedAchievements = useMemo(() => {
    if (loading) return null;
    return achievements.map((ach) => (
      <div
        key={ach.code}
        className={`achievement-badge ${
          !ach.unlocked ? "achievement--locked" : "achievement--unlocked"
        }`}
      >
        <div className="achievement-header">
          <span className="achievement-code">{ach.code}</span>
          <span className="achievement-title">{ach.title}</span>
        </div>
        <div className="achievement-description">{ach.description}</div>
        {ach.unlocked && (
          <div className="achievement-unlocked-info">
            <span className="achievement-date">{ach.unlocked_at}</span>
          </div>
        )}
      </div>
    ));
  }, [achievements, loading]);

  return (
    <div className="achievements-grid">
      {renderedAchievements}
    </div>
  );
}
