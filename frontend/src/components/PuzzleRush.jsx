import { useState, useEffect } from "react";
import { requestPvpApi } from "../api.js";

export default function PuzzleRush() {
  const [session_id, setSessionId] = useState("");
  const [puzzle_id, setPuzzleId] = useState("");
  const [score, setScore] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [ended, setEnded] = useState(false);
  const [ended_reason, setEndedReason] = useState("");
  const [solved, setSolved] = useState(0);
  const [duration, setDuration] = useState(0);

  // Load first puzzle when component mounts
  useEffect(() => {
    let cancelled = false;
    
    async function loadFirstPuzzle() {
      try {
        setLoading(true);
        setError("");
        
        // Start session
        const response = await requestPvpApi("POST", "/api/learning/puzzles/rush/start", {
          user_id: 12345,  // placeholder - would be current_user.id in real app
        });
        
        if (!cancelled) {
          setSessionId(response.session_id);
          setPuzzleId(response.puzzle_id);
          setScore(response.solved || 0);
          setDuration(response.duration || 0);
          setLoading(false);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err?.message || "Ошибка загрузки");
          setLoading(false);
        }
      }
    }
    
    loadFirstPuzzle();
    
    return () => {
      cancelled = true;
    };
  }, []);

  const handleAnswer = async () => {
    try {
      setLoading(true);
      setError("");
      
      const response = await requestPvpApi("POST", "/api/learning/puzzles/rush/answer", {
        session_id,
        puzzle_id,
        correct: true,  // placeholder - would be actual result
      });
      
      if (!cancelled) {
        setScore(response.solved || 0);
        setDuration(response.duration || 0);
        setLoading(false);
        
        // Check if session ended
        if (response.ended) {
          setEnded(true);
          setEndedReason(response.ended_reason || "time");
        }
      }
    } catch (err) {
      if (!cancelled) {
        setError(err?.message || "Ошибка ответа");
        setLoading(false);
      }
    }
  };

  const handleFinish = () => {
    // In real app, this would be automatic when time runs out or mistake
    setEnded(true);
    setEndedReason("time");
  };

  if (loading) {
    return <div>Загрузка...</div>;
  }

  if (error) {
    return (
      <div className="puzzle-rush-error" style={{ color: "red" }}>
        {error}
        <button 
          onClick={handleFinish} 
          disabled={loading}
          style={{ marginLeft: "10px" }}
        >
          Завершить
        </button>
      </div>
    );
  }

  return (
    <div className="puzzle-rush-container">
      <div className="puzzle-rush-header">
        <h2>Puzzle Rush</h2>
        <div className="timer">
          <span>Осталось: {Math.max(0, 180 - Math.floor(duration / 1000))} с</span>
        </div>
        <div className="score">
          Счёт: {score}
        </div>
        <button 
          onClick={handleAnswer}
          disabled={loading}
          className="btn-primary"
        >
          Погнали
        </button>
      </div>

      {ended && (
        <div className="puzzle-rush-result" style={{ color: "green", fontSize: "1.5rem" }}>
          Решено: {solved}, рекорд: {15} (placeholder)
        </div>
      )}
    </div>
  );
}