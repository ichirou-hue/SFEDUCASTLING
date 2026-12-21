import { useEffect, useState } from "react";
import { requestPvpApi } from "../api.js";

export default function PublicProfileCard({ userId }) {
  const [profile, setProfile] = useState(null);
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (userId == null) return;

    let cancelled = false;
    setLoaded(false);
    setError("");

    requestPvpApi("GET", `/api/users/${userId}/public`, null)
      .then((data) => {
        if (!cancelled) {
          setProfile(data);
          setLoaded(true);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError("Профиль недоступен");
          setLoaded(true);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [userId]);

  if (!loaded && error) {
    return <div className="public-profile-card error">{error}</div>;
  }

  if (!loaded) {
    return <div className="public-profile-card loading">Загрузка профиля…</div>;
  }

  if (!profile) {
    return <div className="public-profile-card empty">Профиль недоступен</div>;
  }

  return (
    <div className="public-profile-card">
      <div className="public-profile-card-header">
        <h3 className="public-profile-card-title">Профиль</h3>
      </div>
      <div className="public-profile-card-content">
        <p className="public-profile-card-nickname">{profile.nickname}</p>
        <p className="public-profile-card-elo">{profile.elo}</p>
        <p>Серия решённых задач {profile.puzzle_streak}</p>
        <p>В клубе с {profile.joined_at}</p>
      </div>
    </div>
  );
}
