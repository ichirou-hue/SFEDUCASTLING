import { useEffect, useState } from "react";
import { requestPvpApi } from "../api.js";

function safeNumber(value, fallback = 0) {
  return Number.isFinite(Number(value)) ? Number(value) : fallback;
}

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
        <p className="public-profile-card-role">Роль: {profile.role}</p>
        <p className="public-profile-card-streak">
          Показные серии: {profile.puzzle_streak}
        </p>
        <p className="public-profile-card-games">
          Партий: {safeNumber(profile.games_played, 0)}
        </p>
        <p className="public-profile-card-wins">
          Победы: {safeNumber(profile.games_won, 0)}
        </p>
        <p className="public-profile-card-avatar">
          Аватар: <span className="avatar-frame">{profile.equipped_avatar_frame || "—"}</span>
        </p>
        <p className="public-profile-card-accent">
          Акцент: <span className="accent-color">{profile.equipped_profile_accent || "—"}</span>
        </p>
      </div>
    </div>
  );
}