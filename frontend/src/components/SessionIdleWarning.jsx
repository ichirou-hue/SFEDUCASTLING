export default function SessionIdleWarning({ seconds, onContinue }) {
  if (seconds == null) return null;
  return (
    <div role="alert" aria-live="assertive" style={{
      position: "fixed", bottom: "1rem", left: "50%", transform: "translateX(-50%)",
      zIndex: 3000, maxWidth: "min(94vw, 520px)", width: "max-content",
      display: "flex", flexWrap: "wrap", alignItems: "center", gap: "0.75rem",
      background: "#1c2633", color: "#fff", border: "1px solid #d5ab59",
      padding: "0.8rem 1rem", borderRadius: "0.75rem", boxShadow: "0 12px 30px #0006",
    }}>
      <span>Выход из-за неактивности через {seconds} с.</span>
      <button type="button" onClick={onContinue} style={{
        border: 0, borderRadius: "0.5rem", padding: "0.5rem 0.8rem",
        background: "#d5ab59", color: "#141b25", cursor: "pointer", fontWeight: 700,
      }}>Продолжить работу</button>
    </div>
  );
}
